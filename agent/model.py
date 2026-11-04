# SPDX-License-Identifier: MIT
"""The House-model stage: ask Nemotron for every entity's label / point / 90% interval.

Design (each choice is a Track 1 lesson or a Track 4 rule):
- Evidence per entity comes from `retrieve` (its own documents + shared ones, dated <= cutoff),
  inside a prompt budget; entities are batched so a prompt stays near 15k tokens and a reply far
  below the 4,000-token cap. A ranking unit is always one batch (the order is cross-sectional).
- Each batch is asked `samples` times with different seeds (one seed fixed per sample index, so a
  run is reproducible); replies are parsed leniently (a cut-off reply still yields its complete
  entity objects), every value is validated in code, and samples are aggregated: median point,
  median bounds widened to cover every sampled point, majority label.
- Anything missing or implausible for an entity keeps that entity's model-free fallback value.
Standard library only.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
import re
import statistics
import time
from dataclasses import dataclass, field

from . import retrieve
from .fallback import Prediction
from .llm import House, log
from .unit import Unit

MAX_PROMPT_CHARS = 60_000
SHARED_BUDGET = 24_000
ENTITY_BUDGET_MAX = 12_000
ENTITY_BUDGET_MIN = 1_500
MAX_BATCH_ENTITIES = 15
#: with the House model's thinking on (PLUTO_THINKING=on), its reasoning shares the 4,000 output
#: tokens with the JSON: smaller batches and fewer samples keep replies whole and inside the time limit
THINKING_BATCH_ENTITIES = 5
THINKING_SAMPLES = 3
MAX_OUTPUT_TOKENS = 4000
PER_CALL_TIMEOUT_S = 200.0

SYSTEM = (
    "You are a careful quantitative analyst. You forecast a target for every entity in a table using "
    "ONLY the task statement, the table rows and the evidence excerpts you are given, all dated on or "
    "before the cutoff date. Never use knowledge of anything after the cutoff.\n"
    "Method: (1) Identify exactly which number the task asks for, and its units. (2) Start from a "
    "sensible base: the pre-cutoff reference value when one is given, otherwise the most recent "
    "comparable observation. (3) Move away from that base only as far as specific evidence justifies; "
    "large changes in the latest period often do not repeat. (4) Mind seasonality: the latest quarter is "
    "often not comparable with the quarter being forecast, while the same period a year earlier usually "
    "is. (5) Size each interval from how much this quantity typically moves over the forecast horizon, "
    "not from how convincing the story is.\n"
    "Answer with one JSON object and nothing else."
)
#: final point = reference + BLEND * (model - reference): an equal-weight combination of the naive
#: value and the model's forecast (each alone has failure modes the other does not share)
DEFAULT_BLEND = 0.5
#: the model's interval half-widths are multiplied by this (LLM "90%" intervals are typically too narrow)
DEFAULT_WIDEN = 2.0
#: no final half-width below this share of the model-free band's half-width
MIN_WIDTH_SHARE = 0.25
#: a model point more than this factor away from a level reference (in magnitude) is on another scale
SCALE_GAP = 20.0


@dataclass
class Batch:
    index: int
    entity_ids: list[str]
    prompt: str


@dataclass
class StageResult:
    preds: list[Prediction]
    calls: int = 0
    samples_ok: int = 0
    samples_failed: int = 0
    from_model: int = 0
    notes: list[str] = field(default_factory=list)


def _num(value) -> float | None:
    """A finite float from a JSON number or a plain numeric string ("+0.30", "1,234.5", "12%")."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
    elif isinstance(value, str):
        m = re.fullmatch(r"\s*([+\-−]?)\$?\s*([\d,]*\.?\d+(?:[eE][+\-]?\d+)?)\s*(%|bps?|x)?\s*", value)
        if not m:
            return None
        try:
            v = float(m.group(2).replace(",", ""))
        except ValueError:
            return None
        if m.group(1) in ("-", "−"):
            v = -v
    else:
        return None
    return v if math.isfinite(v) and abs(v) < 1e12 else None


def _canon_label(raw, labels: list[str] | None) -> str | None:
    if not isinstance(raw, str) or not labels:
        return None
    if raw in labels:
        return raw
    key = re.sub(r"[\s\-]+", "_", raw.strip().lower())
    for lab in labels:
        if re.sub(r"[\s\-]+", "_", lab.lower()) == key:
            return lab
    return None


def _row_text(row: dict) -> str:
    return json.dumps({k: v for k, v in row.items() if k != "corpus_ref"}, ensure_ascii=False)


def _doc_block(doc, text: str, about: str) -> str:
    title = f" - {doc.title}" if doc.title else ""
    return f"=== {doc.doc_id} (dated {doc.doc_date}){title} [about: {about}]\n{text}\n"


def build_batches(unit: Unit, fallback: dict[str, Prediction], max_entities: int = MAX_BATCH_ENTITIES) -> list[Batch]:
    """Pack entities into prompts of at most MAX_PROMPT_CHARS by the size of their own evidence.

    Shared documents appear once per prompt; an entity's own documents are selected for it
    (BM25 passages of large filings, whole small documents). A document picked for several
    entities of one batch is shown once, tagged with all of them. A ranking unit is one batch,
    with each entity's evidence squeezed to fit."""
    rows = {r["entity_id"]: r for r in unit.entities}
    ids = list(unit.entity_ids)
    shared_docs = [d for d in unit.docs.values() if d.shared]
    unit_query = retrieve.terms(unit.prompt + " " + unit.target_name.replace("_", " "))
    shared = retrieve.select(shared_docs, unit_query, SHARED_BUDGET)
    fixed = sum(len(t) for _, t in shared) + len(_task_block(unit)) + 2500 + 400 * len(ids)
    room = max(MAX_PROMPT_CHARS - fixed, ENTITY_BUDGET_MIN)
    own_docs = {eid: [d for d in unit.docs.values() if eid in d.entity_ids] for eid in ids}

    def evidence(budget: int) -> dict[str, list[tuple]]:
        return {eid: retrieve.select(own_docs[eid], retrieve.entity_query(unit, rows[eid]), budget) for eid in ids}

    if unit.target_type == "ranking":
        ev = evidence(int(max(ENTITY_BUDGET_MIN, min(ENTITY_BUDGET_MAX, room // max(len(ids), 1)))))
        groups = [ids]
    else:
        ev = evidence(ENTITY_BUDGET_MAX)
        groups, current, seen, used = [], [], set(), 0
        for eid in ids:
            extra = sum(len(t) for d, t in ev[eid] if (d.doc_id, t) not in seen)
            if current and (used + extra > room or len(current) >= max_entities):
                groups.append(current)
                current, seen, used = [], set(), 0
                extra = sum(len(t) for _, t in ev[eid])
            current.append(eid)
            seen |= {(d.doc_id, t) for d, t in ev[eid]}
            used += extra
        if current:
            groups.append(current)

    batches = []
    for index, group in enumerate(groups):
        parts = [_task_block(unit), "ENTITIES (the task table rows, as given):"]
        for eid in group:
            line = f"- {_row_text(rows[eid])}"
            fb = fallback.get(eid)
            if fb is not None and fb.ref is not None and fb.source.split(":")[0] in ("carry", "level", "corpus"):
                field_name = fb.source.split(":", 1)[1] if ":" in fb.source else "latest value printed in its documents"
                line += f"\n  pre-cutoff reference value ({field_name}): {fb.ref:g}"
            parts.append(line)
        parts.append("\nEVIDENCE (excerpts; every document is dated on or before the cutoff):")
        for doc, text in shared:
            parts.append(_doc_block(doc, text, "all entities"))
        blocks: dict[tuple[str, str], tuple] = {}
        for eid in group:
            for doc, text in ev[eid]:
                blocks.setdefault((doc.doc_id, text), (doc, text, []))[2].append(eid)
        for doc, text, about in blocks.values():
            parts.append(_doc_block(doc, text, ", ".join(about)))
        parts.append(_answer_block(unit, group))
        batches.append(Batch(index, group, "\n".join(parts)))
    return batches


def _task_block(unit: Unit) -> str:
    target = unit.task.get("target") or {}
    lines = [f"CUTOFF DATE: {unit.cutoff}", "", "TASK (from the organizers):", unit.prompt, "",
             f"TARGET: {unit.target_name} ({unit.target_type or 'see task'})"]
    if unit.labels:
        lines.append("LABELS: " + ", ".join(unit.labels))
        for lab, text in (target.get("label_assertions") or {}).items():
            lines.append(f"  {lab}: the entity {text}")
    lines.append("")
    return "\n".join(lines)


def _answer_block(unit: Unit, group: list[str]) -> str:
    level = int(round(unit.level * 100))
    if unit.target_type == "classification":
        what = ("point = the number the TASK asks you to forecast for the entity (for example a revised "
                "value, an EPS figure or a return), in the task's units and on the same scale as the "
                "entity's pre-cutoff reference value when one is shown (a level, not a change from it); "
                "only if the task names no number, the quantity the labels are defined on. label = "
                "exactly one of: " + ", ".join(unit.labels or []) + ", consistent with your point")
    elif unit.target_type == "ranking":
        what = ("point = your forecast of the metric the entities are ranked by, in the task's units "
                "(larger = ranked higher). NOT a rank number")
    else:
        what = "point = your best estimate of the target value, in exactly the units the task states"
    example = (f'{{"entity_id": {json.dumps(group[0])}, "reasoning": "...", "point": <number>, '
               f'"lo": <number below point>, "hi": <number above point>')
    if unit.target_type == "classification":
        example += f', "label": {json.dumps((unit.labels or ["..."])[0])}'
    return "\n".join([
        "",
        "ANSWER FORMAT: one JSON object, no markdown, no text outside it (<...> marks where your numbers go):",
        '{"predictions": [' + example + "}, ...]}",
        f"- exactly one object for each of these entity ids: {', '.join(group)}",
        f"- {what}",
        f"- [lo, hi] = your {level}% prediction interval for that same number: the true value should fall "
        f"inside it {level} times out of 100. The score charges the interval's width plus 20 times any "
        "miss, so make it as narrow as your honest uncertainty allows, and no narrower.",
        "- reasoning comes FIRST in each object, before any number (at most 45 words): the base value you "
        "start from, the decisive evidence and which way it moves the number, and how large such moves "
        "usually are; then give point, lo and hi that follow from it.",
        *(["- when the evidence does not clearly decide the label, choose the label that is most common for "
           "this kind of event given its thresholds (its base rate); do not fall back on a middle label "
           "(flat, inline, no change) unless that outcome is itself the most likely."]
          if unit.target_type == "classification" and os.environ.get("PLUTO_BASERATE", "off").lower() == "on"
          else []),
        "- plain JSON numbers only (no %, units or quotes).",
    ])


_NUM = r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
_LOOSE_FIELDS = {
    "entity_id": re.compile(r'"entity_id"\s*:\s*"([^"\n]+)"'),
    "point": re.compile(r'"point(?:_forecast)?"\s*:\s*' + _NUM),
    "lo": re.compile(r'"lo"\s*:\s*' + _NUM),
    "hi": re.compile(r'"hi"\s*:\s*' + _NUM),
    "label": re.compile(r'"label"\s*:\s*"([^"\n]+)"'),
}


def _loose_objects(text: str) -> list[dict]:
    """Entity objects read field by field, for a reply that is not valid JSON (most often a reasoning
    string with unescaped quotes). Each object runs from one "entity_id" key to the next."""
    starts = [m.start() for m in _LOOSE_FIELDS["entity_id"].finditer(text)]
    out = []
    for i, a in enumerate(starts):
        chunk = text[a:starts[i + 1] if i + 1 < len(starts) else len(text)]
        o = {}
        for name, rx in _LOOSE_FIELDS.items():
            m = rx.search(chunk)
            if m:
                o[name] = float(m.group(1)) if name in ("point", "lo", "hi") else m.group(1)
        if "entity_id" in o and ("point" in o or "label" in o):
            out.append(o)
    return out


def parse_reply(text: str | None, unit: Unit, batch_ids: list[str]) -> dict[str, dict]:
    """entity_id -> {label, point, lo, hi, why} for every valid entity object in the reply."""
    if not text:
        return {}
    objects: list[dict] = []
    decoder = json.JSONDecoder(strict=False)  # raw newlines inside strings are read
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            whole = decoder.decode(text[start:end + 1])
            items = whole.get("predictions") if isinstance(whole, dict) else whole
            if isinstance(items, list):
                objects = [o for o in items if isinstance(o, dict)]
        except (json.JSONDecodeError, RecursionError):
            pass
    if not objects:  # cut-off or messy reply: keep every complete entity object
        for m in re.finditer(r"\{[^{}]*\"entity_id\"[^{}]*\}", text):
            try:
                o = decoder.decode(m.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(o, dict):
                objects.append(o)
    if not objects:  # not JSON at all (unescaped quotes in a reasoning string): field by field
        objects = _loose_objects(text)
    wanted = {e.lower(): e for e in batch_ids}
    out: dict[str, dict] = {}
    for o in objects:
        eid = o.get("entity_id")
        eid = wanted.get(eid.strip().lower()) if isinstance(eid, str) else None
        if eid is None or eid in out:
            continue
        point, lo, hi = _num(o.get("point", o.get("point_forecast"))), _num(o.get("lo")), _num(o.get("hi"))
        if point is not None and lo is not None and hi is not None:
            lo, hi = min(lo, hi), max(lo, hi)
            lo, hi = min(lo, point), max(hi, point)
        else:
            lo = hi = None
        label = _canon_label(o.get("label"), unit.labels)
        if point is None and label is None:
            continue
        why = o.get("reasoning") or o.get("why") or ""
        out[eid] = {"label": label, "point": point, "lo": lo, "hi": hi, "why": str(why)[:200]}
    return out


def _level_ref(fb: Prediction | None) -> bool:
    return fb is not None and fb.ref not in (None, 0) and fb.source.split(":")[0] in ("level", "corpus")


def _plausible(value: float, fb: Prediction | None, small_ok: bool = True) -> bool:
    """Reject a point SCALE_GAP times larger in magnitude than a level reference: a units mistake
    (percent vs fraction, thousands vs millions), not a forecast. A point SCALE_GAP times smaller is
    rejected only when `small_ok` is False, i.e. when most of the unit's points are that small: the
    model then answered a change (a revision, a growth rate) where the task asks for the level. One
    small value alone (an EPS near zero) is a forecast. Sign changes are allowed."""
    if not _level_ref(fb):
        return True
    ratio = abs(value) / abs(fb.ref)
    return ratio <= SCALE_GAP and (small_ok or ratio >= 1 / SCALE_GAP)


def small_points_ok(replies: dict[str, list[dict]], fb: dict[str, Prediction]) -> bool:
    """False when most model points of the unit's level-reference entities are SCALE_GAP times
    smaller than their references (see `_plausible`)."""
    small = [abs(v["point"]) * SCALE_GAP < abs(fb[eid].ref)
             for eid, vs in replies.items() if _level_ref(fb.get(eid))
             for v in vs if v.get("point") is not None]
    return not small or 2 * sum(small) <= len(small)


def level_scales(replies: dict[str, list[dict]], fb: dict[str, Prediction], widen: float,
                 small_ok: bool) -> dict[str, float]:
    """A typical half-width for each level-reference entity: the unit's median widened model
    half-width relative to the reference, times the entity's reference.

    The model-free band of a level is often a guessed +-10%, far wider than, say, the revision of a
    payroll count. `combine` uses the smaller of the two scales for its width floor, and for the
    whole band when an entity's own model band collapsed to a point: it then gets a band in
    proportion to its neighbours'."""
    rel = []
    for eid, vs in replies.items():
        f = fb.get(eid)
        if not _level_ref(f):
            continue
        own = [(v["hi"] - v["lo"]) / 2 / abs(f.ref) for v in vs
               if v.get("lo") is not None and v.get("point") is not None and v["hi"] > v["lo"]
               and _plausible(v["point"], f, small_ok)]
        if own:
            rel.append(statistics.median(own))
    if not rel:
        return {}
    typical = statistics.median(rel)
    return {eid: widen * typical * abs(f.ref) for eid, f in fb.items() if _level_ref(f)}


def aggregate(samples: list[dict], fb: Prediction, unit: Unit, small_ok: bool = True) -> Prediction | None:
    points = [s["point"] for s in samples if s["point"] is not None and _plausible(s["point"], fb, small_ok)]
    bands = [(s["lo"], s["hi"]) for s in samples
             if s["lo"] is not None and s["point"] is not None and _plausible(s["point"], fb, small_ok)]
    labels = [s["label"] for s in samples if s["label"] is not None]
    pred = Prediction(fb.entity_id, fb.label, fb.point, fb.lo, fb.hi, fb.source, ref=fb.ref,
                      measured_half=fb.measured_half)
    used = False
    if labels and unit.target_type in ("classification", None) and unit.labels:
        counts = {lab: labels.count(lab) for lab in labels}
        best = max(counts.values())
        pred.label = next(lab for lab in labels if counts[lab] == best)  # ties: earliest sample
        used = True
    if points:
        point = statistics.median(points)
        if bands:
            lo = min(statistics.median(b[0] for b in bands), min(points))
            hi = max(statistics.median(b[1] for b in bands), max(points))
        else:
            lo, hi = min(fb.lo, point), max(fb.hi, point)
        pred.point, pred.lo, pred.hi = point, lo, hi
        used = True
    if not used:
        return None
    pred.source = "model" if points else "model:label"  # label only: the point and band stay model-free
    pred.why = next((s["why"] for s in samples if s.get("why")), "")
    return pred


def combine(pred: Prediction, fb: Prediction, unit: Unit, blend: float, widen: float,
            scale: float | None = None) -> Prediction:
    """Blend the model's point with the entity's reference value and widen its interval.

    point = r + blend * (m - r) when the fallback found a reference r (a carried value, a level, a
    printed figure, or 0 for "no change"), else m. The interval is the model's band widened by
    `widen` around m, extended to cover the final point and r: wherever the truth lands between the
    naive value and the model's view, the band holds it. Its half-width is never below MIN_WIDTH_SHARE
    of a scale: the model-free band's half-width, or `scale` when that is smaller (see `level_scales`).
    A model band of zero width says nothing about uncertainty: the band is then the final point +-
    that whole scale. When the model-free band was measured from the data (`measured_half`, e.g. a
    series' own revision history), it replaces the model's band: final point +- that half-width,
    extended to cover r. Probabilities stay inside [0, 1]."""
    if pred.source != "model" or pred.point is None or fb.point is None:
        return pred
    m, lo, hi = pred.point, pred.lo, pred.hi
    kind = fb.source.split(":")[0]
    r = fb.ref if kind in ("carry", "level", "corpus", "zero") else None
    p = m if r is None else r + blend * (m - r)
    if fb.measured_half:
        ends = [p - fb.measured_half, p + fb.measured_half] + ([r] if r is not None else [])
        pred.point, pred.lo, pred.hi = p, min(ends), max(ends)
        return pred
    ends = [m - widen * (m - lo), m + widen * (hi - m), p] + ([r] if r is not None else [])
    # a floor: never narrower than a quarter of the model-free band (the model sometimes echoes its
    # point as both bounds; a zero-width band pays 20x the whole miss)
    size = (fb.hi - fb.lo) / 2 if scale is None else min((fb.hi - fb.lo) / 2, scale)
    floor = size if hi <= lo else MIN_WIDTH_SHARE * size
    ends += [p - floor, p + floor]
    pred.point, pred.lo, pred.hi = p, min(ends), max(ends)
    if "probability" in unit.prompt.lower() and 0.0 <= m <= 1.0:
        pred.lo, pred.hi = max(pred.lo, 0.0), min(pred.hi, 1.0)
    return pred


def run(unit: Unit, fallback: list[Prediction], house: House, deadline: float,
        samples: int = 3, workers: int = 4, blend: float = DEFAULT_BLEND,
        widen: float = DEFAULT_WIDEN) -> StageResult:
    fb = {p.entity_id: p for p in fallback}
    thinking = bool(getattr(house, "thinking", False))
    if thinking and unit.target_type != "ranking":
        batches = build_batches(unit, fb, THINKING_BATCH_ENTITIES)
        samples = min(samples, THINKING_SAMPLES)
    else:
        batches = build_batches(unit, fb)
    reserve = 4  # keep a few requests for retries of transient failures and one for the reasons
    samples = max(1, min(samples, (house.max_calls - reserve) // max(len(batches), 1)))
    log(f"model stage: {len(batches)} batch(es) x {samples} sample(s); prompt chars "
        f"{[len(b.prompt) for b in batches]}")
    jobs = [(s, b) for s in range(samples) for b in batches]  # sample-major: every batch gets a first try
    replies: dict[str, list[dict]] = {eid: [] for eid in unit.entity_ids}
    result = StageResult(preds=list(fallback))

    def call(job):
        s, b = job
        left = deadline - time.monotonic()
        if left < 20:
            return job, None
        text = house.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": b.prompt}],
                          timeout_s=min(left, PER_CALL_TIMEOUT_S), max_tokens=MAX_OUTPUT_TOKENS,
                          temperature=0.5, seed=17 + 101 * s + b.index)
        return job, text

    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for (s, b), text in pool.map(call, jobs):
            parsed = parse_reply(text, unit, b.entity_ids)
            if parsed:
                result.samples_ok += 1
            else:
                result.samples_failed += 1
            missing = [e for e in b.entity_ids if e not in parsed]
            log(f"  batch {b.index} sample {s}: {len(parsed)}/{len(b.entity_ids)} entities parsed"
                + (f", missing {missing[:5]}" if missing else ""))
            for eid, v in parsed.items():
                replies[eid].append(v)
    result.calls = house.calls_made

    small_ok = small_points_ok(replies, fb)
    if not small_ok:
        log(f"model points are mostly {SCALE_GAP:g}x smaller than the level references (a change, not the "
            "level the task asks for): those points are dropped, the labels kept")
    scales = level_scales(replies, fb, widen, small_ok)
    merged = []
    for p in fallback:
        agg = aggregate(replies[p.entity_id], p, unit, small_ok)
        if agg is not None:
            agg = combine(agg, p, unit, blend, widen, scales.get(p.entity_id))
        merged.append(agg if agg is not None else p)
        result.from_model += agg is not None
    if unit.target_type == "ranking":
        modelled = [m.point for m in merged if m.source == "model" and m.point is not None]
        if len(modelled) < len(merged):
            if not modelled:
                result.preds = list(fallback)
                return result
            fill = statistics.median(modelled)  # a missing row sits in the middle, not at the fallback constant
            for m in merged:
                if m.source != "model":
                    m.point, m.lo, m.hi = fill, min(m.lo, fill), max(m.hi, fill)
    result.preds = merged
    return result
