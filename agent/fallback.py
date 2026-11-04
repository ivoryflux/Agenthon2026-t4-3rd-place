# SPDX-License-Identifier: MIT
"""Deterministic, model-free predictions: the safety net every answer starts from.

Nothing here knows a task family. It reads the target's name, the prompt and each entity row:

- reference value r per entity (the "same quantity one period earlier" the naive rule carries):
  * change-type target (name says change / growth / return / revision / mom / yoy ...): a row field
    that is itself a change of that kind (e.g. `latest_published_mom_pct`), else 0 (no change);
  * level-type target: a row field the prompt names verbatim, else the row field sharing the most
    words with the target name, else the last number the entity's own documents print right after
    the target's name (e.g. "bid-to-cover of 2.48"), else none;
  * classification reads the prompt-named field first, because its numeric truth is usually the
    level the labels compare against (e.g. `prior_year_q_eps`, `latest_precutoff_estimate`).
- regression: point = r; ranking: one constant point for every row (expresses no ordering, which
  the scorer rates exactly 0.5, the floor a guess could fall below); classification: the neutral
  label when the vocabulary has one (no_event, inline, flat, ...), else the first label.
- 90% interval around r: relative width for levels (or, for a month's next published estimate, the
  series' typical revision read from its vintage table, `agent/vintage.py`), the cross-section's own
  scale for carried changes, a unit-based guess for "no change" points. Mostly guesses, not calibrated.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass

from . import vintage
from .unit import Unit

CHANGE_WORDS = frozenset(
    "change changes chg growth return returns ret revision revisions revised surprise delta move "
    "moves reaction mom yoy qoq wow abnormal abn diff difference".split()
)
NEUTRAL_LABELS = ("no_event", "inline", "in_line", "flat", "neutral", "unchanged", "no_change",
                  "hold", "none", "stable", "same")
GENERIC_TOKENS = frozenset("pct percent usd bn mn m k the of in to a and or rate value level ratio".split())
ID_KEYS = frozenset({"cik", "entity_id", "id", "ticker", "cusip", "isin", "figi", "sic", "naics"})
#: a column named like this is a rule parameter (a label threshold, a cap), never a prior value
PARAM_TOKENS = frozenset("threshold thresh limit cap floor bound min max band tolerance".split())
NUMBER_RE = r"[-+−]?\$?\d[\d,]*(?:\.\d+)?"


def tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


def _num(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


@dataclass
class Prediction:
    entity_id: str
    label: str | None
    point: float | None
    lo: float
    hi: float
    source: str  # how the reference was found, for the log and the evidence trace
    ref: float | None = None  # the entity's own reference value (kept when a ranking point is a constant)
    why: str = ""  # the model's one-line reason, for the log
    #: a half-width measured from the data (a series' own revisions), kept over the model's band
    measured_half: float | None = None


def numeric_fields(row: dict) -> dict[str, float]:
    out = {}
    for key, value in row.items():
        v = _num(value)
        if v is None or key.lower() in ID_KEYS or key.lower().endswith("_id") or tokens(key) & PARAM_TOKENS:
            continue
        out[key] = v
    return out


def target_tokens(unit: Unit, row: dict) -> set[str]:
    toks = tokens(unit.target_name)
    for key in ("unit", "units"):
        if isinstance(row.get(key), str):
            toks |= tokens(row[key])
    return toks


def is_change_target(unit: Unit, row: dict) -> bool:
    return bool(target_tokens(unit, row) & CHANGE_WORDS)


def _overlap(key: str, target: set[str]) -> int:
    return len((tokens(key) - GENERIC_TOKENS) & (target - GENERIC_TOKENS))


def _prompt_named(unit: Unit, fields: dict[str, float]) -> list[str]:
    text = unit.prompt + " " + " ".join(
        str(v) for v in ((unit.task.get("target") or {}).get("label_assertions") or {}).values()
    )
    return [k for k in fields if re.search(r"(?<![A-Za-z0-9_])" + re.escape(k) + r"(?![A-Za-z0-9_])", text)]


def _corpus_mention(unit: Unit, entity_id: str) -> float | None:
    """The last number printed right after the target's name in the entity's OWN newest document
    that mentions it. The name is tried whole and without generic words ("bid to cover ratio" and
    "bid to cover"), so "drew a bid-to-cover of 2.48" is found."""
    words = [w for w in re.split(r"[^a-z0-9]+", unit.target_name.lower()) if w]
    variants = []
    short = list(words)
    while short and short[-1] in GENERIC_TOKENS:  # "bid to cover ratio" -> "bid to cover"
        short.pop()
    for ws in (words, short):
        if ws and ws not in variants:
            variants.append(ws)
    patterns = [re.compile(r"[\s_\-]+".join(re.escape(w) for w in ws) + r"[^\n\d]{0,30}?(" + NUMBER_RE + r")",
                           re.IGNORECASE) for ws in variants]
    for doc in unit.docs_for(entity_id):
        if entity_id not in doc.entity_ids:
            continue  # shared documents are about everyone, so they say nothing about this row
        hits = [(m.start(), m.group(1)) for pat in patterns for m in pat.finditer(doc.text)]
        for _, raw in sorted(hits, reverse=True):
            try:
                return float(raw.replace(",", "").replace("$", "").replace("\u2212", "-"))
            except ValueError:
                continue
    return None


def reference(unit: Unit, row: dict) -> tuple[float | None, str]:
    """(r, kind): kind is carry (a lagged change), zero, level, corpus or none."""
    fields = numeric_fields(row)
    target = target_tokens(unit, row)
    change = bool(target & CHANGE_WORDS)
    named = _prompt_named(unit, fields)

    def change_field() -> tuple[float | None, str] | None:
        cands = [k for k in fields if tokens(k) & CHANGE_WORDS]
        if not cands:
            return None
        best = max(cands, key=lambda k: (_overlap(k, target), -list(fields).index(k)))
        return fields[best], f"carry:{best}"

    def level_field() -> tuple[float | None, str] | None:
        if named:
            best = max(named, key=lambda k: _overlap(k, target))
            return fields[best], f"level:{best}"
        scored = [k for k in fields if _overlap(k, target) > 0]
        if scored:
            best = max(scored, key=lambda k: (_overlap(k, target), -list(fields).index(k)))
            return fields[best], f"level:{best}"
        return None

    if unit.target_type == "classification":
        found = level_field() if named else None
        if found is None and change:
            found = change_field() or (0.0, "zero")
        found = found or level_field()
    elif change:
        found = change_field() or (0.0, "zero")
    else:
        found = level_field()
    if found is None:
        value = _corpus_mention(unit, row["entity_id"])
        found = (value, "corpus") if value is not None else (None, "none")
    return found


def _zero_scale(unit: Unit, row: dict) -> float:
    toks = target_tokens(unit, row) | tokens(unit.prompt)
    if toks & {"bps", "bp", "basis"}:
        return 25.0
    if toks & {"pct", "percent", "growth"}:
        return 10.0
    return 5.0


def predict(unit: Unit) -> list[Prediction]:
    refs = {row["entity_id"]: reference(unit, row) for row in unit.entities}
    carried = [abs(r) for r, kind in refs.values() if r is not None and kind.startswith("carry")]
    cross_scale = statistics.median(carried) if carried else 0.0
    probability = "probability" in unit.prompt.lower()

    preds: list[Prediction] = []
    for row in unit.entities:
        eid = row["entity_id"]
        r, kind = refs[eid]
        revision = None
        if r is None:
            if probability:
                point, half = 0.5, 0.5
            else:
                point, half = 0.0, 1.0
        elif kind.startswith("carry"):
            point, half = r, max(abs(r), cross_scale, 1e-3)
        elif kind == "zero":
            point, half = 0.0, _zero_scale(unit, row)
        else:  # level or corpus
            revision = vintage.half_width(unit, row) if kind.startswith("level") else None
            point, half = r, revision or max(0.1 * abs(r), 1e-3)
        lo, hi = point - half, point + half
        if probability and r is None:
            lo, hi = 0.0, 1.0
        label = None
        if unit.target_type == "classification" or (unit.target_type is None and unit.labels):
            labels = unit.labels or []
            label = next((x for x in NEUTRAL_LABELS if x in labels), labels[0] if labels else None)
        measured = revision if kind.startswith("level") and r is not None and revision else None
        preds.append(Prediction(eid, label, point, lo, hi, kind, ref=r, measured_half=measured))

    if unit.target_type == "ranking" and preds:
        # a constant forecast expresses no ordering: Spearman 0 -> exactly 0.5 after rescaling
        constant = statistics.median(p.point for p in preds if p.point is not None)
        for p in preds:
            p.point = constant
            p.lo, p.hi = min(p.lo, constant), max(p.hi, constant)
    return preds
