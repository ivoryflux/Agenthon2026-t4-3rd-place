# SPDX-License-Identifier: MIT
"""`submitted_reasons`: up to 3 reasons for a unit's answers, read only by the reasoning grader.

Scored on held-out units only (final = -0.27 + 1.27 x analysis + 0.25 x reasoning), never on the
Development board; a malformed block fails the whole unit, a missing one costs nothing. So every
reason is built defensively:
- one extra House call, after the predictions are final, sees the task, the submitted answers and
  the evidence, and proposes reasons (premise quote + doc id, mechanism, answer implication);
- the premise must be found in the named document (or any eligible one): matching ignores case,
  punctuation and spacing, and the premise written is the document's own text at that spot, so it is
  a verbatim corpus quote; its citation is the passage around it (its paragraph, at most
  CONTEXT_MAX_CHARS, so a table row keeps its header), pre-cutoff;
- mechanism / answer_implication are trimmed, checked against the deny list (a hit drops the
  reason); on a classification unit a reason whose implication pairs an entity with a label other
  than the one submitted for it is dropped (it would argue against our own answer); duplicates are
  dropped, and up to 3 of the 5 candidates are kept, in order, only while the grader's byte caps hold
  (6,500 bytes of reasons, 46,500 bytes of cited text, 3,000 bytes of per-entity answer).
Standard library only.
"""

from __future__ import annotations

import json
import re
import unicodedata

from . import retrieve
from .llm import House, log
from .unit import Doc, Unit

MAX_REASONS = 3
#: candidates asked for: spares replace a reason the filters drop
CANDIDATES = 5
REASON_BYTES_CAP = 6000      # grader cap 6,500 (kept with a margin)
EVIDENCE_BYTES_CAP = 44000   # grader cap 46,500
ANSWER_BYTES_CAP = 2900      # grader cap 3,000 for the per-entity answer
PREMISE_MIN_WORDS = 6
PREMISE_MAX_CHARS = 700
MECHANISM_MAX_CHARS = 700
IMPLICATION_MAX_CHARS = 500
#: a reason's citation: the premise's paragraph, at most this long (the judge reads the cited text)
CONTEXT_MAX_CHARS = 1500
PROMPT_EVIDENCE_CHARS = 48_000
DENY_LIST = ("leaderboard", "canary", "/home/", "units/", "reference/", "outcome.json", "team_id",
             "team name", "participant_id", "participant name", "submission_id", "other submission")

SYSTEM = (
    "You explain a set of submitted forecasts. You write the strongest, most decisive reasons behind "
    "them, each grounded in an exact quote from the evidence you are given (all dated on or before the "
    "cutoff). Never use knowledge of anything after the cutoff. Answer with one JSON object only."
)


def _key(text: str) -> tuple[str, list[int]]:
    """Lower-case letters and digits, every other run as one space, with each key character's
    index in `text` (so a match in the key maps back to exact original offsets)."""
    out: list[str] = []
    index: list[int] = []
    space = True
    for i, ch in enumerate(text):
        c = unicodedata.normalize("NFKC", ch).lower()
        if len(c) == 1 and c.isalnum():
            out.append(c)
            index.append(i)
            space = False
        elif not space:
            out.append(" ")
            index.append(i)
            space = True
    return "".join(out), index


def locate(doc_text: str, quote: str, doc_key: tuple[str, list[int]] | None = None) -> tuple[int, int] | None:
    """[start, end) of the quote in doc_text, matching on the key; tries the whole quote, then each
    part around an ellipsis, then shrinking word prefixes / suffixes (>= PREMISE_MIN_WORDS words)."""
    key, index = doc_key or _key(doc_text)
    qkey = _key(quote)[0].strip()
    if not qkey:
        return None
    pieces = [qkey] + sorted((p.strip() for p in re.split(r"\.\.\.|…", quote) if p.strip()), key=len, reverse=True)
    candidates = [qkey] + [_key(p)[0].strip() for p in pieces[1:]]
    words = qkey.split()
    for n in range(len(words) - 1, PREMISE_MIN_WORDS - 1, -1):
        candidates.append(" ".join(words[:n]))
        candidates.append(" ".join(words[-n:]))
    for cand in candidates:
        if len(cand.split()) < PREMISE_MIN_WORDS:
            continue
        pos = key.find(cand)
        if pos >= 0:
            start = index[pos]
            end = index[pos + len(cand) - 1] + 1
            return start, end
    return None


def _trim(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text.rfind(". ", 0, limit)
    return text[: cut + 1] if cut > limit // 2 else text[:limit].rsplit(" ", 1)[0] + "..."


def _denied(text: str) -> bool:
    folded = unicodedata.normalize("NFKC", "".join(c for c in text if unicodedata.category(c) != "Cf")).lower()
    return any(d in folded for d in DENY_LIST) or "://" in folded


def compact_bytes(items: list) -> int:
    return len(json.dumps(items, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")) - 2


def answer_bytes(answer: dict) -> int:
    rows = [{"entity_id": r.get("entity_id"), **{k: r[k] for k in ("label", "point_forecast", "interval", "label_probs") if k in r}}
            for r in answer.get("entity_predictions", []) if isinstance(r, dict)]
    return compact_bytes(rows)


def build_prompt(unit: Unit, answer: dict, evidence: list[tuple[Doc, str, str]]) -> str:
    rows = {r["entity_id"]: r for r in unit.entities}
    target = unit.task.get("target") or {}
    lines = [f"CUTOFF DATE: {unit.cutoff}", "", "TASK (from the organizers):", unit.prompt, "",
             f"TARGET: {unit.target_name} ({unit.target_type or 'see task'})"]
    for lab, text in (target.get("label_assertions") or {}).items():
        lines.append(f"  {lab}: the entity {text}")
    lines += ["", "SUBMITTED ANSWERS:"]
    for row in answer["entity_predictions"]:
        eid = row["entity_id"]
        name = rows.get(eid, {}).get("name", "")
        iv = row["interval"]
        parts = [f"label={row['label']}"] if "label" in row else []
        if "point_forecast" in row:
            parts.append(f"point={row['point_forecast']:g}")
        parts.append(f"90% interval [{iv['lo']:g}, {iv['hi']:g}]")
        lines.append(f"- {eid}{f' ({name})' if name else ''}: " + ", ".join(parts))
    lines += ["", "EVIDENCE (doc_id, date, then the text; quote from here):"]
    for doc, text, about in evidence:
        lines.append(f"=== {doc.doc_id} (dated {doc.doc_date}) [about: {about}]\n{text}\n")
    lines += [
        "",
        f"Write the {CANDIDATES} most important and distinct reasons behind the submitted answers, strongest "
        f"first (the first {MAX_REASONS} that check out are used). The task statement above usually names the evidence and factors a forecaster should weigh "
        "(for example revision history, a benchmark announcement, guidance, liquidity or policy decisions): "
        "cover those named factors first, one reason each, as they bear on the submitted answers. Prefer "
        "reasons that drive several entities' answers or that separate entities from each other, and spend them "
        "on the decisive calls the evidence singles out rather than on entities whose answer is the default.",
        "Every reason must SUPPORT the submitted answers of the entities it names (their label, direction or "
        "size); never argue for a different label or direction than the one submitted, and let the mechanism "
        "explain how the premise pushes TOWARD the submitted answer, not away from it.",
        "The grader reads the task statement and the entity ids, not the table rows: when a reason relies on "
        "a table value (a prior or latest value, a threshold), restate that number in the mechanism.",
        "Each reason is an object with:",
        '- "doc_id": the evidence document the premise is quoted from',
        '- "premise": an exact quote, copied word for word from that document (one or two sentences, 10 to 60 '
        "words), stating the decisive fact",
        '- "mechanism": why that fact moves the forecast (at most 60 words; computations such as changes or '
        "ratios go here)",
        '- "answer_implication": what it implies for the submitted answers, naming the entity ids and the '
        "direction or size, consistent with the answers above (at most 40 words)",
        '- "entities": the entity ids it concerns',
        'Return ONLY: {"reasons": [{"doc_id": "...", "premise": "...", "mechanism": "...", '
        '"answer_implication": "...", "entities": ["..."]}, ...]}',
        "Do not write file paths, web addresses, or the words leaderboard, canary or team.",
    ]
    return "\n".join(lines)


def evidence_for(unit: Unit) -> list[tuple[Doc, str, str]]:
    """Shared documents plus each entity's best passages, within PROMPT_EVIDENCE_CHARS in total."""
    rows = {r["entity_id"]: r for r in unit.entities}
    shared_docs = [d for d in unit.docs.values() if d.shared]
    shared = retrieve.select(shared_docs, retrieve.terms(unit.prompt + " " + unit.target_name), PROMPT_EVIDENCE_CHARS // 2)
    used = sum(len(t) for _, t in shared)
    per = max(1500, (PROMPT_EVIDENCE_CHARS - used) // max(len(unit.entity_ids), 1))
    blocks: dict[tuple[str, str], tuple[Doc, str, list[str]]] = {}
    for eid in unit.entity_ids:
        own = [d for d in unit.docs.values() if eid in d.entity_ids]
        for doc, text in retrieve.select(own, retrieve.entity_query(unit, rows[eid]), min(per, 6000)):
            blocks.setdefault((doc.doc_id, text), (doc, text, []))[2].append(eid)
    out = [(d, t, "all entities") for d, t in shared]
    out += [(d, t, ", ".join(about)) for d, t, about in blocks.values()]
    return out


#: the fields a reason object carries, for reading replies that are not valid JSON
FIELDS = ("doc_id", "premise", "mechanism", "answer_implication", "entities")
KEY_RE = re.compile(r'"([A-Za-z_]{2,40})"\s*:\s*')


def _loose(text: str) -> list[dict]:
    """Reason objects from a reply that is not valid JSON, most often because a premise quotes a
    document that itself contains double quotes (`the "Company"`) without escaping them. Each field's
    value runs to the next key of any name; a field seen twice starts the next reason."""
    marks = list(KEY_RE.finditer(text))
    out: list[dict] = []
    current: dict = {}
    for i, m in enumerate(marks):
        stop = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        raw = text[m.end():stop].strip()
        name = m.group(1)
        if name not in FIELDS:
            continue
        if name == "entities":
            value = re.findall(r'"([^"\n]+)"', raw.split("]")[0])
        else:
            raw = raw.rstrip(" \t\r\n,{}[]")
            if raw.startswith('"'):
                raw = raw[1:]
            if raw.endswith('"'):
                raw = raw[:-1]
            value = raw.replace('\\"', '"').replace("\\n", " ").replace("\\\\", "\\")
        if name in current:
            out.append(current)
            current = {}
        current[name] = value
    if current:
        out.append(current)
    return [r for r in out if isinstance(r.get("premise"), str) and r["premise"].strip()]


def parse(text: str | None) -> list[dict]:
    """Reason objects from a reply: {"reasons": [...]} or a bare list, inside prose or code fences;
    else every complete object that carries a premise (a cut-off reply); else the field-by-field
    reading of `_loose` (invalid JSON)."""
    if not text:
        return []
    decoder = json.JSONDecoder(strict=False)  # strict=False: raw newlines inside strings are read
    for m in re.finditer(r"[\[{]", text):
        try:
            data, _ = decoder.raw_decode(text, m.start())
        except (json.JSONDecodeError, RecursionError):
            continue
        items = data.get("reasons") if isinstance(data, dict) else data
        if isinstance(items, list) and any(isinstance(r, dict) for r in items):
            return [r for r in items if isinstance(r, dict)]
    out = []
    for m in re.finditer(r"\{[^{}]*\"premise\"[^{}]*\}", text):
        try:
            o = decoder.decode(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(o, dict):
            out.append(o)
    return out or _loose(text)


def passage(text: str, s: int, e: int, limit: int = CONTEXT_MAX_CHARS) -> tuple[int, int]:
    """The span to cite for the premise text[s:e]: its paragraph (blank-line separated) when that
    fits in `limit` characters, else whole lines around the premise up to `limit`; never less than
    the premise itself."""
    if e - s >= limit:
        return s, e
    start = text.rfind("\n\n", 0, s)
    start = 0 if start < 0 else start + 2
    end = text.find("\n\n", e)
    end = len(text) if end < 0 else end
    if end - start > limit:
        room = limit - (e - s)
        lo = max(start, s - room // 2)
        hi = min(end, e + (room - (s - lo)))
        line = text.find("\n", lo, s)
        start = line + 1 if lo > start and line >= 0 else lo
        line = text.rfind("\n", e, hi)
        end = line if hi < end and line >= 0 else hi
    while start < s and text[start].isspace():
        start += 1
    while end > e and text[end - 1].isspace():
        end -= 1
    return min(start, s), max(end, e)


def _norm(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()) + " "


def contradicts(unit: Unit, implication: str, answer: dict) -> bool:
    """True when, on a classification unit, a clause of `implication` names an entity together with
    one or more labels, none of which is the label submitted for that entity ("Supports no_event for
    WE" while WE is submitted as credit_event). Clauses split at ; . and line breaks."""
    if unit.target_type != "classification" or not unit.labels:
        return False
    submitted = {r["entity_id"]: r.get("label") for r in answer.get("entity_predictions", [])}
    labels = {lab: _norm(lab) for lab in unit.labels}
    for clause in re.split(r"[;.\n]", implication):
        c = _norm(clause)
        named = [lab for lab, key in labels.items() if key in c]
        if not named:
            continue
        for eid, label in submitted.items():
            # ids match case-sensitively as whole words: "WE" (WeWork) is not "we", "M" is not "m"
            mentioned = re.search(r"(?<![A-Za-z0-9_])" + re.escape(eid) + r"(?![A-Za-z0-9_])", clause)
            if label is not None and mentioned and label not in named:
                return True
    return False


def build_reasons(unit: Unit, proposals: list[dict], answer: dict) -> list[dict]:
    """Turn model proposals into safe reasons (see the module docstring)."""
    if answer_bytes(answer) > ANSWER_BYTES_CAP:
        log(f"reasons skipped: the per-entity answer is {answer_bytes(answer)} bytes (grader cap 3,000)")
        return []
    keys: dict[str, tuple[str, list[int]]] = {}
    out: list[dict] = []
    seen: set[str] = set()
    for prop in proposals:
        if len(out) >= MAX_REASONS:
            break
        quote = prop.get("premise")
        mechanism = _trim(prop.get("mechanism", ""), MECHANISM_MAX_CHARS)
        implication = _trim(prop.get("answer_implication", ""), IMPLICATION_MAX_CHARS)
        if not isinstance(quote, str) or not mechanism or not implication:
            log("reason dropped: premise, mechanism or answer_implication missing")
            continue
        if _denied(mechanism) or _denied(implication):
            log("reason dropped: deny-listed phrase in mechanism / answer_implication")
            continue
        if contradicts(unit, implication, answer):
            log(f"reason dropped: its implication argues against a submitted label ({implication[:80]!r})")
            continue
        named = prop.get("doc_id") if isinstance(prop.get("doc_id"), str) else None
        order = ([unit.docs[named]] if named in unit.docs else []) + [d for d in unit.docs.values() if d.doc_id != named]
        found = None
        for doc in order:
            if doc.doc_id not in keys:
                keys[doc.doc_id] = _key(doc.text)
            span = locate(doc.text, quote, keys[doc.doc_id])
            if span:
                found = (doc, span)
                break
        if not found:
            log(f"reason dropped: premise not found in the corpus ({quote[:60]!r})")
            continue
        doc, (s, e) = found
        premise = doc.text[s:e]
        if len(premise) > PREMISE_MAX_CHARS or len(premise.split()) < PREMISE_MIN_WORDS or e - s > 8000:
            log(f"reason dropped: premise of {len(premise.split())} words / {len(premise)} chars")
            continue
        if _denied(premise):  # a corpus quote is exempt for the grader, but keep the block plainly clean
            log("reason dropped: deny-listed phrase in the premise")
            continue
        dup = " ".join(f"{premise} {mechanism} {implication}".casefold().split())
        if dup in seen:
            log("reason dropped: duplicate")
            continue
        seen.add(dup)
        entities = [x for x in prop.get("entities", []) if isinstance(x, str) and x in unit.entity_ids] \
            if isinstance(prop.get("entities"), list) else []
        reason = {"reason_id": f"r{len(out) + 1}", "premise": premise, "mechanism": mechanism,
                  "answer_implication": implication, "citations": [dict(zip(("doc_id", "span_start", "span_end"),
                                                                            (doc.doc_id, *passage(doc.text, s, e))))]}
        if entities:
            reason["scope"] = {"entities": entities}
        trial = out + [reason]
        text_bytes = compact_bytes([{k: r[k] for k in ("reason_id", "premise", "mechanism", "answer_implication")} for r in trial])
        ev_bytes = compact_bytes([{"doc_id": c["doc_id"], "span_start": c["span_start"], "span_end": c["span_end"],
                                   "trusted_text": unit.docs[c["doc_id"]].text[c["span_start"]:c["span_end"]],
                                   "reason_id": r["reason_id"]} for r in trial for c in r["citations"]])
        if text_bytes > REASON_BYTES_CAP or ev_bytes > EVIDENCE_BYTES_CAP:
            log("reason dropped: it would pass the grader's byte caps")
            continue
        out.append(reason)
    return out


def propose(unit: Unit, answer: dict, house: House, timeout_s: float) -> list[dict]:
    prompt = build_prompt(unit, answer, evidence_for(unit))
    text = house.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                      timeout_s=timeout_s, max_tokens=2500, temperature=0.3, seed=7,
                      thinking=False)  # the reply must fit 2,500 tokens: no reasoning trace
    proposals = parse(text)
    log(f"reasons: {len(proposals)} proposed (prompt {len(prompt)} chars)")
    if not proposals:
        head = " ".join((text or "").split())[:240]
        log(f"reasons reply ({len(text or '')} chars) starts: {head!r}")
    return proposals
