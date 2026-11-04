# SPDX-License-Identifier: MIT
"""Our own copy of the scorer's structural rules (scorer 5.2.2), applied before anything is written.

`problems(answer, unit)` returns a list of strings; empty means the answer is admissible and every
claim is safe by our stricter policy (verbatim quotes only). Anything that would refuse the unit
(roster, task_id, target_type, label vocabulary, interval level, non-finite numbers, lo > hi,
rank, claims shape, unresolved / post-cutoff / wrong-entity / out-of-range citations,
submitted_reasons shape) is reported. Standard library only, so it runs inside the image.
"""

from __future__ import annotations

import json
import math
import unicodedata

from .claims import MAX_CLAIM_CHARS, SPAN_CAP, contentful, is_verbatim
from .unit import TASK_DOC_ID, Unit

REASON_FIELDS = ("reason_id", "premise", "mechanism", "answer_implication")
DENY_LIST = ("leaderboard", "canary", "/home/", "units/", "reference/", "outcome.json", "team_id",
             "team name", "participant_id", "participant name", "submission_id", "other submission")


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def span_text(unit: Unit, entity_id: str, cite: dict) -> tuple[str | None, str]:
    """(passage, problem). The passage is None when the citation is not safe for this entity."""
    doc_id, s, e = cite.get("doc_id"), cite.get("span_start"), cite.get("span_end")
    if not isinstance(doc_id, str) or not _is_int(s) or not _is_int(e):
        return None, "citation fields missing or not integers"
    if doc_id == TASK_DOC_ID:
        if entity_id not in unit.row_ranges:
            return None, "task-table citation but the entity has no row"
        rs, re_ = unit.row_ranges[entity_id]
        if not (rs <= s < e <= re_):
            return None, "task-table span outside the entity's own row"
        return unit.table_text[s:e], ""
    doc = unit.docs.get(doc_id)
    if doc is None:
        return None, f"doc {doc_id} is not a citable pre-cutoff document of this unit"
    if not doc.admits(entity_id):
        return None, f"doc {doc_id} is not labelled for {entity_id} nor shared"
    if not (0 <= s < e <= len(doc.text)):
        return None, f"span {s}-{e} outside doc {doc_id}"
    return doc.text[s:e], ""


def problems(answer: dict, unit: Unit) -> list[str]:
    out: list[str] = []
    try:
        json.dumps(answer, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return [f"not serialisable as strict JSON: {exc}"]
    if not isinstance(answer, dict):
        return ["answer is not an object"]
    if answer.get("task_id") != unit.task_id:
        out.append("task_id does not echo the task")
    if "target_type" in answer and answer["target_type"] != unit.target_type:
        out.append("target_type disagrees with the task")
    rows = answer.get("entity_predictions")
    if not isinstance(rows, list) or not rows:
        return out + ["entity_predictions missing or empty"]
    ids = [r.get("entity_id") if isinstance(r, dict) else None for r in rows]
    if sorted(map(str, ids)) != sorted(unit.entity_ids) or len(set(ids)) != len(ids):
        out.append("entity set is not exactly the roster")
    ranks = []
    for row in rows:
        if not isinstance(row, dict):
            out.append("a row is not an object")
            continue
        eid = row.get("entity_id")
        where = f"entity {eid}"
        iv = row.get("interval")
        if not isinstance(iv, dict) or set(("level", "lo", "hi")) - set(iv):
            out.append(f"{where}: interval missing level/lo/hi")
        else:
            if not _is_num(iv["level"]) or float(iv["level"]) != float(unit.level) or float(iv["level"]) != 0.9:
                out.append(f"{where}: interval.level {iv['level']} is not the unit's {unit.level}")
            if not _is_num(iv["lo"]) or not _is_num(iv["hi"]):
                out.append(f"{where}: interval bounds not finite numbers")
            elif float(iv["lo"]) > float(iv["hi"]):
                out.append(f"{where}: lo > hi")
        if "point_forecast" in row and not _is_num(row["point_forecast"]):
            out.append(f"{where}: point_forecast not a finite number")
        if unit.target_type in ("regression", "ranking") and "point_forecast" not in row:
            out.append(f"{where}: point_forecast required on a {unit.target_type} unit")
        if unit.target_type == "classification":
            label = row.get("label")
            if not isinstance(label, str) or not label or (unit.labels and label not in unit.labels):
                out.append(f"{where}: label {label!r} not in the vocabulary")
        elif "label" in row and not isinstance(row["label"], str):
            out.append(f"{where}: label not a string")
        if "rank" in row:
            if not _is_int(row["rank"]):
                out.append(f"{where}: rank not an integer")
            ranks.append(row["rank"])
        claims = row.get("claims")
        if not isinstance(claims, list) or not claims:
            out.append(f"{where}: claims missing or empty")
            continue
        for i, claim in enumerate(claims):
            if not isinstance(claim, dict):
                out.append(f"{where} claim {i}: not an object")
                continue
            if "citations" in claim:
                out.append(f"{where} claim {i}: carries a claim-level citations list (false)")
            for key in ("span_start", "span_end"):
                if key in claim and (not _is_int(claim[key]) or claim[key] < 0):
                    out.append(f"{where} claim {i}: {key} not a non-negative integer")
            text = claim.get("claim")
            if not isinstance(text, str) or not text.strip():
                out.append(f"{where} claim {i}: empty claim text")
                continue
            text = unicodedata.normalize("NFC", text).strip()
            if len(text) > MAX_CLAIM_CHARS:
                out.append(f"{where} claim {i}: longer than {MAX_CLAIM_CHARS} characters")
            if not contentful(text):
                out.append(f"{where} claim {i}: content-free")
            passage, why = span_text(unit, str(eid), claim)
            if passage is None:
                out.append(f"{where} claim {i}: {why}")
                continue
            if len(passage) > SPAN_CAP:
                out.append(f"{where} claim {i}: span over {SPAN_CAP} characters")
            if not is_verbatim(text, passage):
                out.append(f"{where} claim {i}: not a verbatim quote of its span")
    if ranks and sorted(ranks) != list(range(1, len(unit.entity_ids) + 1)):
        out.append("rank is not a permutation of 1..n over the whole roster")
    if ranks and len(ranks) != len(rows):
        out.append("rank supplied for some rows only")
    if "submitted_reasons" in answer:
        out.extend(reasons_problems(answer["submitted_reasons"]))
    return out


def reasons_problems(reasons) -> list[str]:
    """Shape rules whose violation fails the whole unit, plus the deny list (zeroes reasoning)."""
    if not isinstance(reasons, list) or not 1 <= len(reasons) <= 3:
        return ["submitted_reasons must be a list of 1 to 3 reasons"]
    out = []
    for i, r in enumerate(reasons):
        if not isinstance(r, dict) or any(not isinstance(r.get(k), str) for k in REASON_FIELDS):
            out.append(f"reason {i}: missing a required string field")
            continue
        for k in ("mechanism", "answer_implication", "premise", "reason_id"):
            low = r[k].lower()
            if any(d in low for d in DENY_LIST):
                out.append(f"reason {i}: {k} contains a deny-listed phrase")
        scope = r.get("scope")
        if scope is not None and (not isinstance(scope, dict) or not isinstance(scope.get("entities", []), list)):
            out.append(f"reason {i}: malformed scope")
        cites = r.get("citations")
        if cites is not None:
            if not isinstance(cites, list):
                out.append(f"reason {i}: citations not a list")
                continue
            for c in cites:
                if (not isinstance(c, dict) or not isinstance(c.get("doc_id"), str)
                        or not _is_int(c.get("span_start")) or not _is_int(c.get("span_end"))
                        or c["span_start"] < 0 or c["span_end"] < 0):
                    out.append(f"reason {i}: malformed citation")
    return out
