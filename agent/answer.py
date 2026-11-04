# SPDX-License-Identifier: MIT
"""Assemble answer.json from predictions and write it atomically (UTF-8, no BOM, strict JSON)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from .claims import task_row_claim
from .fallback import Prediction
from .unit import Unit


def _clean(x: float) -> float:
    """A finite float, rounded to 8 significant digits (short JSON; exact enough for a revision of a
    level in the millions)."""
    x = float(x)
    if not math.isfinite(x):
        return 0.0
    return float(f"{x:.8g}")


def entity_row(unit: Unit, pred: Prediction, claims: list[dict]) -> dict:
    lo, hi = sorted((_clean(pred.lo), _clean(pred.hi)))
    row: dict = {"entity_id": pred.entity_id}
    if pred.label is not None and unit.target_type in ("classification", None):
        row["label"] = pred.label
    if pred.point is not None:
        row["point_forecast"] = _clean(pred.point)
    row["interval"] = {"level": unit.level, "lo": lo, "hi": hi}
    row["claims"] = claims
    return row


def build(unit: Unit, preds: list[Prediction], claims_by_entity: dict[str, list[dict]] | None = None,
          trace: str = "", reasons: list[dict] | None = None) -> dict:
    claims_by_entity = claims_by_entity or {}
    rows = []
    for pred in preds:
        claims = claims_by_entity.get(pred.entity_id) or []
        if not claims:
            row_claim = task_row_claim(unit, pred.entity_id)
            claims = [row_claim] if row_claim else []
        rows.append(entity_row(unit, pred, claims))
    answer: dict = {"task_id": unit.task_id, "schema_version": "3"}
    if unit.target_type is not None:
        answer["target_type"] = unit.target_type
    answer["entity_predictions"] = rows
    if trace:
        answer["evidence_trace"] = trace
    if reasons:
        answer["submitted_reasons"] = reasons
    return answer


def write(answer: dict, out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(answer, ensure_ascii=False, allow_nan=False, indent=1).encode("utf-8")
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out_path)
