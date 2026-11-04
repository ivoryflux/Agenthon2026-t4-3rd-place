# SPDX-License-Identifier: MIT
"""`analyze --task /input/task.json --corpus /input/corpus/ --out /output/answer.json`

Order of work, so that a crash or a kill at any point still leaves a scoreable answer:
1. load the unit; build the deterministic, model-free answer; validate; write it;
2. if the House model is configured (MODEL_ENDPOINT), ask it for every entity's prediction
   (`agent/model.py`), merge with the fallback per entity, validate, overwrite only if clean.
Always exits 0: a non-zero exit scores `container_crashed` whatever the output holds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from . import answer as answer_mod
from . import fallback, model, reasons, validate
from .llm import House
from .unit import load_unit

VERSION = "v6"
#: seconds kept free before the unit's time limit (the clock includes container start-up)
SAFETY_S = 75.0
#: seconds the model stage leaves for the submitted_reasons call
REASONS_RESERVE_S = 90.0
_T_START = time.monotonic()


def log(msg: str) -> None:
    print(f"[pluto] {msg}", file=sys.stderr, flush=True)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="analyze", description="Team Pluto Track 4 agent")
    ap.add_argument("verb", nargs="?", default="analyze", help="track verb passed by the harness")
    ap.add_argument("--task", default="/input/task.json", type=Path)
    ap.add_argument("--corpus", default="/input/corpus/", type=Path)
    ap.add_argument("--out", default="/output/answer.json", type=Path)
    args, unknown = ap.parse_known_args(argv)
    if unknown:
        log(f"ignoring unknown arguments: {unknown}")
    return args


def _emergency_answer(task_path: Path) -> dict:
    """Last resort when the unit cannot be loaded: echo what the task gives, nothing invented."""
    try:
        task = json.loads(Path(task_path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        task = {}
    return {"task_id": str(task.get("task_id", "")) if isinstance(task, dict) else "",
            "entity_predictions": []}


def run(args: argparse.Namespace) -> int:
    t0 = _T_START
    unit = load_unit(args.task, args.corpus)
    log(f"{VERSION}: task {unit.task_id} type={unit.target_type} entities={len(unit.entity_ids)} "
        f"citable_docs={len(unit.docs)} cutoff={unit.cutoff} timeout={unit.timeout_s:.0f}s")
    for note in unit.notes:
        log(note)

    preds = fallback.predict(unit)
    for p in preds:
        log(f"  fallback {p.entity_id}: label={p.label} point={p.point} [{p.lo:.6g}, {p.hi:.6g}] ({p.source})")
    trace = (f"{VERSION}: deterministic predictions from the task table (reference value carried "
             f"forward, or no change); {len(unit.docs)} corpus documents dated on or before "
             f"{unit.cutoff} were eligible; claims quote each entity's own task-table row.")
    base = answer_mod.build(unit, preds, trace=trace)
    issues = validate.problems(base, unit)
    for issue in issues:
        log(f"fallback answer problem: {issue}")
    answer_mod.write(base, args.out)
    log(f"wrote {'fallback' if not issues else 'fallback WITH PROBLEMS'} answer in {time.monotonic() - t0:.2f}s")

    try:
        improve_with_model(unit, preds, args, t0)
    except Exception as exc:  # noqa: BLE001 - the fallback answer is already written
        log(f"model stage failed, keeping the fallback answer: {type(exc).__name__}: {exc}")
        traceback.print_exc(file=sys.stderr)
    return 0


def improve_with_model(unit, preds, args, t0: float) -> None:
    house = House.from_env() if os.environ.get("PLUTO_MODEL", "on").lower() != "off" else None
    if house is None:
        log("no House model configured (MODEL_ENDPOINT unset): keeping the model-free answer")
        return
    timeout_s = float(os.environ.get("PLUTO_TIMEOUT_S") or unit.timeout_s)  # override: local tests only
    deadline = t0 + timeout_s - SAFETY_S
    samples = int(os.environ.get("PLUTO_SAMPLES", "5"))
    workers = int(os.environ.get("PLUTO_WORKERS", "4"))
    blend = float(os.environ.get("PLUTO_BLEND") or model.DEFAULT_BLEND)
    widen = float(os.environ.get("PLUTO_WIDEN") or model.DEFAULT_WIDEN)
    log(f"model settings: samples={samples} blend={blend} widen={widen} max_calls={house.max_calls}")
    reasons_on = os.environ.get("PLUTO_REASONS", "on").lower() != "off"
    stage_deadline = deadline - (REASONS_RESERVE_S if reasons_on else 0.0)
    stage = model.run(unit, preds, house, stage_deadline, samples=samples, workers=workers, blend=blend, widen=widen)
    for p in stage.preds:
        log(f"  final {p.entity_id}: label={p.label} point={p.point:.6g} [{p.lo:.6g}, {p.hi:.6g}] ({p.source})"
            + (f" why: {p.why}" if p.why else ""))
    if not stage.from_model:
        log(f"model stage produced nothing usable ({stage.calls} calls): keeping the model-free answer")
        return
    trace = (f"{VERSION}: House model forecasts for {stage.from_model} of {len(unit.entity_ids)} entities "
             f"({stage.samples_ok} usable replies from {stage.calls} requests; evidence = each entity's own "
             f"and shared documents dated on or before {unit.cutoff}); other entities keep the "
             "deterministic carry-forward value; claims quote each entity's own task-table row.")
    candidate = answer_mod.build(unit, stage.preds, trace=trace)
    issues = validate.problems(candidate, unit)
    if issues:
        for issue in issues:
            log(f"model answer problem: {issue}")
        log("model answer rejected: keeping the model-free answer")
        return
    answer_mod.write(candidate, args.out)
    log(f"wrote model answer ({stage.from_model}/{len(unit.entity_ids)} entities from the model, "
        f"{stage.calls} requests) at {time.monotonic() - t0:.1f}s")
    add_reasons(unit, candidate, house, deadline, args, t0)


def add_reasons(unit, answer: dict, house: House, deadline: float, args, t0: float) -> None:
    """Optional `submitted_reasons` (scored on held-out units only). The answer on disk is already
    complete; reasons are added only if the whole answer still validates."""
    left = deadline - time.monotonic()
    if os.environ.get("PLUTO_REASONS", "on").lower() == "off":
        return
    if left < 45 or house.remaining_calls < 1:
        log(f"reasons skipped: {left:.0f}s and {house.remaining_calls} requests left")
        return
    proposals = reasons.propose(unit, answer, house, timeout_s=min(left - 10, 150))
    built = reasons.build_reasons(unit, proposals, answer)
    if not built:
        log("no usable reasons: the answer stays without submitted_reasons")
        return
    candidate = {**answer, "submitted_reasons": built}
    issues = validate.problems(candidate, unit)
    if issues:
        for issue in issues:
            log(f"reasons problem: {issue}")
        log("reasons rejected: the answer stays without submitted_reasons")
        return
    answer_mod.write(candidate, args.out)
    log(f"wrote answer with {len(built)} submitted_reasons at {time.monotonic() - t0:.1f}s "
        f"({house.calls_made} requests in total)")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "-h" in argv or "--help" in argv:
        parse_args(["--help"])  # prints usage and exits 0
    try:
        args = parse_args(argv)
    except SystemExit:  # an argument argparse cannot read: run with the platform's paths
        args = parse_args([])
    try:
        return run(args)
    except BaseException as exc:  # noqa: BLE001 - never crash, whatever happened
        log(f"unexpected error: {type(exc).__name__}: {exc}")
        traceback.print_exc(file=sys.stderr)
        try:
            if not Path(args.out).exists():
                answer_mod.write(_emergency_answer(args.task), args.out)
        except Exception as exc2:  # noqa: BLE001
            log(f"could not write any answer: {exc2}")
        return 0
