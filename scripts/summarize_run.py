# SPDX-License-Identifier: MIT
"""Print what the agent predicted per entity in a local_check run, model vs fallback, compactly.

  python scripts/summarize_run.py                       # the newest results/check-* run
  python scripts/summarize_run.py results/check-20261006-101500
  python scripts/summarize_run.py --reasons             # also print each unit's submitted_reasons

Reads each unit's agent.log (the "fallback" and "final" lines). Safe to paste: no keys, no paths.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"\[pluto\]\s+(fallback|final) (\S+): label=(\S+) point=(\S+) \[([^,]+), ([^\]]+)\] \(([^)]*)\)(?: why: (.*))?")


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--reasons"]
    show_reasons = "--reasons" in sys.argv[1:]
    if args:
        run = Path(args[0])
    else:
        runs = sorted((ROOT / "results").glob("check-*"))
        if not runs:
            sys.exit("no results/check-* run found")
        run = runs[-1]
    print(f"run {run.name}")
    for log_file in sorted(run.glob("*/agent.log")):
        text = log_file.read_text(encoding="utf-8", errors="replace")
        rows: dict[str, dict] = {}
        for m in LINE.finditer(text):
            kind, eid, label, point, lo, hi, source, why = m.groups()
            rows.setdefault(eid, {})[kind] = (label, point, lo, hi, source, why or "")
        calls = re.findall(r"call (\d+): ([\d.]+)s, out_tokens=(\S+)", text)
        secs = [float(c[1]) for c in calls]
        status = re.search(r"(wrote model answer[^\n]*|model answer rejected|model stage produced nothing[^\n]*|no House model configured)", text)
        print(f"\n== {log_file.parent.name}: {status.group(1) if status else 'fallback only'}"
              + (f"; {len(calls)} calls, {min(secs):.0f}-{max(secs):.0f}s each" if secs else ""))
        for eid, r in rows.items():
            fb = r.get("fallback")
            fin = r.get("final", fb)
            if not fb:
                continue
            lab = f" {fin[0]:>14}" if fin[0] != "None" else ""
            print(f"  {eid:28}{lab} {fin[1]:>10} [{fin[2]}, {fin[3]}]  (fallback {fb[1]}; {fin[4]}) {fin[5][:90]}")
        for err in re.findall(r"(call \d+: HTTP \d+[^\n]{0,120}|model answer problem: [^\n]*|model stage failed[^\n]*)", text)[:5]:
            print(f"  ! {err}")
        for line in re.findall(r"\[pluto\] ((?:reasons|reason dropped|no usable reasons|wrote answer with)[^\n]*)", text):
            print(f"  > {line[:160]}")
        answer_file = log_file.parent / "answer.json"
        if show_reasons and answer_file.is_file():
            answer = json.loads(answer_file.read_text(encoding="utf-8"))
            for r in answer.get("submitted_reasons", []):
                c = (r.get("citations") or [{}])[0]
                print(f"  [{r['reason_id']}] premise ({c.get('doc_id')}, cites {c.get('span_end', 0) - c.get('span_start', 0)} chars): {r['premise']}")
                print(f"       mechanism: {r['mechanism']}")
                print(f"       implication: {r['answer_implication']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
