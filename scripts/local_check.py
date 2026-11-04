# SPDX-License-Identifier: MIT
"""Run the agent on every public unit and check each answer with the organizers' own code.

  python scripts/local_check.py                                  # local code, all kit/units
  python scripts/local_check.py --image agenthon-pluto-t4:dev    # the built image, as the platform runs it
  python scripts/local_check.py --units t4-EXAMPLE-eps-beat t4-cpicomp-202410-us11
  python scripts/local_check.py --answers results/check-XYZ      # only re-check answers already written
  python scripts/local_check.py --image agenthon-pluto-t4:dev --env-file .env --samples 1   # real model

Phase 1 (run): per unit, `python -m agent analyze ...` as a subprocess, or with --image the Docker
image the way the platform runs it (read-only root fs, uid 65534, 64 MiB noexec /tmp, the unit
read-only at /input, a fresh /output, no network unless --env-file is given). Exit code and
seconds go to <out>/run.json; answers to <out>/<unit>/answer.json (default out: results/check-<time>).

Phase 2 (check), per answer:
1. the published schema (`analysis.schema.json` from qfbench2-common),
2. the kit's `check_claim_rules` (the scorer's deterministic claim verdicts, incl. the 400-judge-token
   cap when the judge tokenizers are installed),
3. the kit's `claim_penalty_preview` (the faithfulness factor without the NLI judge),
4. the kit's `check_submitted_reasons` when the answer carries reasons,
5. the shared smoke harness `qfbench2-smoke --track analysis` (gates g0-g3, non-rankable).
The kit's scorer opens files with Linux-only calls (O_DIRECTORY, dir_fd), so on Windows phase 2
runs inside the Linux checker image (`docker build -f scripts/check.Dockerfile -t pluto-t4-check .`).

Exit 0 only when every unit passes every check. Public units ship no outcomes: this measures
admissibility, claim validity and timing, never accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit"
CHECKER_IMAGE = "pluto-t4-check"


def list_units(selected: list[str] | None) -> list[Path]:
    units = sorted(p for p in (KIT / "units").iterdir() if (p / "task.json").is_file())
    if selected:
        units = [u for u in units if u.name in set(selected)]
    return units


def run_agent(units: list[Path], out_root: Path, image: str | None, env_file: str | None,
              agent_env: dict[str, str]) -> dict:
    runs = {}
    for unit in units:
        out_dir = out_root / unit.name
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True)
        if image:
            # the platform's settings (hub docs/DEVELOPMENT-RUNTIME.md, "Run it locally")
            cmd = ["docker", "run", "--rm", "--platform", "linux/amd64", "--read-only",
                   "--user", "65534:65534", "--cap-drop=ALL", "--security-opt", "no-new-privileges",
                   "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m", "--pids-limit", "256",
                   "--ulimit", "nofile=1024:1024", "--ulimit", "nproc=256:256",
                   "-v", f"{unit.resolve()}:/input:ro", "-v", f"{out_dir.resolve()}:/output",
                   "-e", "QFBENCH_SEED=0"]
            cmd += ["--env-file", env_file] if env_file else ["--network", "none", "-e", "QFBENCH_NETWORK=none"]
            for key, value in agent_env.items():
                cmd += ["-e", f"{key}={value}"]
            cmd += [image, "analyze", "--task", "/input/task.json", "--corpus", "/input/corpus/",
                    "--out", "/output/answer.json"]
            out_dir.chmod(0o777)  # uid 65534 must be able to write here on a Linux host
        else:
            cmd = [sys.executable, "-m", "agent", "analyze", "--task", str(unit / "task.json"),
                   "--corpus", str(unit / "corpus") + "/", "--out", str(out_dir / "answer.json")]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env={**os.environ, "PYTHONPATH": str(ROOT), **agent_env})
        secs = time.monotonic() - t0
        files = sorted(p.name for p in out_dir.iterdir())  # before agent.log is added
        (out_dir / "agent.log").write_text(proc.stderr, encoding="utf-8")
        model = re.search(r"wrote model answer \((\d+/\d+) entities from the model, (\d+) requests", proc.stderr)
        calls = re.findall(r"call (\d+):", proc.stderr)
        runs[unit.name] = {"exit": proc.returncode, "secs": round(secs, 2), "output_files": files,
                           "model": model.group(1) if model else "-", "requests": max(map(int, calls), default=0)}
        print(f"ran {unit.name:38} exit {proc.returncode} in {secs:5.1f}s  model {runs[unit.name]['model']:>5}"
              f"  requests {runs[unit.name]['requests']}", flush=True)
    (out_root / "run.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    return runs


def check_answers(units: list[Path], out_root: Path, smoke: bool) -> int:
    sys.path.insert(0, str(KIT))
    import jsonschema
    import qfbench2_common
    from baselines.guardrails_example.citation_rail import (
        check_claim_rules,
        check_submitted_reasons,
        claim_penalty_preview,
        load_corpus,
    )

    schema = json.loads((Path(qfbench2_common.__file__).parent / "schemas" / "analysis.schema.json").read_text())
    run_file = out_root / "run.json"
    runs = json.loads(run_file.read_text(encoding="utf-8")) if run_file.is_file() else {}
    failures = 0
    print(f"\n{'unit':38} {'exit':>4} {'secs':>6} {'model':>5} {'schema':>6} {'claims':>6} {'false':>5} {'factor':>6} {'smoke':>6} {'reasons':>7}")
    for unit in units:
        out_dir = out_root / unit.name
        run = runs.get(unit.name, {})
        rc, secs = run.get("exit", "-"), run.get("secs", "-")
        notes: list[str] = []
        extra = [f for f in run.get("output_files", ["answer.json"]) if f != "answer.json"]
        if extra:
            notes.append(f"extra files in /output: {extra}")
        try:
            raw = (out_dir / "answer.json").read_bytes()
            if raw.startswith(b"\xef\xbb\xbf"):
                notes.append("BOM")
            answer = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"{unit.name:38} {rc!s:>4} {secs!s:>6}  NO ANSWER: {exc}")
            failures += 1
            continue
        try:
            jsonschema.validate(answer, schema)
            schema_ok = "ok"
        except jsonschema.ValidationError as exc:
            schema_ok = "FAIL"
            notes.append(f"schema: {exc.message}")
        findings = check_claim_rules(answer, unit)
        for f in findings:
            notes.append(f"{f.code} {f.entity_id}#{f.claim_index}: {f.message}")
        # no judge tokenizer installed: a warning only (our claims are <= 300 ASCII characters)
        findings = [f for f in findings if f.code != "claim_tokens_unchecked"]
        preview = claim_penalty_preview(answer, unit)
        reasons_findings = []
        if "submitted_reasons" in answer:
            task = json.loads((unit / "task.json").read_text(encoding="utf-8"))
            # any finding costs reasoning score (a judged reason scores 0, a deny-list hit refuses the unit's)
            reasons_findings = check_submitted_reasons(answer, load_corpus(unit / "corpus"), task["cutoff_date"])
            for f in reasons_findings:
                notes.append(f"reasons {f.code}: {f.message}")
        smoke_ok = "skip"
        if smoke:
            smoke_out = out_dir / "smoke"
            shutil.rmtree(smoke_out, ignore_errors=True)
            smoke_out.mkdir()
            shutil.copy(out_dir / "answer.json", smoke_out / "answer.json")
            smoke_cmd = [sys.executable, "-c", "import sys; from qfbench2_common.smoke import _cli; sys.exit(_cli())",
                         str(unit), str(smoke_out), "--track", "analysis"]
            sp = subprocess.run(smoke_cmd, cwd=KIT, capture_output=True, text=True,
                                env={**os.environ, "PYTHONPATH": str(KIT)})
            (out_dir / "smoke.log").write_text(sp.stdout + sp.stderr, encoding="utf-8")
            smoke_ok = "ok" if sp.returncode == 0 else f"rc{sp.returncode}"
            if sp.returncode != 0:
                notes.append("smoke: " + ((sp.stdout + sp.stderr).strip().splitlines() or [""])[-1][:200])
        bad = (rc not in (0, "-") or schema_ok != "ok" or findings or reasons_findings or extra or preview.get("refused")
               or (preview.get("false") or 0) > 0 or smoke_ok not in ("ok", "skip"))
        failures += bool(bad)
        print(f"{unit.name:38} {rc!s:>4} {secs!s:>6} {run.get('model', '-'):>5} {schema_ok:>6} {str(preview.get('claims')):>6} "
              f"{str(preview.get('false')):>5} {str(preview.get('factor')):>6} {smoke_ok:>6} "
              f"{len(answer.get('submitted_reasons') or []):>7}")
        for n in notes:
            print(f"    - {n}")
    print(f"\nanswers in {out_root}")
    print("PASS" if not failures else f"FAIL: {failures} unit(s) with problems")
    return 1 if failures else 0


def check_in_container(units: list[Path], out_root: Path, smoke: bool, image: str) -> int:
    """Phase 2 inside the Linux checker image, with the repo mounted at /repo."""
    rel = out_root.resolve().relative_to(ROOT).as_posix()
    cmd = ["docker", "run", "--rm", "-v", f"{ROOT}:/repo", "-w", "/repo", "-e", "PYTHONPATH=/repo",
           image, "python", "scripts/local_check.py", "--answers", rel, "--units", *[u.name for u in units]]
    if not smoke:
        cmd.append("--no-smoke")
    print(f"\nchecking inside the Linux image {image} (the kit's scorer needs Linux file APIs)", flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", nargs="*", help="unit ids (default: every unit in kit/units)")
    ap.add_argument("--out", help="directory for the answers (default: results/check-<time>)")
    ap.add_argument("--answers", help="skip running the agent; check the answers in this directory")
    ap.add_argument("--no-smoke", action="store_true", help="skip the qfbench2-smoke harness")
    ap.add_argument("--image", help="run this Docker image instead of the local code")
    ap.add_argument("--env-file", help="with --image: pass this env file (model endpoint) and allow network")
    ap.add_argument("--samples", type=int, help="model replies per batch (PLUTO_SAMPLES; default 5)")
    ap.add_argument("--max-calls", type=int, help="model requests per unit (PLUTO_MAX_CALLS; default 20)")
    ap.add_argument("--checker-image", default=CHECKER_IMAGE,
                    help="Linux image for the checks when this machine cannot run them (Windows)")
    args = ap.parse_args()
    units = list_units(args.units)
    if args.answers:
        out_root = Path(args.answers).resolve()
    else:
        out_root = (Path(args.out) if args.out else ROOT / "results" / time.strftime("check-%Y%m%d-%H%M%S")).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        agent_env = {}
        if args.samples:
            agent_env["PLUTO_SAMPLES"] = str(args.samples)
        if args.max_calls:
            agent_env["PLUTO_MAX_CALLS"] = str(args.max_calls)
        if args.env_file:  # a public provider: its 429s are not House requests; stream to spot dead links
            agent_env.update({"PLUTO_FREE_RATE_LIMITS": "1", "PLUTO_STREAM": "1"})
        run_agent(units, out_root, args.image, args.env_file, agent_env)
    if os.name == "nt":
        return check_in_container(units, out_root, not args.no_smoke, args.checker_image)
    return check_answers(units, out_root, not args.no_smoke)


if __name__ == "__main__":
    sys.exit(main())
