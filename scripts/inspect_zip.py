# SPDX-License-Identifier: MIT
"""Check a packed submission.zip the way the organizers' intake does, without the Team Key.

  python scripts/inspect_zip.py submission.zip
  python scripts/inspect_zip.py submission.zip --phase final     # a Final descriptor

Checks: exactly submission.json + team-claim.json at the root; claim schema 2.0 and team number;
the claim's descriptor_sha256 equals the sha256 of the exact submission.json bytes; the descriptor
validates with the toolkit and its digest is sealed; phase/competition match --phase (default dev). Prints the
team_id so you can compare it with `python -m qfbench2_common.cli submission alias --team-number N`.

With --team-key-file PATH it asks the organizers' toolkit (`submission alias --team-key-file`) for
the team_id that key gives and prints MATCH / NO MATCH. This script never opens the key file
itself; keep that file OUTSIDE the repo (never in .env: local_eval passes .env into the container).
On Windows the toolkit always refuses a key file (it requires Unix mode 600, which Windows
files never report), so there run `submission alias` and paste the key at the hidden prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", nargs="?", default="submission.zip")
    ap.add_argument("--team-number", type=int, default=606)
    ap.add_argument("--phase", default="dev", choices=["dev", "final"], help="the phase the zip is for")
    ap.add_argument("--team-key-file", help="file holding only the Team Key (outside the repo)")
    args = ap.parse_args()
    problems: list[str] = []
    with zipfile.ZipFile(args.zip) as z:
        names = sorted(z.namelist())
        if names != ["submission.json", "team-claim.json"]:
            problems.append(f"zip must hold exactly submission.json and team-claim.json, has {names}")
        raw = z.read("submission.json") if "submission.json" in names else b"{}"
        claim = json.loads(z.read("team-claim.json")) if "team-claim.json" in names else {}
    desc = json.loads(raw)

    print(f"team-claim.json : schema {claim.get('schema_version')}, site_team_id {claim.get('site_team_id')}")
    print(f"submission.json : team_id {desc.get('team_id')}, phase {desc.get('phase')}, "
          f"competition {desc.get('competition_id')}, category {desc.get('category')}")
    print(f"image           : {desc.get('image', {}).get('registry')}/{desc.get('image', {}).get('repository')}"
          f"@{desc.get('image', {}).get('digest')}")
    if claim.get("schema_version") != "2.0":
        problems.append("team-claim.json schema_version must be '2.0'")
    if claim.get("site_team_id") != args.team_number:
        problems.append(f"site_team_id is {claim.get('site_team_id')}, expected {args.team_number}")
    if claim.get("descriptor_sha256") != hashlib.sha256(raw).hexdigest():
        problems.append("descriptor_sha256 does not match the submission.json bytes in this zip")
    if "team_key" in claim or "team_key" in desc:
        problems.append("a team_key field is present: never upload this zip")
    if desc.get("phase") != args.phase or desc.get("competition_id") != f"agenthon2026-analysis-{args.phase}":
        problems.append(f"not a {args.phase} descriptor (phase {args.phase} / agenthon2026-analysis-{args.phase}); "
                        f"it says phase {desc.get('phase')} / {desc.get('competition_id')}")
    try:
        from qfbench2_common.contracts.descriptor import SubmissionDescriptor, seal_descriptor_digest

        SubmissionDescriptor.from_mapping(desc)
        if seal_descriptor_digest(dict(desc)).get("descriptor_digest") != desc.get("descriptor_digest"):
            problems.append("descriptor_digest is not sealed correctly")
    except ImportError:
        print("(toolkit not installed: descriptor schema not checked)")
    except Exception as exc:
        problems.append(f"descriptor invalid: {exc}")

    if args.team_key_file:
        cmd = [sys.executable, "-m", "qfbench2_common.cli", "submission", "alias",
               "--team-number", str(args.team_number), "--team-key-file", args.team_key_file]
        out = subprocess.run(cmd, capture_output=True, text=True)
        derived = out.stdout.strip().splitlines()[-1].strip() if out.returncode == 0 and out.stdout.strip() else ""
        if not derived.startswith("team-"):
            problems.append("the toolkit could not read the key file: " + (out.stderr or out.stdout).strip()[-300:])
        elif derived == desc.get("team_id"):
            print(f"MATCH  the key file gives {derived}, the same team_id as the zip")
        else:
            problems.append(f"NO MATCH: the key file gives {derived}, the zip has {desc.get('team_id')} "
                            "(the zip was packed with a different key or team number)")

    if problems:
        for p in problems:
            print(f"FAIL  {p}")
        return 1
    print("\nOK    the zip is well formed. If the upload still reads 'Submitting', compare the team_id above")
    print("      with: python -m qfbench2_common.cli submission alias --team-number", args.team_number)
    return 0


if __name__ == "__main__":
    sys.exit(main())
