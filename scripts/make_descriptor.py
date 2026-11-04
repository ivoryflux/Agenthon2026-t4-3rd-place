# SPDX-License-Identifier: MIT
"""Write submission/submission.json for a pushed image digest, validated and sealed by the toolkit.

  python scripts/make_descriptor.py --tag v2                 # runs check_pull.py and uses the digest it finds
  python scripts/make_descriptor.py --digest sha256:<64 hex>

Then pack it yourself (asks for the Team Key at a hidden prompt; never paste the key anywhere):
  qfbench2 submission pack --descriptor submission/submission.json --team-number 606 --out submission.zip
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from qfbench2_common.contracts.descriptor import SubmissionDescriptor, seal_descriptor_digest

ROOT = Path(__file__).resolve().parents[1]

HOUSE_MODEL = {
    "name": "nvidia/nemotron-3-super-120b-a12b",
    "version": "rl-030326-fp8",
    "revision": "rl-030326-fp8",
    "training_cutoff": "unpublished",
    "access": "api",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ref = ap.add_mutually_exclusive_group(required=True)
    ref.add_argument("--digest", help="image manifest digest, sha256:<64 hex>")
    ref.add_argument("--tag", help="resolve this tag with the anonymous pull check (check_pull.py) first")
    ap.add_argument("--repository", default="solaimank05/agenthon-pluto-t4")
    ap.add_argument("--registry", default="ghcr.io")
    ap.add_argument("--phase", default="dev", choices=["dev", "final"])
    ap.add_argument("--out", default=str(ROOT / "submission" / "submission.json"))
    args = ap.parse_args()
    if args.tag:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_pull import check

        rc, digest = check(args.repository, args.registry, tag=args.tag)
        if rc != 0 or not digest:
            sys.exit("the image is not anonymously pullable: no descriptor written (see FAIL above)")
        args.digest = digest
        print()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.digest):
        sys.exit("digest must look like sha256:<64 lowercase hex>")

    body = {
        "schema_version": "1.1.0",
        "interface_version": "2.0",
        "competition_id": f"agenthon2026-analysis-{args.phase}",
        "team_id": "team-set-by-pack",  # `qfbench2 submission pack` replaces this with the derived id
        "track": "analysis",
        "phase": args.phase,
        "category": "api",
        "image": {"registry": args.registry, "repository": args.repository, "digest": args.digest},
        "image_access": "public",
        "models": [HOUSE_MODEL],
        "license": "MIT",
        "descriptor_digest": "sha256:" + "0" * 64,
    }
    sealed = seal_descriptor_digest(body)
    SubmissionDescriptor.from_mapping(sealed)  # raises if anything is invalid
    # `pack` derives team_id from your team number + key and reseals; it refuses a mismatching
    # team_id, so we leave the field out and let pack fill it in.
    sealed.pop("team_id")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sealed, indent=2) + "\n")
    print(f"wrote {out} for {args.registry}/{args.repository}@{args.digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
