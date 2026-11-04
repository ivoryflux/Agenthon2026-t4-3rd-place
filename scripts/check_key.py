# SPDX-License-Identifier: MIT
"""Check the OpenRouter key in .env without printing it.

  python scripts/check_key.py          # key status + today's free-model allowance (uses NO model request)
  python scripts/check_key.py --chat   # also one tiny chat call to MODEL_NAME (uses 1 of the daily requests)

Reads MODEL_ENDPOINT, MODEL_NAME, MODEL_TOKEN and PLUTO_EXTRA_BODY from .env in the repo root.
The key itself is never printed, logged or sent anywhere but MODEL_ENDPOINT. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat", action="store_true", help="also make one chat call (uses 1 daily request)")
    ap.add_argument("--env", default=str(ROOT / ".env"))
    args = ap.parse_args()
    env = load_env(Path(args.env))
    endpoint = env.get("MODEL_ENDPOINT", "").rstrip("/")
    token = env.get("MODEL_TOKEN", "")
    print(f"MODEL_ENDPOINT = {endpoint or '(missing)'}")
    print(f"MODEL_NAME     = {env.get('MODEL_NAME') or '(missing)'}")
    print(f"MODEL_TOKEN    = {'(missing)' if not token else f'set, {len(token)} characters, starts with {token[:6]}'}")
    if not endpoint or not token or token.endswith("REPLACE_ME"):
        print("FAIL  put your key in .env as MODEL_TOKEN=sk-or-v1-... (see README, OpenRouter key)")
        return 1

    req = urllib.request.Request(f"{endpoint}/v1/key", headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = (json.loads(resp.read().decode("utf-8")) or {}).get("data") or {}
    except urllib.error.HTTPError as exc:
        print(f"FAIL  the key was refused (HTTP {exc.code}): create a new key and paste it into .env")
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL  could not reach {endpoint}: {type(exc).__name__}: {exc}")
        return 1
    free = data.get("free_model_daily_requests") or {}
    # (the response's `label` is a masked copy of the key itself, so it is not printed)
    print(f"ok    key accepted: free tier {data.get('is_free_tier')}, "
          f"credit limit remaining {data.get('limit_remaining')}")
    if data.get("limit") is not None and float(data.get("limit") or 0) <= 0:
        print("WARN  this key's credit limit is 0. If --chat then fails with HTTP 402, open "
              "https://openrouter.ai/keys, edit the key and set its credit limit to 1 (with no credits "
              "bought, nothing can be spent either way)")
    if free:
        print(f"ok    free-model requests today: used {free.get('used')}, remaining {free.get('remaining')} "
              f"of {free.get('limit')}")

    if args.chat:
        os.environ.update({k: v for k, v in env.items() if k.startswith(("MODEL_", "PLUTO_"))})
        os.environ["PLUTO_FREE_RATE_LIMITS"] = "1"
        from agent.llm import House

        house = House.from_env()
        reply = house.chat([{"role": "user", "content": "Reply with exactly one word: pong"}],
                           timeout_s=120, max_tokens=50, temperature=0.0, seed=1)
        if reply is None:
            print("FAIL  no reply from the model (see the [pluto] lines above).\n"
                  "      HTTP 404 'No endpoints found': turn on both free-endpoint switches at "
                  "https://openrouter.ai/settings/privacy\n"
                  "      HTTP 402: the key's credit limit is used up (a limit of 0 can do this): edit the key at "
                  "https://openrouter.ai/keys and set the limit to 1\n"
                  "      HTTP 429: the free daily requests are used up; they reset at 06:00 BDT")
            return 1
        print(f"ok    model replied: {reply[:80]!r} ({house.tokens_out} output tokens)")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
