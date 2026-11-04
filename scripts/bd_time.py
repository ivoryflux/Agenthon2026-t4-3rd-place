# SPDX-License-Identifier: MIT
"""Print the current Bangladesh time (Asia/Dhaka, UTC+6) taken from the network, not this machine.

  python scripts/bd_time.py            # 2026-09-30 17:03 BDT (UTC+6)
  python scripts/bd_time.py --date     # 2026-09-30   (journal file name)

Reads the HTTP `Date` header of a few well-known HTTPS servers and uses the median, so a wrong
local clock never ends up in the journal. Bangladesh has no daylight saving, so UTC+6 is exact.
Standard library only.
"""

from __future__ import annotations

import argparse
import email.utils
import statistics
import sys
import urllib.request
from datetime import datetime, timedelta, timezone

SOURCES = ("https://www.google.com", "https://github.com", "https://www.cloudflare.com")
BDT = timezone(timedelta(hours=6), "BDT")


def network_utc() -> datetime:
    stamps = []
    for url in SOURCES:
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "bd-time"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                header = resp.headers.get("Date")
        except Exception as exc:  # an error response still carries a Date header
            header = getattr(getattr(exc, "headers", None), "get", lambda _k: None)("Date")
        if header:
            stamps.append(email.utils.parsedate_to_datetime(header).timestamp())
    if not stamps:
        sys.exit("could not read the time from any server (no network?)")
    return datetime.fromtimestamp(statistics.median(stamps), tz=timezone.utc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", action="store_true", help="print only YYYY-MM-DD")
    args = ap.parse_args()
    now = network_utc().astimezone(BDT)
    print(now.strftime("%Y-%m-%d") if args.date else now.strftime("%Y-%m-%d %H:%M BDT (UTC+6)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
