# SPDX-License-Identifier: MIT
"""How far a series' estimates usually move between releases, read from real-time vintage tables.

A vintage table (e.g. ALFRED) prints, for each reference month, the value as published on each
release date:

    reference_month | as_of_2024-08-02 | as_of_2024-09-06
    2024-06 | 158609 | 158548
    2024-07 | -- | 158637

For a row asking for a month's next published estimate (row fields: the series id, a `YYYY-MM`
reference month, the latest pre-cutoff vintage date and the resolving release date), the typical
size of one revision sets a 90% band around the latest estimate: 3 x the median non-zero revision of
the table's four most recent reference months (about the 90-95% point of a heavy-tailed spread),
times sqrt(number of monthly releases until the resolving date). A release that revises months which
had stayed unchanged for two releases or more is an annual or comprehensive update, not a regular
revision, and is left out. Standard library only; reads the document format, knows no series.
"""

from __future__ import annotations

import math
import re
import statistics

from .unit import Doc, Unit

HEADER_RE = re.compile(r"^\s*reference_month\s*\|(.+)$", re.M)
ROW_RE = re.compile(r"^\s*(\d{4}-\d{2})\s*\|(.+)$", re.M)
MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
DATE_RE = re.compile(r"(\d{4})-(\d{2})-\d{2}")
SERIES_RE = re.compile(r"\s*([A-Z][A-Z0-9_.]*)\b")
RECENT_ROWS = 4
SPREAD = 3.0


def parse_table(text: str) -> dict[str, list[float | None]]:
    """reference month -> value per vintage column (None where not yet published)."""
    header = HEADER_RE.search(text)
    if not header:
        return {}
    width = len(header.group(1).split("|"))
    rows: dict[str, list[float | None]] = {}
    for m in ROW_RE.finditer(text, header.end()):
        cells = [c.strip().replace(",", "") for c in m.group(2).split("|")]
        if len(cells) != width:
            continue
        values: list[float | None] = []
        for c in cells:
            try:
                v = float(c)
            except ValueError:
                v = None
            values.append(v if v is None or math.isfinite(v) else None)
        rows[m.group(1)] = values
    return rows


def _update_columns(rows: dict[str, list[float | None]]) -> set[int]:
    """Columns (by index of the later vintage) that revise a value unchanged for 2+ releases."""
    out = set()
    for values in rows.values():
        same = 0
        for j in range(1, len(values)):
            a, b = values[j - 1], values[j]
            if a is None or b is None:
                same = 0
                continue
            if a != b and same >= 2:
                out.add(j)
            same = same + 1 if a == b else 0
    return out


def revision_half(text: str, steps: int = 1) -> float | None:
    rows = parse_table(text)
    if not rows:
        return None
    skip = _update_columns(rows)
    revs = []
    for month in sorted(rows)[-RECENT_ROWS:]:
        values = rows[month]
        for j in range(1, len(values)):
            a, b = values[j - 1], values[j]
            if a is not None and b is not None and a != b and j not in skip:
                revs.append(abs(b - a))
    if not revs:
        return None
    return SPREAD * statistics.median(revs) * math.sqrt(max(steps, 1))


def _months(text: str) -> int | None:
    m = DATE_RE.search(text)
    return int(m.group(1)) * 12 + int(m.group(2)) if m else None


def _steps(row: dict) -> int:
    """Monthly releases between the latest pre-cutoff vintage and the resolving release (>= 1)."""
    start = next((v for k, v in row.items() if "vintage" in k.lower() and isinstance(v, str) and _months(v)), None)
    end = next((v for k, v in row.items() if ("resolv" in k.lower() or "release" in k.lower())
                and isinstance(v, str) and _months(v)), None)
    if start is None or end is None:
        return 1
    return max(1, _months(end) - _months(start))


def table_for(unit: Unit, row: dict) -> tuple[Doc, str] | None:
    """The entity's vintage table and its reference month, matched by a series id the row names."""
    values = {v for v in row.values() if isinstance(v, str)}
    month = next((v for v in row.values() if isinstance(v, str) and MONTH_RE.match(v)), None)
    if month is None:
        return None
    for doc in unit.docs.values():
        if not doc.admits(row["entity_id"]) or "reference_month" not in doc.text:
            continue
        series = SERIES_RE.match(doc.title or doc.text)
        if series and series.group(1) in values and month in parse_table(doc.text):
            return doc, month
    return None


def half_width(unit: Unit, row: dict) -> float | None:
    found = table_for(unit, row)
    return revision_half(found[0].text, _steps(row)) if found else None
