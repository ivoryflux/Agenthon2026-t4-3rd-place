# SPDX-License-Identifier: MIT
"""Read one Track 4 unit the way the scorer does, without trusting anything we cannot verify.

Mirrors `qfbench2_track_analysis.corpus` (scorer 5.2.2):
- a citable document is one declared `role: corpus` at `corpus/<doc_id>.json` in the unit manifest
  (`/input/manifest.json`, else `/input/corpus/manifest.json`; `corpus/manifest.json` itself is the
  index, never a document), whose JSON carries an ISO `doc_date` and a flat `text` string;
- a document dated after the cutoff is dropped here, before anything reads it (embargo);
- entity E may cite a document only if the manifest lists E in `entity_ids` or marks it `shared`;
  when both manifests are present, a document must be admitted by both;
- the task table (`doc_id: "task"`) is one line per `entities` row,
  `json.dumps(row, ensure_ascii=False, separators=(", ", ": "))`, joined by "\n"; an entity may
  cite only a slice inside its own row.

Standard library only. Every reader here is defensive: a broken file is skipped, never raised.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

TASK_DOC_ID = "task"
DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TARGET_TYPES = ("classification", "regression", "ranking")
MAX_DOC_BYTES = 8 * 1024 * 1024


def parse_date(value: Any) -> date | None:
    if not isinstance(value, str) or not ISO_DATE_RE.match(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def task_table(entities: list[dict]) -> tuple[str, dict[str, tuple[int, int]]]:
    """The text a `doc_id: "task"` citation indexes, and each entity's [start, end) row."""
    lines: list[str] = []
    ranges: dict[str, tuple[int, int]] = {}
    offset = 0
    for row in entities:
        line = json.dumps(row, ensure_ascii=False, separators=(", ", ": "))
        ranges[row["entity_id"]] = (offset, offset + len(line))
        lines.append(line)
        offset += len(line) + 1
    return "\n".join(lines), ranges


@dataclass
class Doc:
    doc_id: str
    doc_date: date
    text: str
    title: str = ""
    doc_type: str = ""
    entity_ids: frozenset[str] = frozenset()
    shared: bool = False

    def admits(self, entity_id: str) -> bool:
        return self.shared or entity_id in self.entity_ids


@dataclass
class Unit:
    task: dict
    task_id: str
    target_type: str | None  # None: the task does not say; then the answer omits target_type
    target_name: str
    labels: list[str] | None
    level: float
    cutoff: date
    prompt: str
    entities: list[dict]
    entity_ids: list[str]
    docs: dict[str, Doc] = field(default_factory=dict)  # citable, dated <= cutoff
    table_text: str = ""
    row_ranges: dict[str, tuple[int, int]] = field(default_factory=dict)
    timeout_s: float = 600.0
    notes: list[str] = field(default_factory=list)

    def docs_for(self, entity_id: str) -> list[Doc]:
        """Documents this entity may cite: its own first, then shared; newest first in each."""
        own = [d for d in self.docs.values() if entity_id in d.entity_ids]
        shared = [d for d in self.docs.values() if d.shared and entity_id not in d.entity_ids]
        key = lambda d: (d.doc_date, d.doc_id)  # noqa: E731
        return sorted(own, key=key, reverse=True) + sorted(shared, key=key, reverse=True)

    def row_text(self, entity_id: str) -> str:
        start, end = self.row_ranges[entity_id]
        return self.table_text[start:end]


def _read_json(path: Path) -> Any:
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_DOC_BYTES:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return None


def _manifest_labels(manifest: Any) -> dict[str, tuple[frozenset[str], bool]] | None:
    """doc_id -> (entity_ids, shared) for every declared corpus document, or None if unusable."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        return None
    out: dict[str, tuple[frozenset[str], bool]] = {}
    for entry in manifest["files"]:
        if not isinstance(entry, dict) or entry.get("role") != "corpus":
            continue
        path = entry.get("path")
        if not isinstance(path, str) or path == "corpus/manifest.json":
            continue
        parts = path.split("/")
        if len(parts) != 2 or parts[0] != "corpus" or not parts[1].endswith(".json"):
            continue
        doc_id = parts[1][: -len(".json")]
        if not DOC_ID_RE.match(doc_id) or unicodedata.normalize("NFC", doc_id) != doc_id:
            continue
        ids = entry.get("entity_ids")
        shared = entry.get("shared") is True
        ent = frozenset(x for x in ids if isinstance(x, str)) if isinstance(ids, list) else frozenset()
        if shared and ent:  # both at once is an organizer fault; trust neither label
            continue
        out[doc_id] = (ent, shared)
    return out


def _timeout_from_card(unit_dir: Path) -> float | None:
    try:
        import tomllib

        card = tomllib.loads((unit_dir / "card.toml").read_text(encoding="utf-8"))
        value = float((card.get("agent") or {}).get("timeout_sec"))
        return value if math.isfinite(value) and value > 0 else None
    except Exception:  # noqa: BLE001 - no card, unreadable card, no field: use the default
        return None


def load_unit(task_path: Path, corpus_dir: Path) -> Unit:
    """Load the task (must succeed) and the corpus (best effort)."""
    task = json.loads(Path(task_path).read_text(encoding="utf-8"))
    if not isinstance(task, dict):
        raise ValueError("task.json is not an object")
    entities = [e for e in task.get("entities") or [] if isinstance(e, dict) and isinstance(e.get("entity_id"), str)]
    target = task.get("target") if isinstance(task.get("target"), dict) else {}
    ttype = task.get("target_type") if isinstance(task.get("target_type"), str) else target.get("type")
    labels = target.get("labels")
    labels = [x for x in labels if isinstance(x, str) and x] if isinstance(labels, list) else None
    level = task.get("interval_level", 0.9)
    level = float(level) if isinstance(level, (int, float)) and not isinstance(level, bool) else 0.9
    cutoff = parse_date(task.get("cutoff_date")) or date.min
    unit = Unit(
        task=task,
        task_id=str(task.get("task_id", "")),
        target_type=ttype if ttype in TARGET_TYPES else None,
        target_name=str(target.get("name") or ""),
        labels=labels or None,
        level=level,
        cutoff=cutoff,
        prompt=str(task.get("prompt") or ""),
        entities=entities,
        entity_ids=[e["entity_id"] for e in entities],
    )
    if cutoff == date.min:
        unit.notes.append("task has no usable cutoff_date: no corpus document is citable")
    try:
        unit.table_text, unit.row_ranges = task_table(task.get("entities") or [])
    except Exception as exc:  # noqa: BLE001 - malformed rows: no task-table citations
        unit.notes.append(f"task table unavailable: {exc}")
    corpus_dir = Path(corpus_dir)
    unit_dir = corpus_dir.parent
    timeout = _timeout_from_card(unit_dir)
    if timeout:
        unit.timeout_s = timeout

    manifests = [m for m in (_manifest_labels(_read_json(unit_dir / "manifest.json")),
                             _manifest_labels(_read_json(corpus_dir / "manifest.json"))) if m]
    if not manifests or cutoff == date.min:
        unit.notes.append("no usable manifest or cutoff: corpus documents are not cited")
        return unit
    primary = manifests[0]  # the scorer reads the unit-root manifest first
    for doc_id, (ent, shared) in sorted(primary.items()):
        for other in manifests[1:]:
            # admitted by both manifests: "shared" admits everyone, so it intersects as "all"
            o_ent, o_shared = other.get(doc_id, (frozenset(), False))
            if shared and o_shared:
                continue
            ent = o_ent if shared else ent if o_shared else ent & o_ent
            shared = False
        raw = _read_json(corpus_dir / f"{doc_id}.json")
        if not isinstance(raw, dict):
            continue
        doc_date = parse_date(raw.get("doc_date"))
        text = raw.get("text")
        if doc_date is None or doc_date > cutoff or not isinstance(text, str) or not text.strip():
            continue  # undated, post-cutoff (embargo) or no flat text: never read, never cited
        unit.docs[doc_id] = Doc(
            doc_id=doc_id,
            doc_date=doc_date,
            text=text,
            title=str(raw.get("title") or ""),
            doc_type=str(raw.get("doc_type") or raw.get("form_type") or ""),
            entity_ids=ent,
            shared=shared,
        )
    return unit
