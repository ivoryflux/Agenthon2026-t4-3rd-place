# SPDX-License-Identifier: MIT
"""Offline tests for the agent: synthetic units for the traps, plus every public unit when the kit
is cloned at ./kit. Run: python -m pytest -q tests"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import validate  # noqa: E402
from agent.cli import main  # noqa: E402
from agent.unit import load_unit  # noqa: E402

KIT_UNITS = sorted((ROOT / "kit" / "units").glob("t4-*")) if (ROOT / "kit" / "units").is_dir() else []


def make_unit(tmp: Path, *, target: dict, entities: list[dict], docs: list[dict],
              cutoff: str = "2024-06-30", prompt: str = "Predict it.", root_manifest: bool = True) -> Path:
    unit = tmp / "unit"
    (unit / "corpus").mkdir(parents=True)
    task = {"task_id": "t4-synthetic", "schema_version": "3", "target": target, "prompt": prompt,
            "cutoff_date": cutoff, "interval_level": 0.9, "entities": entities}
    (unit / "task.json").write_text(json.dumps(task))
    files = []
    for d in docs:
        labels = d.pop("_labels")
        (unit / "corpus" / f"{d['doc_id']}.json").write_text(json.dumps(d))
        files.append({"path": f"corpus/{d['doc_id']}.json", "role": "corpus", "sha256": "0" * 64, **labels})
    manifest = {"manifest_version": "2.0", "files": files}
    (unit / ("manifest.json" if root_manifest else "corpus/manifest.json")).write_text(json.dumps(manifest))
    return unit


def run_agent(unit: Path, tmp: Path) -> dict:
    out = tmp / "output" / "answer.json"
    rc = main(["analyze", "--task", str(unit / "task.json"), "--corpus", str(unit / "corpus") + "/",
               "--out", str(out)])
    assert rc == 0
    raw = out.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    return json.loads(raw.decode("utf-8"))


ENTITIES = [
    {"entity_id": "AAA", "name": "Alpha Corp", "prior_year_q_eps": 1.2},
    {"entity_id": "BBB", "name": "Beta Inc", "prior_year_q_eps": 0.4},
]
DOCS = [
    {"doc_id": "EDGAR_A_10Q_20240501", "doc_date": "2024-05-01", "text": "Alpha EPS was 1.30 per share.",
     "_labels": {"entity_ids": ["AAA"]}},
    {"doc_id": "EDGAR_B_10Q_20240801", "doc_date": "2024-08-01", "text": "Beta EPS was 0.90 (post-cutoff).",
     "_labels": {"entity_ids": ["BBB"]}},
    {"doc_id": "MACRO_20240601", "doc_date": "2024-06-01", "text": "Rates rose 25 bps.",
     "_labels": {"shared": True}},
]


def test_regression_answer_is_admissible(tmp_path):
    unit = make_unit(tmp_path, target={"name": "eps_level", "type": "regression"},
                     entities=ENTITIES, docs=[dict(d) for d in DOCS])
    answer = run_agent(unit, tmp_path)
    loaded = load_unit(unit / "task.json", unit / "corpus")
    assert validate.problems(answer, loaded) == []
    assert answer["target_type"] == "regression"
    assert [r["entity_id"] for r in answer["entity_predictions"]] == ["AAA", "BBB"]
    assert all("point_forecast" in r for r in answer["entity_predictions"])


def test_post_cutoff_document_is_never_loaded(tmp_path):
    unit = make_unit(tmp_path, target={"name": "eps_level", "type": "regression"},
                     entities=ENTITIES, docs=[dict(d) for d in DOCS])
    loaded = load_unit(unit / "task.json", unit / "corpus")
    assert "EDGAR_B_10Q_20240801" not in loaded.docs
    assert set(loaded.docs) == {"EDGAR_A_10Q_20240501", "MACRO_20240601"}


def test_entity_binding_and_shared(tmp_path):
    unit = make_unit(tmp_path, target={"name": "eps_level", "type": "regression"},
                     entities=ENTITIES, docs=[dict(d) for d in DOCS], root_manifest=False)
    loaded = load_unit(unit / "task.json", unit / "corpus")
    assert loaded.docs["EDGAR_A_10Q_20240501"].admits("AAA")
    assert not loaded.docs["EDGAR_A_10Q_20240501"].admits("BBB")
    assert loaded.docs["MACRO_20240601"].admits("BBB")


def test_classification_label_from_vocabulary_and_no_target_type_guess(tmp_path):
    unit = make_unit(tmp_path, target={"name": "credit_event_12m", "labels": ["credit_event", "no_event"]},
                     entities=ENTITIES, docs=[dict(d) for d in DOCS],
                     prompt="Give a point_forecast = your predicted probability.")
    answer = run_agent(unit, tmp_path)
    assert "target_type" not in answer  # the task did not declare one: omit rather than guess
    assert {r["label"] for r in answer["entity_predictions"]} == {"no_event"}


def test_ranking_constant_point(tmp_path):
    unit = make_unit(tmp_path, target={"name": "net_change_rank", "type": "ranking"},
                     entities=[{**e, "trailing_change_pct": v} for e, v in zip(ENTITIES, (3.0, -2.0))],
                     docs=[dict(d) for d in DOCS])
    answer = run_agent(unit, tmp_path)
    points = {r["point_forecast"] for r in answer["entity_predictions"]}
    assert len(points) == 1
    assert all("rank" not in r for r in answer["entity_predictions"])


def test_missing_corpus_still_answers(tmp_path):
    unit = make_unit(tmp_path, target={"name": "eps_level", "type": "regression"},
                     entities=ENTITIES, docs=[dict(d) for d in DOCS])
    for f in (unit / "corpus").iterdir():
        f.unlink()
    (unit / "corpus").rmdir()
    (unit / "manifest.json").unlink()
    answer = run_agent(unit, tmp_path)
    loaded = load_unit(unit / "task.json", unit / "corpus")
    assert validate.problems(answer, loaded) == []
    assert all(c["doc_id"] == "task" for r in answer["entity_predictions"] for c in r["claims"])


def test_unreadable_task_exits_zero_and_writes_json(tmp_path):
    (tmp_path / "task.json").write_text("{not json")
    out = tmp_path / "out" / "answer.json"
    assert main(["analyze", "--task", str(tmp_path / "task.json"), "--corpus", str(tmp_path), "--out", str(out)]) == 0
    json.loads(out.read_text())


def test_cli_accepts_verb_as_module(tmp_path):
    unit = make_unit(tmp_path, target={"name": "eps_level", "type": "regression"},
                     entities=ENTITIES, docs=[dict(d) for d in DOCS])
    out = tmp_path / "o" / "answer.json"
    proc = subprocess.run([sys.executable, "-m", "agent", "analyze", "--task", str(unit / "task.json"),
                           "--corpus", str(unit / "corpus"), "--out", str(out)], cwd=ROOT, capture_output=True)
    assert proc.returncode == 0
    assert json.loads(out.read_text())["task_id"] == "t4-synthetic"


@pytest.mark.parametrize("unit", KIT_UNITS, ids=lambda p: p.name)
def test_public_unit_passes_our_validator(unit, tmp_path):
    answer = run_agent(unit, tmp_path)
    loaded = load_unit(unit / "task.json", unit / "corpus")
    assert validate.problems(answer, loaded) == []
    assert answer["task_id"] == loaded.task_id
    for row in answer["entity_predictions"]:
        assert row["interval"]["level"] == 0.9
        assert row["interval"]["lo"] <= row["interval"]["hi"]
