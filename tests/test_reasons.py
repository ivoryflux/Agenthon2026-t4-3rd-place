# SPDX-License-Identifier: MIT
"""submitted_reasons: quote location, the filters, and the kit's own checker on real answers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from agent import reasons  # noqa: E402
from agent.unit import Doc, Unit  # noqa: E402

TEXT = ("Net interest income decreased $1.1 billion to $10.5 billion, primarily due to higher deposit "
        "costs. Provision for credit losses was $1.5 billion... Average deposits decreased $56.9 billion.")


def test_locate_ignores_case_spacing_and_punctuation():
    s, e = reasons.locate(TEXT, "net interest income decreased $1.1 billion to $10.5 billion primarily")
    assert TEXT[s:e].startswith("Net interest income decreased") and TEXT[s:e].endswith("primarily")
    assert reasons.locate(TEXT, "this text appears in no document of the corpus at all") is None
    s, e = reasons.locate(TEXT, "Provision for credit losses was $1.5 billion ... Average deposits decreased $56.9 billion")
    assert "deposits" in TEXT[s:e] or "Provision" in TEXT[s:e]
    s, e = reasons.locate(TEXT, "Net interest income decreased $1.1 billion to $10.5 billion, mostly because of things")
    assert TEXT[s:e].startswith("Net interest income")


def unit_with(text: str) -> Unit:
    u = Unit(task={}, task_id="t", target_type="regression", target_name="x", labels=None, level=0.9,
             cutoff=date(2024, 12, 31), prompt="p", entities=[{"entity_id": "A"}, {"entity_id": "B"}],
             entity_ids=["A", "B"])
    u.docs["D1"] = Doc("D1", date(2024, 6, 1), text, entity_ids=frozenset({"A"}))
    return u


def answer():
    return {"task_id": "t", "entity_predictions": [
        {"entity_id": "A", "point_forecast": 1.0, "interval": {"level": 0.9, "lo": 0.0, "hi": 2.0}, "claims": []},
        {"entity_id": "B", "point_forecast": 2.0, "interval": {"level": 0.9, "lo": 1.0, "hi": 3.0}, "claims": []}]}


def test_build_reasons_filters():
    u = unit_with(TEXT)
    good = {"doc_id": "D1", "premise": "Net interest income decreased $1.1 billion to $10.5 billion",
            "mechanism": "Lower NII cuts earnings.", "answer_implication": "Supports a lower value for A.",
            "entities": ["A", "ZZZ"]}
    props = [good, dict(good),  # duplicate
             {**good, "mechanism": "See units/ in the files."},  # deny list
             {**good, "premise": "invented words that are not in any document here"},
             {**good, "premise": "Provision for credit losses was $1.5 billion", "doc_id": "WRONG"}]
    out = reasons.build_reasons(u, props, answer())
    assert [r["reason_id"] for r in out] == ["r1", "r2"]
    assert out[0]["scope"] == {"entities": ["A"]}
    c = out[0]["citations"][0]
    assert out[0]["premise"] in TEXT[c["span_start"]:c["span_end"]]
    assert c["span_end"] - c["span_start"] <= reasons.CONTEXT_MAX_CHARS
    assert out[1]["citations"][0]["doc_id"] == "D1"  # found in another document than the one named


def test_reasons_skipped_when_answer_is_over_the_byte_cap():
    big = answer()
    big["entity_predictions"] = [dict(big["entity_predictions"][0], entity_id=f"E{i:03d}_" + "x" * 40) for i in range(40)]
    good = {"doc_id": "D1", "premise": "Net interest income decreased $1.1 billion to $10.5 billion",
            "mechanism": "m", "answer_implication": "a"}
    assert reasons.build_reasons(unit_with(TEXT), [good], big) == []


@pytest.mark.skipif(not (ROOT / "kit" / "units").is_dir(), reason="kit not cloned at ./kit")
def test_reasons_pass_the_kit_checker_end_to_end(tmp_path):
    from fake_house import FakeHouse
    sys.path.insert(0, str(ROOT / "kit"))
    from baselines.guardrails_example.citation_rail import check_submitted_reasons, load_corpus
    unit = ROOT / "kit" / "units" / "t4-credit-event-2023"
    out = tmp_path / "answer.json"
    with FakeHouse("good") as fake:
        env = {**os.environ, "MODEL_ENDPOINT": fake.url, "MODEL_TOKEN": "t", "MODEL_NAME": "fake", "PYTHONPATH": str(ROOT)}
        env.pop("PLUTO_EXTRA_BODY", None)
        subprocess.run([sys.executable, "-m", "agent", "analyze", "--task", str(unit / "task.json"), "--corpus",
                        str(unit / "corpus"), "--out", str(out)], cwd=ROOT, env=env, check=True, capture_output=True)
    ans = json.loads(out.read_text())
    assert len(ans["submitted_reasons"]) == 1
    task = json.loads((unit / "task.json").read_text())
    assert check_submitted_reasons(ans, load_corpus(unit / "corpus"), task["cutoff_date"]) == []


def test_parse_accepts_bare_lists_fences_and_cut_off_replies():
    one = {"doc_id": "d", "premise": "a b c d e f g", "mechanism": "m", "answer_implication": "i"}
    two = {**one, "premise": "h i j k l m n"}
    assert reasons.parse(json.dumps({"reasons": [one, two]})) == [one, two]
    assert reasons.parse("Here you go:\n```json\n" + json.dumps([one, two]) + "\n```") == [one, two]
    assert reasons.parse("Note {x} first. " + json.dumps({"reasons": [one]})) == [one]
    cut = json.dumps({"reasons": [one, two, one]})[:-30]
    assert reasons.parse(cut) == [one, two]
    assert reasons.parse("no json here") == [] and reasons.parse(None) == []


def test_parse_reads_unescaped_quotes_in_premises():
    reply = ('{ "reasons": [ { "doc_id": "EDGAR_AAPL_10Q", "premise": "Apple Inc. ("Apple" or the '
             '"Company") reported diluted earnings per share of $2.18", "mechanism": "Seasonal peak.", '
             '"answer_implication": "Supports beat.", "entities": ["AAPL"], "reason_id": "r1" }, '
             '{ "doc_id": "EDGAR_AAPL_10K", "premise": "Services net sales increased "significantly" '
             'during the year", "mechanism": "Mix shift.", "answer_implication": "Margin support.", '
             '"entities": ["AAPL", "MSFT"] } ] }')
    got = reasons.parse(reply)
    assert [r["doc_id"] for r in got] == ["EDGAR_AAPL_10Q", "EDGAR_AAPL_10K"]
    assert got[0]["premise"] == 'Apple Inc. ("Apple" or the "Company") reported diluted earnings per share of $2.18'
    assert got[0]["answer_implication"] == "Supports beat." and got[0]["entities"] == ["AAPL"]
    assert got[1]["premise"] == 'Services net sales increased "significantly" during the year'
    assert got[1]["entities"] == ["AAPL", "MSFT"]


def test_citation_is_the_premise_passage():
    table = ("Intro paragraph about the series.\n\nreference_month | as_of_2024-08-02 | as_of_2024-09-06\n"
             "2024-06 | 158609 | 158548\n2024-07 | -- | 158637\n\nREVISION NOTES follow here.")
    s = table.index("2024-07 | --")
    e = s + len("2024-07 | -- | 158637")
    a, b = reasons.passage(table, s, e)
    assert table[a:b].startswith("reference_month") and table[a:b].endswith("158637")
    long = "\n".join(f"line {i} " + "x" * 50 for i in range(200))
    s = long.index("line 100 ")
    a, b = reasons.passage(long, s, s + 20)
    assert a <= s and b >= s + 20 and b - a <= reasons.CONTEXT_MAX_CHARS
    assert long[a:b].startswith("line ") and (b == len(long) or long[b] == "\n")
    assert reasons.passage("abc", 0, 3) == (0, 3)


def test_reasons_that_argue_against_a_submitted_label_are_dropped():
    u = unit_with(TEXT)
    u.target_type, u.labels = "classification", ["credit_event", "no_event"]
    ans = {"task_id": "t", "entity_predictions": [
        {"entity_id": "A", "label": "credit_event", "interval": {"level": 0.9, "lo": 0, "hi": 1}, "claims": []},
        {"entity_id": "B", "label": "no_event", "interval": {"level": 0.9, "lo": 0, "hi": 1}, "claims": []}]}
    assert reasons.contradicts(u, "Supports no_event for A; justifies the wide interval.", ans)
    assert not reasons.contradicts(u, "Supports credit_event for A and no_event for B.", ans)
    assert not reasons.contradicts(u, "Supports credit_event for A. Supports no_event for B.", ans)
    assert reasons.contradicts(u, "Supports credit_event for A. Implies credit event risk for B too.", ans)
    assert not reasons.contradicts(u, "Raises default risk for A.", ans)
    assert not reasons.contradicts(u, "Supports credit_event for A; a b c no_event elsewhere.", ans)  # "a" is not "A"
    base = {"doc_id": "D1", "premise": "Net interest income decreased $1.1 billion to $10.5 billion",
            "mechanism": "Lower income weakens coverage."}
    props = [{**base, "answer_implication": "Supports no_event for A."},
             {**base, "answer_implication": "Supports credit_event for A.", "entities": ["A"]}]
    out = reasons.build_reasons(u, props, ans)
    assert len(out) == 1 and out[0]["answer_implication"] == "Supports credit_event for A."
    assert not reasons.contradicts(unit_with(TEXT), "Supports no_event for A.", ans)  # regression unit
