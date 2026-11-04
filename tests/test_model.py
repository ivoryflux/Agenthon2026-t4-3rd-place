# SPDX-License-Identifier: MIT
"""The House-model stage against a fake House route: every reply shape must leave a valid answer,
good replies must be used, and the request budget and time limit must hold."""

from __future__ import annotations

import json
import statistics
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from agent import fallback, model, validate  # noqa: E402
from agent.unit import load_unit  # noqa: E402
from fake_house import FakeHouse  # noqa: E402

UNITS = ROOT / "kit" / "units"
KIT_UNITS = sorted(UNITS.glob("t4-*")) if UNITS.is_dir() else []
needs_kit = pytest.mark.skipif(not KIT_UNITS, reason="kit not cloned at ./kit")


def run_unit(unit: Path, fake: FakeHouse, tmp: Path, **env) -> tuple[dict, str, float]:
    out = tmp / unit.name / "answer.json"
    full_env = {**os.environ, "MODEL_ENDPOINT": fake.url, "MODEL_TOKEN": "test", "MODEL_NAME": "fake",
                "PYTHONPATH": str(ROOT), "PLUTO_BACKOFF_SCALE": "0.01", **env}
    full_env.pop("PLUTO_EXTRA_BODY", None)
    t0 = time.monotonic()
    proc = subprocess.run([sys.executable, "-m", "agent", "analyze", "--task", str(unit / "task.json"),
                           "--corpus", str(unit / "corpus") + "/", "--out", str(out)],
                          cwd=ROOT, env=full_env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(out.read_text(encoding="utf-8")), proc.stderr, time.monotonic() - t0


def loaded(unit: Path):
    return load_unit(unit / "task.json", unit / "corpus")


@needs_kit
@pytest.mark.parametrize("unit", KIT_UNITS, ids=lambda p: p.name)
def test_good_replies_are_used_on_every_public_unit(unit, tmp_path):
    with FakeHouse("good") as fake:
        answer, log, _ = run_unit(unit, fake, tmp_path)
        n_requests = len(fake.requests)
    u = loaded(unit)
    assert validate.problems(answer, u) == []
    assert f"{len(u.entity_ids)}/{len(u.entity_ids)} entities from the model" in log
    assert n_requests <= 20
    body = fake.requests[0]
    assert body["max_tokens"] <= 4000 and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "n" not in body


@needs_kit
@pytest.mark.parametrize("mode", ["garbage", "truncated", "partial", "badvalues", "http500", "mixed"])
@pytest.mark.parametrize("name", ["t4-eps-growth-2024Q3-banks", "t4-cotpos-202411-us10",
                                  "t4-postearn-20240201-megacap", "t4-macrorev-20240930-us6"])
def test_bad_replies_never_break_the_answer(mode, name, tmp_path):
    unit = UNITS / name
    with FakeHouse(mode) as fake:
        answer, log, _ = run_unit(unit, fake, tmp_path)
        n_requests = len(fake.requests)
    u = loaded(unit)
    assert validate.problems(answer, u) == []
    assert n_requests <= 20, n_requests
    if mode in ("garbage", "http500"):
        fb = {p.entity_id: p for p in fallback.predict(u)}
        for row in answer["entity_predictions"]:
            assert row["point_forecast"] == pytest.approx(fb[row["entity_id"]].point, rel=1e-5, abs=1e-9)


@needs_kit
def test_request_budget_is_never_exceeded(tmp_path):
    unit = UNITS / "t4-eps-growth-2024Q3-banks"
    with FakeHouse("http500") as fake:
        run_unit(unit, fake, tmp_path, PLUTO_MAX_CALLS="7")
        assert len(fake.requests) <= 7
    with FakeHouse("http500") as fake:
        run_unit(unit, fake, tmp_path, PLUTO_MAX_CALLS="99")  # capped at the House's 25
        assert len(fake.requests) <= 25


@needs_kit
def test_slow_model_respects_the_time_limit(tmp_path):
    unit = UNITS / "t4-fomc-curve-20240918"
    with FakeHouse("slow", delay=30) as fake:
        answer, log, secs = run_unit(unit, fake, tmp_path, PLUTO_TIMEOUT_S="200", PLUTO_BACKOFF_SCALE="1")
    # deadline = 200 - 75 = 125 s; the model stage stops 90 s earlier (35 s) to leave the reasons call
    # its time; a call needs >= 20 s left to start and is cut at its own timeout
    assert secs < 125, secs
    assert validate.problems(answer, loaded(unit)) == []
    assert "submitted_reasons" in answer, log[-1500:]


@needs_kit
def test_ranking_uses_model_order(tmp_path):
    unit = UNITS / "t4-cotpos-202411-us10"
    with FakeHouse("good") as fake:
        answer, _, _ = run_unit(unit, fake, tmp_path)
    points = [r["point_forecast"] for r in answer["entity_predictions"]]
    assert len(set(points)) > 1  # not the constant fallback


def test_parse_reply_shapes():
    class U:
        labels = ["up", "down"]
    ids = ["AAA", "BBB", "CCC"]
    fenced = '```json\n{"predictions": [{"entity_id": "aaa", "label": "Up", "point": "+0.30", "lo": 0.5, "hi": 0.1}]}\n```'
    got = model.parse_reply(fenced, U, ids)
    assert got["AAA"]["label"] == "up" and got["AAA"]["point"] == 0.3
    assert got["AAA"]["lo"] == 0.1 and got["AAA"]["hi"] == 0.5
    cut = '{"predictions": [{"entity_id": "AAA", "point": 1, "lo": 0, "hi": 2}, {"entity_id": "BBB", "point": 2, "lo'
    assert set(model.parse_reply(cut, U, ids)) == {"AAA"}
    bad = '{"predictions": [{"entity_id": "AAA", "point": "NaN"}, {"entity_id": "ZZZ", "point": 1}, {"entity_id": "BBB", "label": "sideways"}]}'
    assert model.parse_reply(bad, U, ids) == {}
    dup = '{"predictions": [{"entity_id": "AAA", "point": 1, "lo": 0, "hi": 2}, {"entity_id": "AAA", "point": 9, "lo": 8, "hi": 10}]}'
    assert model.parse_reply(dup, U, ids)["AAA"]["point"] == 1
    assert model.parse_reply(None, U, ids) == {} and model.parse_reply("no json here", U, ids) == {}
    assert model.parse_reply('{"predictions": [{"entity_id": "CCC", "point": 1e400}]}', U, ids) == {}


def test_aggregate_median_majority_and_plausibility():
    class U:
        labels = ["up", "down"]
        target_type = "classification"
    fb = fallback.Prediction("AAA", "up", 100.0, 90.0, 110.0, "level:x", ref=100.0)
    samples = [{"label": "down", "point": 101.0, "lo": 99.0, "hi": 103.0},
               {"label": "down", "point": 98.0, "lo": 97.0, "hi": 100.0},
               {"label": "up", "point": 1e6, "lo": 0.0, "hi": 2e6}]  # units mistake: dropped
    agg = model.aggregate(samples, fb, U)
    assert agg.label == "down" and agg.point == pytest.approx(99.5)
    assert agg.lo <= 98.0 and agg.hi >= 101.0


def test_combine_blends_toward_the_reference_and_covers_it():
    class U:
        prompt = "predict the growth in percent"
    fb = fallback.Prediction("GS", None, 0.0, -10.0, 10.0, "zero", ref=0.0)
    pred = fallback.Prediction("GS", None, 180.0, 150.0, 210.0, "model")
    out = model.combine(pred, fb, U, blend=0.5, widen=2.0)
    assert out.point == 90.0
    assert out.lo <= 0.0 and out.hi >= 240.0  # covers the reference and the widened model band
    level_fb = fallback.Prediction("X", "up", 2.0, 1.8, 2.2, "level:prior_eps", ref=2.0)
    pred = fallback.Prediction("X", "up", 3.0, 2.9, 3.1, "model")
    out = model.combine(pred, level_fb, U, blend=0.5, widen=2.0)
    assert out.point == 2.5 and out.lo == 2.0 and out.hi == pytest.approx(3.2)
    narrow = model.combine(fallback.Prediction("X", "up", 2.0, 1.99, 2.01, "model"), level_fb, U, blend=0.5, widen=2.0)
    assert narrow.point == 2.0 and narrow.lo == pytest.approx(1.95) and narrow.hi == pytest.approx(2.05)  # width floor
    echo = model.combine(fallback.Prediction("X", "up", 2.0, 2.0, 2.0, "model"), level_fb, U, blend=0.5, widen=2.0)
    assert echo.lo == pytest.approx(1.8) and echo.hi == pytest.approx(2.2)  # zero width: the model-free band
    none_fb = fallback.Prediction("P", "no_event", 0.5, 0.0, 1.0, "none", ref=None)
    pred = fallback.Prediction("P", "no_event", 0.05, 0.0, 0.2, "model")

    class P:
        prompt = "point_forecast = your predicted PROBABILITY"
    out = model.combine(pred, none_fb, P, blend=0.5, widen=2.0)
    assert out.point == 0.05 and out.lo == 0.0 and out.hi == pytest.approx(0.35)
    zero = model.combine(fallback.Prediction("P", "no_event", 0.0, 0.0, 0.0, "model"), none_fb, P, blend=0.5, widen=2.0)
    assert zero.lo == 0.0 and zero.hi == pytest.approx(0.5)
    raw = model.combine(fallback.Prediction("GS", None, 180.0, 150.0, 210.0, "model"), fb, U, blend=1.0, widen=1.0)
    assert raw.point == 180.0 and raw.lo == 0.0 and raw.hi == 210.0


def _level_fbs(refs: dict[str, float]) -> dict[str, fallback.Prediction]:
    return {e: fallback.Prediction(e, "up", r, 0.9 * r, 1.1 * r, "level:latest_estimate", ref=r) for e, r in refs.items()}


def test_change_scale_points_are_dropped_when_most_points_are_changes():
    class U:
        target_type = "classification"
        labels = ["up", "down"]
        prompt = "predict the revised value"
    fbs = _level_fbs({"A": 289587.0, "B": 158637.0, "C": 1237.0})
    # the model answered the revision (+142, -86, -9) instead of the revised level
    replies = {"A": [{"label": "up", "point": 142.0, "lo": -400.0, "hi": 600.0}],
               "B": [{"label": "down", "point": -86.0, "lo": -200.0, "hi": 20.0}],
               "C": [{"label": "down", "point": -9.0, "lo": -30.0, "hi": 10.0}]}
    small_ok = model.small_points_ok(replies, fbs)
    assert small_ok is False
    agg = model.aggregate(replies["A"], fbs["A"], U, small_ok)
    assert agg.label == "up" and agg.point == 289587.0 and agg.source == "model:label"
    out = model.combine(agg, fbs["A"], U, 0.5, 2.0, None)
    assert (out.lo, out.hi) == (fbs["A"].lo, fbs["A"].hi)  # the model-free band, not widened
    assert model.level_scales(replies, fbs, 2.0, small_ok) == {}


def test_one_small_level_point_is_a_forecast():
    class U:
        target_type = "classification"
        labels = ["up", "down"]
        prompt = "predict the EPS"
    fbs = _level_fbs({"AMD": 0.27, "AAPL": 1.20, "MSFT": 2.69})
    replies = {"AMD": [{"label": "down", "point": 0.01, "lo": -0.1, "hi": 0.2}],
               "AAPL": [{"label": "up", "point": 1.25, "lo": 1.1, "hi": 1.4}],
               "MSFT": [{"label": "up", "point": 2.8, "lo": 2.5, "hi": 3.0}]}
    small_ok = model.small_points_ok(replies, fbs)
    assert small_ok is True
    assert model.aggregate(replies["AMD"], fbs["AMD"], U, small_ok).point == 0.01


def test_level_scale_follows_the_units_typical_band():
    class U:
        prompt = "predict the revised value"
    fbs = _level_fbs({"A": 158637.0, "B": 289587.0, "C": 102.3})
    # revisions are a few hundredths of a percent; C's band collapsed to its point
    replies = {"A": [{"label": None, "point": 158600.0, "lo": 158550.0, "hi": 158650.0}],
               "B": [{"label": None, "point": 289700.0, "lo": 289500.0, "hi": 289900.0}],
               "C": [{"label": None, "point": 102.2, "lo": 102.2, "hi": 102.2}]}
    scales = model.level_scales(replies, fbs, 2.0, True)
    typical = statistics.median([50 / 158637.0, 200 / 289587.0])
    assert scales["C"] == pytest.approx(2.0 * typical * 102.3)
    out = model.combine(model.aggregate(replies["C"], fbs["C"], U), fbs["C"], U, 0.5, 2.0, scales["C"])
    assert out.hi - out.lo < 0.4  # in proportion to the neighbours, not +-10% of the level
    assert out.lo <= 102.25 - scales["C"] + 1e-9 and out.hi >= 102.3
    tiny = {**replies["A"][0], "lo": 158599.0, "hi": 158601.0}
    out = model.combine(model.aggregate([tiny], fbs["A"], U), fbs["A"], U, 0.5, 2.0, scales["A"])
    assert out.hi - out.lo >= 2 * 0.25 * scales["A"] - 1e-6  # the width floor uses the smaller scale
    big = model.combine(model.aggregate([tiny], fbs["A"], U), fbs["A"], U, 0.5, 2.0, 1e9)
    assert big.hi - big.lo == pytest.approx(2 * 0.25 * 15863.7)  # never above the model-free scale


@needs_kit
def test_change_scale_replies_keep_the_reference_levels(tmp_path):
    unit = UNITS / "t4-macrorev-20240930-us6"
    if not unit.is_dir():
        pytest.skip("macro-revision unit not in the kit")
    with FakeHouse("delta") as fake:
        answer, log, _ = run_unit(unit, fake, tmp_path, PLUTO_REASONS="off")
    u = loaded(unit)
    assert validate.problems(answer, u) == []
    assert "those points are dropped, the labels kept" in log
    refs = {r["entity_id"]: r["latest_precutoff_estimate"] for r in u.entities}
    for row in answer["entity_predictions"]:
        assert row["point_forecast"] == refs[row["entity_id"]]
        assert row["interval"]["lo"] >= 0.85 * refs[row["entity_id"]]


@needs_kit
def test_revision_rows_keep_their_measured_band(tmp_path):
    unit = UNITS / "t4-macrorev-20240930-us6"
    if not unit.is_dir():
        pytest.skip("macro-revision unit not in the kit")
    with FakeHouse("good") as fake:  # the fake's band is +-10% of the level, far wider than a revision
        answer, log, _ = run_unit(unit, fake, tmp_path, PLUTO_REASONS="off")
    u = loaded(unit)
    assert validate.problems(answer, u) == []
    halves = {p.entity_id: p.measured_half for p in fallback.predict(u)}
    rows = {r["entity_id"]: r for r in u.entities}
    for row in answer["entity_predictions"]:
        eid, ref = row["entity_id"], rows[row["entity_id"]]["latest_precutoff_estimate"]
        lo, hi, p = row["interval"]["lo"], row["interval"]["hi"], row["point_forecast"]
        assert halves[eid] and lo <= ref <= hi and lo <= p <= hi
        assert hi - lo <= 2 * halves[eid] + abs(p - ref) + 1e-6 * abs(ref)


def test_parse_reply_reads_reasoning_with_unescaped_quotes():
    class U:
        target_type = "classification"
        labels = ["up", "down"]
    reply = ('{"predictions": [{"entity_id": "AMD", "reasoning": "Q1 EPS was $(0.09); the "Client" segment '
             'is weak", "point": 0.05, "lo": -0.2, "hi": 0.3, "label": "down"}, {"entity_id": "HON", '
             '"reasoning": "growth "broad"", "point": 2.1, "lo": 1.8, "hi": 2.4, "label": "up"}]}')
    out = model.parse_reply(reply, U, ["AMD", "HON"])
    assert out["AMD"]["point"] == 0.05 and out["AMD"]["label"] == "down" and (out["AMD"]["lo"], out["AMD"]["hi"]) == (-0.2, 0.3)
    assert out["HON"]["point"] == 2.1 and out["HON"]["label"] == "up"
    good = json.dumps({"predictions": [{"entity_id": "AMD", "reasoning": "base 0.27, Q1 loss", "point": 0.1,
                                        "lo": 0.0, "hi": 0.2, "label": "down"}]})
    assert model.parse_reply(good, U, ["AMD"])["AMD"]["why"] == "base 0.27, Q1 loss"


@needs_kit
def test_thinking_flag_uses_small_batches_and_keeps_reasons_without_thinking(tmp_path):
    unit = UNITS / "t4-macrorev-20240930-us6"
    if not unit.is_dir():
        pytest.skip("macro-revision unit not in the kit")
    with FakeHouse("good") as fake:
        answer, log, _ = run_unit(unit, fake, tmp_path, PLUTO_THINKING="on", PLUTO_SAMPLES="5")
        bodies = list(fake.requests)
    assert validate.problems(answer, loaded(unit)) == []
    preds = [b for b in bodies if "SUBMITTED ANSWERS:" not in b["messages"][-1]["content"]]
    reasons_calls = [b for b in bodies if "SUBMITTED ANSWERS:" in b["messages"][-1]["content"]]
    assert preds and all(b["chat_template_kwargs"] == {"enable_thinking": True} for b in preds)
    assert reasons_calls and all(b["chat_template_kwargs"] == {"enable_thinking": False} for b in reasons_calls)
    assert "model stage: 3 batch(es) x 3 sample(s)" in log  # 12 entities in batches of <= 5, 3 samples


def test_baserate_line_only_with_its_flag(monkeypatch):
    class U:
        target_type = "classification"
        labels = ["positive_reaction", "negative_reaction", "flat"]
        level = 0.9
    monkeypatch.delenv("PLUTO_BASERATE", raising=False)
    assert "base rate" not in model._answer_block(U, ["AAPL"])
    monkeypatch.setenv("PLUTO_BASERATE", "on")
    assert "base rate" in model._answer_block(U, ["AAPL"])
