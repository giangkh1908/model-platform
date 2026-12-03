"""Chỉ số phân loại thuần Python (không cần torch)."""

from __future__ import annotations

import math

import pytest
from finetune_runtime import classify_metrics as cm


def test_summarize_perfect_confident():
    probs = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    out = cm.summarize([0, 1, 0], probs, [1.0, 1.0, 1.0])
    assert out["n"] == 3
    assert out["acc"] == 1
    assert out["macro_f1"] == 1
    assert out["loss"] < 1e-9
    assert out["mean_confidence"] == 1


def test_per_label_and_confusions():
    gold = [0, 0, 1, 1, 2]
    pred = [0, 1, 1, 1, 0]
    rows = cm.per_label(gold, pred, ["a", "b", "c"])
    a, b, c = rows
    assert (a["n"], a["predicted"], a["precision"], a["recall"]) == (2, 2, 0.5, 0.5)
    assert (b["n"], b["predicted"]) == (2, 3)
    assert b["precision"] == pytest.approx(2 / 3)
    assert b["recall"] == 1
    assert c["f1"] == 0
    conf = cm.confusions(gold, pred, ["a", "b", "c"])
    assert {(x["gold"], x["pred"], x["count"]) for x in conf} == {("a", "b", 1), ("c", "a", 1)}


def test_ece():
    assert cm.ece([1.0, 1.0], [True, True]) == 0
    assert cm.ece([1.0, 1.0], [False, False]) == pytest.approx(1.0)


def test_threshold_curve_increasing_and_full_coverage_first():
    conf = [0.9, 0.8, 0.7, 0.6, 0.6]
    correct = [True, True, False, True, False]
    curve = cm.threshold_curve(conf, correct)
    thresholds = [c["threshold"] for c in curve]
    assert thresholds == sorted(thresholds)
    assert len(set(thresholds)) == len(thresholds)
    assert curve[0]["coverage"] == 1


def test_choose_threshold_separable_meets_target():
    conf = [0.95, 0.9, 0.85, 0.4, 0.3]
    correct = [True, True, True, False, False]
    best = cm.choose_threshold(cm.threshold_curve(conf, correct), 1.0)
    assert best["meets_target"] is True
    assert best["precision"] == 1.0
    assert best["threshold"] == 0.85  # tự động được cả 3 câu đúng


def test_choose_threshold_impossible_falls_back_to_best_f1():
    conf = [0.9, 0.8, 0.7]
    correct = [False, False, False]
    curve = cm.threshold_curve(conf, correct)
    best = cm.choose_threshold(curve, 0.99)
    assert best["meets_target"] is False
    assert best["f1"] == max(c["f1"] for c in curve)


def test_thin_limits_length_and_keeps_last():
    curve = [{"threshold": i / 1000} for i in range(1000)]
    out = cm.thin(curve)
    assert len(out) <= cm.CURVE_POINTS + 1
    assert out[-1] == curve[-1]
    short = curve[:10]
    assert cm.thin(short) is short


def test_fit_temperature_has_floor():
    log_probs = [[0.0, -50.0], [-50.0, 0.0]]
    assert cm.fit_temperature(log_probs, [0, 1]) >= cm.MIN_TEMPERATURE


def test_softmax_sums_to_one():
    probs = cm.softmax([-0.5, -1.2, -3.0], 1.7)
    assert math.isclose(sum(probs), 1.0)
    assert probs[0] > probs[1] > probs[2]
