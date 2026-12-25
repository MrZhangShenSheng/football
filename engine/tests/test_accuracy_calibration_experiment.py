# -*- coding: utf-8 -*-
import numpy as np
import pytest

from accuracy_calibration_experiment import (arm_verdict, calibrated_probs,
                                             fit_calibrator, forward_folds,
                                             score_probability_rows)


def _score(idx, outcome, probs=(0.4, 0.3, 0.3), season="2425"):
    return {"id": str(idx), "date": "2025-01-01", "league": "x", "season": season,
            "outcome": outcome, "probs": list(probs)}


def test_neutral_calibration_is_exact_market_identity():
    base = np.array([[0.5, 0.25, 0.25], [0.2, 0.3, 0.5]])
    calibrated = calibrated_probs(base, np.array([1.0, 0.0, 0.0]))
    assert calibrated == pytest.approx(base)


def test_calibrator_learns_predeclared_class_bias():
    # 市场等概率、主队赛果占 60%，H 截距应显著为正。
    # 参考类 L2 允许 H/D 截距共同收缩，不能错误地强制 D 截距为 0。
    scores = [_score(i, 0 if i < 60 else (1 if i < 80 else 2), (1/3, 1/3, 1/3))
              for i in range(100)]
    theta, meta = fit_calibrator(scores)
    assert theta[1] > 0.5
    assert abs(theta[0] - 1.0) < 0.1
    assert theta[1] > abs(theta[2])
    assert meta["objective"] < meta["trainNLLBefore"]
    p = calibrated_probs(np.array([[1/3, 1/3, 1/3]]), theta)[0]
    assert p[0] > p[1] and p[0] > p[2]
    assert sum(p) == pytest.approx(1.0)


def test_forward_folds_use_only_earlier_seasons_and_no_duplicate_ids():
    rows = []
    for season in ("2425", "2526", "2627"):
        for i in range(3):
            rows.append({"id": f"{season}-{i}", "season": season, "early": [2, 3, 4]})
    folds = forward_folds(rows)
    assert len(folds) == 2
    assert folds[0]["trainSeasons"] == ["2425"] and folds[0]["testSeason"] == "2526"
    assert folds[1]["trainSeasons"] == ["2425", "2526"] and folds[1]["testSeason"] == "2627"
    for fold in folds:
        train_ids = {r["id"] for r in fold["trainRows"]}
        test_ids = {r["id"] for r in fold["testRows"]}
        assert not train_ids & test_ids
        assert all(r["season"] < fold["testSeason"] for r in fold["trainRows"])
        assert all(r["season"] == fold["testSeason"] for r in fold["testRows"])


def test_verdict_requires_two_positive_folds_and_positive_ci():
    def fold(gain):
        return {"paired": {"meanLoglossGain": gain}}

    pooled = {"n": 1200, "ci95": [0.001, 0.01]}
    assert arm_verdict([fold(0.1), fold(0.2)], pooled) == "PASS_SHADOW"
    assert arm_verdict([fold(-0.1), fold(0.2)], pooled) == "NO_INCREMENT"
    assert arm_verdict([fold(0.1), fold(0.2)], {"n": 1200, "ci95": [-0.001, 0.01]}) == "NO_INCREMENT"
    assert arm_verdict([fold(0.1), fold(0.2)], {"n": 999, "ci95": [0.001, 0.01]}) == "NO_INCREMENT"


def test_probability_scoring_keeps_ids_and_updates_metrics():
    scores = [_score("a", 0, (0.4, 0.3, 0.3)), _score("b", 2, (0.4, 0.3, 0.3))]
    adjusted = score_probability_rows(scores, np.array([[0.6, 0.2, 0.2], [0.2, 0.2, 0.6]]))
    assert [s["id"] for s in adjusted] == ["a", "b"]
    assert adjusted[0]["logloss"] == pytest.approx(-np.log(0.6))
    assert adjusted[1]["logloss"] == pytest.approx(-np.log(0.6))
    assert all(s["correct"] == 1 for s in adjusted)
