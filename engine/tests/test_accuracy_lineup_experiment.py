# -*- coding: utf-8 -*-
import math

import numpy as np
import pytest

from accuracy_lineup_experiment import (MIN_TEST_TOTAL, MIN_TRAIN, build_experiment_rows,
                                        feature_vector, fit_residual, forward_folds,
                                        replay_until, residual_probs)


def _record():
    return {
        "matchId": 1, "code": "周六001", "league": "西甲",
        "kickoff": "2026-10-10 20:00", "lineupSeenAt": "2026-10-10T18:00:00+08:00",
        "lineup": {"home": {"starters": [1] * 11}, "away": {"starters": [2] * 11}},
        "lineupSeenOdds": {"had": {"h": 2.0, "d": 3.4, "a": 4.0}},
        "result": {"score": "2:1"},
        "snapshots": [
            {"at": "2026-10-10T18:30:00+08:00", "odds": {"had": {"h": 2.0, "d": 3.4, "a": 4.0}}},
            {"at": "2026-10-10T19:30:00+08:00", "odds": {"had": {"h": 1.9}}},
            {"at": "2026-10-10T20:01:00+08:00", "odds": {"had": {"h": 1.5}}},
        ],
        "injSnapshots": [
            {"at": "2026-10-10T17:00:00+08:00", "inj": {"h": [], "a": []}},
            {"at": "2026-10-10T19:00:00+08:00",
             "inj": {"h": [{"name": "主力", "pos": "前锋", "starts": 10}], "a": []}},
            {"at": "2026-10-10T20:01:00+08:00",
             "inj": {"h": [], "a": [{"name": "门将", "pos": "门将", "starts": 10}]}},
        ],
    }


def test_replay_and_features_exclude_post_kickoff_information():
    rec = _record()
    close, last_at = replay_until(rec["snapshots"], __import__("datetime").datetime(2026, 10, 10, 20, 0))
    assert close["had"]["h"] == 1.9
    assert last_at.minute == 30
    absorption, residual, exclusions = build_experiment_rows([rec])
    assert len(absorption) == len(residual) == 1
    assert residual[0]["closeProp"][0] > residual[0]["earlyProp"][0]
    assert residual[0]["x"] == [1.0, 0.0, 1.0]
    assert sum(exclusions.values()) == 0


def test_injury_feature_direction():
    early = {"h": [], "a": []}
    close = {"h": [{"pos": "门将", "starts": 20}], "a": [{"pos": "前锋", "starts": 10}]}
    assert feature_vector(early, close) == [1.0, 1.0, 1.0]


def _rows(n=230):
    rows = []
    for i in range(n):
        day = 1 + i // 10
        rows.append({"id": str(i), "date": f"2026-10-{day:02d}", "kickoff": f"2026-10-{day:02d} 20:00",
                     "league": "x", "outcome": i % 3, "closeProp": [0.5, 0.25, 0.25],
                     "earlyProp": [0.5, 0.25, 0.25], "x": [0.0, 0.0, 0.0]})
    return rows


def test_forward_folds_are_chronological_and_day_safe():
    folds, ordered = forward_folds(_rows())
    assert len(folds) == 2
    assert sum(len(test) for _, test in folds) >= MIN_TEST_TOTAL
    assert len(folds[0][0]) >= MIN_TRAIN
    for train, test in folds:
        assert max(r["kickoff"] for r in train) < min(r["kickoff"] for r in test)
        assert {r["date"] for r in train}.isdisjoint({r["date"] for r in test})


def test_zero_residual_is_exact_market():
    base = np.array([[0.5, 0.25, 0.25], [0.2, 0.3, 0.5]])
    x = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    theta = np.zeros((2, 4))
    assert residual_probs(base, x, theta) == pytest.approx(base)


def test_fit_residual_learns_simple_forward_signal():
    rows = []
    for i in range(120):
        home_signal = i % 2 == 0
        rows.append({"outcome": 0 if home_signal else 2,
                     "closeProp": [0.5, 0.25, 0.25],
                     "x": [1.0 if home_signal else -1.0, 0.0, 0.0]})
    theta, _ = fit_residual(rows)
    base = np.array([r["closeProp"] for r in rows])
    x = np.array([r["x"] for r in rows])
    pred = residual_probs(base, x, theta)
    y = np.array([r["outcome"] for r in rows])
    base_loss = -np.mean(np.log(base[np.arange(len(rows)), y]))
    fit_loss = -np.mean(np.log(pred[np.arange(len(rows)), y]))
    assert fit_loss < base_loss
    assert theta[0, 1] > 0
