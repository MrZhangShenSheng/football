# -*- coding: utf-8 -*-
import json

import pytest

from accuracy_market_baseline import (devig, load_market_rows, paired_improvement,
                                      score_rows, summarize)


def _match(day="01/08/2025", hg=2, ag=1, early=True):
    return {"date": day, "home": "Home", "away": "Away", "fthg": hg, "ftag": ag,
            "pin_h": 2.0, "pin_d": 3.4, "pin_a": 4.0,
            "pin_open_h": 2.2 if early else None,
            "pin_open_d": 3.3 if early else None,
            "pin_open_a": 3.7 if early else None}


def test_load_market_rows_and_coverage(tmp_path):
    doc = {"matches": [_match(), _match(day="02/08/2025", hg=0, ag=0, early=False),
                       _match(day="bad", hg=1, ag=0)]}
    (tmp_path / "odds_spain-laliga_2526.json").write_text(json.dumps(doc), encoding="utf-8")
    rows, coverage = load_market_rows(tmp_path, leagues=["spain-laliga"], seasons=("2526",))
    assert len(rows) == 2
    assert coverage[0]["raw"] == 3
    assert coverage[0]["close"] == 2
    assert coverage[0]["earlyAndClose"] == 1
    assert rows[0]["outcome"] == 0 and rows[1]["outcome"] == 1


def test_devig_and_metrics_are_valid():
    for method in ("prop", "shin"):
        p = devig([2.0, 3.4, 4.0], method)
        assert sum(p) == pytest.approx(1.0)
        assert all(0 < v < 1 for v in p)
    rows = [{"id": "a", "date": "2025-08-01", "league": "x", "season": "s",
             "outcome": 0, "close": [2.0, 3.4, 4.0], "early": [2.2, 3.3, 3.7]}]
    scores = score_rows(rows, "close", "prop")
    summary = summarize(scores)
    assert summary["n"] == summary["accuracy"] == 1
    assert summary["logloss"] > 0 and summary["rps"] >= 0


def test_paired_improvement_positive_means_new_better():
    old = [{"id": "a", "logloss": 1.0}, {"id": "b", "logloss": 0.8}]
    new = [{"id": "a", "logloss": 0.6}, {"id": "b", "logloss": 0.6}]
    result = paired_improvement(old, new, boot_b=100)
    assert result["n"] == 2
    assert result["meanLoglossGain"] == pytest.approx(0.3)
    assert result["ci95"][0] > 0
