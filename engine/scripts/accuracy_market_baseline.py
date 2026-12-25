#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""胜平负概率准确性：大样本市场基线（描述性，不冒充可交易前瞻结论）。

评估 football-data.co.uk 缓存中的 Pinnacle 早期价（pin_open_*）与收盘价
（pin_h/pin_d/pin_a），比较比例归一与 Shin 去水。主指标 log loss，辅指标
RPS/Brier/方向准确率；配对差值约定为「旧臂 loss − 新臂 loss」，正值=新臂更好。

重要边界：fd 缓存没有早期赔率的精确观测时间戳，pin_open_* 只是较早市场
代理，不是严格 T-24h/T-60m 快照。本报告可以衡量市场信息增量，不能单独证明
某一实际预测时点可获得相同成绩。

用法：
  python engine/scripts/accuracy_market_baseline.py
  python engine/scripts/accuracy_market_baseline.py --league spain-laliga --season 2526
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from common import ROOT, log
from odds_fetch import LEAGUE_CODES
from shin import shin_devig

CACHE_DIR = ROOT / "engine" / "cache"
OUT_DIR = ROOT / "data" / "04-summaries" / "accuracy"
DEFAULT_SEASONS = ("2425", "2526", "2627")
BOOT_B = 2000
SEED = 20261225
CLIP = 1e-12
ARMS = ("early_prop", "early_shin", "close_prop", "close_shin")


def parse_fd_date(value: str):
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(value, fmt).date()
        except (TypeError, ValueError):
            pass
    return None


def valid_odds(values) -> list[float] | None:
    try:
        odds = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    return odds if all(math.isfinite(v) and v > 1.0 for v in odds) else None


def outcome_of(m: dict) -> int | None:
    try:
        hg, ag = int(m["fthg"]), int(m["ftag"])
    except (KeyError, TypeError, ValueError):
        return None
    return 0 if hg > ag else (1 if hg == ag else 2)


def load_market_rows(cache_dir: Path = CACHE_DIR, leagues=None, seasons=DEFAULT_SEASONS):
    leagues = list(leagues or dict.fromkeys(LEAGUE_CODES.values()))
    rows, coverage = [], []
    for league in leagues:
        for season in seasons:
            path = cache_dir / f"odds_{league}_{season}.json"
            if not path.exists():
                continue
            doc = json.loads(path.read_text(encoding="utf-8"))
            counts = {"league": league, "season": season, "raw": 0, "close": 0,
                      "earlyAndClose": 0, "firstDate": None, "lastDate": None}
            dates = []
            for m in doc.get("matches") or []:
                counts["raw"] += 1
                day, outcome = parse_fd_date(m.get("date")), outcome_of(m)
                close = valid_odds((m.get("pin_h"), m.get("pin_d"), m.get("pin_a")))
                early = valid_odds((m.get("pin_open_h"), m.get("pin_open_d"), m.get("pin_open_a")))
                if day is None or outcome is None or close is None:
                    continue
                counts["close"] += 1
                counts["earlyAndClose"] += int(early is not None)
                dates.append(day.isoformat())
                rows.append({"id": f"{league}:{season}:{day}:{m.get('home')}:{m.get('away')}",
                             "league": league, "season": season, "date": day.isoformat(),
                             "home": m.get("home"), "away": m.get("away"), "outcome": outcome,
                             "close": close, "early": early})
            if dates:
                counts["firstDate"], counts["lastDate"] = min(dates), max(dates)
            coverage.append(counts)
    return rows, coverage


def devig(odds: list[float], method: str) -> list[float]:
    if method == "prop":
        inv = [1.0 / v for v in odds]
        z = sum(inv)
        return [v / z for v in inv]
    if method == "shin":
        return shin_devig(odds)[0]
    raise ValueError(f"未知去水方法: {method}")


def rps(probs: list[float], outcome: int) -> float:
    onehot = [float(i == outcome) for i in range(3)]
    return 0.5 * sum((sum(probs[:k + 1]) - sum(onehot[:k + 1])) ** 2 for k in range(2))


def score_rows(rows: list[dict], odds_key: str, method: str) -> list[dict]:
    scores = []
    for row in rows:
        odds = row.get(odds_key)
        if odds is None:
            continue
        p = devig(odds, method)
        y = row["outcome"]
        onehot = [float(i == y) for i in range(3)]
        scores.append({"id": row["id"], "date": row["date"], "league": row["league"],
                       "season": row["season"], "outcome": y, "probs": p,
                       "logloss": -math.log(max(p[y], CLIP)), "rps": rps(p, y),
                       "brier": sum((p[i] - onehot[i]) ** 2 for i in range(3)),
                       "correct": int(max(range(3), key=lambda i: p[i]) == y)})
    return scores


def summarize(scores: list[dict]) -> dict:
    if not scores:
        return {"n": 0}
    return {"n": len(scores),
            "logloss": float(np.mean([s["logloss"] for s in scores])),
            "rps": float(np.mean([s["rps"] for s in scores])),
            "brier": float(np.mean([s["brier"] for s in scores])),
            "accuracy": float(np.mean([s["correct"] for s in scores]))}


def paired_improvement(old: list[dict], new: list[dict], boot_b: int = BOOT_B) -> dict:
    """同一批 id 上计算 old.logloss − new.logloss；正值表示 new 更好。"""
    old_by_id = {s["id"]: s for s in old}
    pairs = [(old_by_id[s["id"]], s) for s in new if s["id"] in old_by_id]
    diffs = np.array([a["logloss"] - b["logloss"] for a, b in pairs], dtype=float)
    if not len(diffs):
        return {"n": 0}
    rng = np.random.default_rng(SEED)
    means = np.empty(boot_b)
    for i in range(boot_b):
        means[i] = float(np.mean(rng.choice(diffs, size=len(diffs), replace=True)))
    return {"n": len(diffs), "meanLoglossGain": float(np.mean(diffs)),
            "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
            "positiveMeans": "new_better"}


def calibration_bins(scores: list[dict]) -> list[dict]:
    bins = []
    for lo in np.arange(0.0, 1.0, 0.1):
        hi = lo + 0.1
        predicted, hits = [], []
        for s in scores:
            for cls in range(3):
                p = s["probs"][cls]
                if (p >= lo and (p < hi or (hi == 1.0 and p <= 1.0))):
                    predicted.append(p)
                    hits.append(float(s["outcome"] == cls))
        if predicted:
            bins.append({"range": [round(float(lo), 1), round(float(hi), 1)], "n": len(predicted),
                         "predictedMean": float(np.mean(predicted)), "observedRate": float(np.mean(hits))})
    return bins


def evaluate(rows: list[dict]) -> dict:
    paired_rows = [r for r in rows if r.get("early") is not None]
    arms = {
        "early_prop": score_rows(paired_rows, "early", "prop"),
        "early_shin": score_rows(paired_rows, "early", "shin"),
        "close_prop": score_rows(paired_rows, "close", "prop"),
        "close_shin": score_rows(paired_rows, "close", "shin"),
    }
    groups = []
    keys = sorted({(r["league"], r["season"]) for r in paired_rows})
    for league, season in keys:
        subset = [r for r in paired_rows if r["league"] == league and r["season"] == season]
        groups.append({"league": league, "season": season,
                       "earlyProp": summarize(score_rows(subset, "early", "prop")),
                       "closeProp": summarize(score_rows(subset, "close", "prop"))})
    return {
        "arms": {name: summarize(scores) for name, scores in arms.items()},
        "comparisons": {
            "close_prop_vs_early_prop": paired_improvement(arms["early_prop"], arms["close_prop"]),
            "close_shin_vs_early_prop": paired_improvement(arms["early_prop"], arms["close_shin"]),
            "shin_vs_prop_early": paired_improvement(arms["early_prop"], arms["early_shin"]),
            "shin_vs_prop_close": paired_improvement(arms["close_prop"], arms["close_shin"]),
        },
        "byLeagueSeason": groups,
        "calibrationCloseProp": calibration_bins(arms["close_prop"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--league", action="append", help="联赛 ID；可重复，默认全部规范联赛")
    ap.add_argument("--season", action="append", help="赛季；可重复，默认 2425/2526/2627")
    ap.add_argument("--output", help="输出 JSON 路径")
    args = ap.parse_args()
    rows, coverage = load_market_rows(leagues=args.league, seasons=tuple(args.season or DEFAULT_SEASONS))
    result = {
        "schemaVersion": 1,
        "ranAt": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "primaryMetric": "logloss", "secondaryMetrics": ["rps", "brier", "accuracy"],
            "bootstrap": {"B": BOOT_B, "seed": SEED},
            "earlyBasis": "fd pin_open_*（较早市场代理；无精确观测时间戳）",
            "closeBasis": "fd Pinnacle closing",
            "decisionBoundary": "描述性基线；不得把收盘成绩直接当作可交易前瞻成绩",
        },
        "coverage": coverage,
        "nCloseRows": len(rows),
        "result": evaluate(rows),
    }
    out = Path(args.output) if args.output else OUT_DIR / "market-baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    arms = result["result"]["arms"]
    for name in ARMS:
        s = arms[name]
        log("accuracy", f"{name:12s} n={s.get('n', 0)} logloss={s.get('logloss', float('nan')):.6f} "
                        f"RPS={s.get('rps', float('nan')):.6f} acc={s.get('accuracy', float('nan')):.4f}")
    for name, cmp in result["result"]["comparisons"].items():
        log("accuracy", f"{name}: gain={cmp.get('meanLoglossGain'):+.6f} CI={cmp.get('ci95')} n={cmp.get('n')}")
    log("accuracy", f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
