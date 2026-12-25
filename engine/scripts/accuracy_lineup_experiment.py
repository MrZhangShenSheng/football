#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""首发/伤停是否提高胜平负概率准确性（时间前推对照实验）。

两个层次严格分开：
A. 市场吸收：首发观测时 HAD vs 开赛前最后 HAD。判断收盘市场是否包含额外信息，
   沿用 lineup_watch 文件头的 n>=150 描述门槛，不等于我们的模型有增量。
B. 残差模型：开赛前最后市场概率 + 三类低维伤停特征。按开赛时间做两折扩张式
   前推，训练集只能包含测试窗之前的比赛。只有两个测试窗改善同向、合并配对
   log-loss 改善 95% CI 下限>0，才判 PASS；否则绝不进入正式预测。

预测时点：每场开赛前最后一个赔率快照；开赛后快照与伤停一律排除。
特征（主−客，均在对应预测时点已观测）：
  missingStartsDiff：缺阵球员赛季首发数之和/10 的差；
  goalkeeperDiff：缺阵门将人数差；
  lateMissingDiff：首发观测至收盘之间，缺阵首发权重变化的差。
模型：以 log(market probability) 为 offset 的多项逻辑残差，H/D 相对 A，
L2=20，冻结后不调参。命中率只展示，主判据只有样本外 log loss。

用法：python engine/scripts/accuracy_lineup_experiment.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from accuracy_market_baseline import paired_improvement, summarize
from common import ROOT, log

TRENDS_DIR = ROOT / "data" / "05-trends"
OUT_DIR = ROOT / "data" / "04-summaries" / "accuracy"
BEIJING = timezone(timedelta(hours=8))
FEATURES = ("missingStartsDiff", "goalkeeperDiff", "lateMissingDiff")
ABSORPTION_MIN_N = 150
MIN_TRAIN = 120
MIN_TEST_TOTAL = 80
N_WINDOWS = 2
L2 = 20.0
CLIP = 1e-12
SEED = 20261225
SCORE_RE = re.compile(r"^(\d+)[:-](\d+)$")


def parse_local(value) -> datetime | None:
    if not value:
        return None
    text = str(value)
    try:
        if "T" in text:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.astimezone(BEIJING).replace(tzinfo=None)
            return dt.replace(microsecond=0)
        return datetime.strptime(text[:16], "%Y-%m-%d %H:%M")
    except ValueError:
        return None


def outcome_of(rec: dict) -> int | None:
    score = (rec.get("result") or {}).get("score")
    match = SCORE_RE.fullmatch(str(score or "").strip())
    if not match:
        return None
    hg, ag = int(match.group(1)), int(match.group(2))
    return 0 if hg > ag else (1 if hg == ag else 2)


def had_probs(pool: dict | None) -> list[float] | None:
    try:
        odds = [float((pool or {})[k]) for k in "hda"]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) and v > 1.0 for v in odds):
        return None
    inv = [1.0 / v for v in odds]
    z = sum(inv)
    return [v / z for v in inv]


def replay_until(snapshots: list, cutoff: datetime):
    """回放 cutoff 前（含）diff 帧；返回完整池状态和最后观测时刻。"""
    state, last_at = {}, None
    ordered = sorted((s for s in snapshots if parse_local(s.get("at")) and parse_local(s.get("at")) <= cutoff),
                     key=lambda s: s["at"])
    for snap in ordered:
        last_at = parse_local(snap["at"])
        for pool, changes in (snap.get("odds") or {}).items():
            if changes is None:
                state.pop(pool, None)
                continue
            cur = state.setdefault(pool, {})
            for key, value in changes.items():
                if value is None:
                    cur.pop(key, None)
                else:
                    cur[key] = value
    return state, last_at


def latest_injury_before(rec: dict, cutoff: datetime):
    candidates = [s for s in (rec.get("injSnapshots") or [])
                  if parse_local(s.get("at")) and parse_local(s.get("at")) <= cutoff]
    if not candidates:
        return None
    return sorted(candidates, key=lambda s: s["at"])[-1].get("inj")


def injury_state(inj: dict | None) -> dict:
    out = {}
    for side in ("h", "a"):
        players = (inj or {}).get(side) or []
        starts, goalkeepers = 0.0, 0
        for player in players:
            try:
                starts += max(0.0, float(player.get("starts") or 0.0)) / 10.0
            except (TypeError, ValueError):
                pass
            pos = str(player.get("pos") or "").upper()
            if "门" in pos or pos in {"G", "GK", "GOALKEEPER"}:
                goalkeepers += 1
        out[side] = {"startsWeight": starts, "goalkeepers": goalkeepers}
    return out


def feature_vector(early_inj: dict, close_inj: dict) -> list[float]:
    early, close = injury_state(early_inj), injury_state(close_inj)
    missing = close["h"]["startsWeight"] - close["a"]["startsWeight"]
    goalkeeper = close["h"]["goalkeepers"] - close["a"]["goalkeepers"]
    late = ((close["h"]["startsWeight"] - early["h"]["startsWeight"])
            - (close["a"]["startsWeight"] - early["a"]["startsWeight"]))
    return [float(missing), float(goalkeeper), float(late)]


def build_experiment_rows(records: list[dict]):
    absorption, residual = [], []
    exclusions = {k: 0 for k in ("noLineup", "noResult", "noEarlyOdds", "noPreKickoffClose",
                                 "noEarlyInjury", "noCloseInjury")}
    for rec in records:
        kickoff = parse_local(rec.get("kickoff"))
        lineup_at = parse_local(rec.get("lineupSeenAt"))
        outcome = outcome_of(rec)
        if not kickoff or not lineup_at or not rec.get("lineup"):
            exclusions["noLineup"] += 1
            continue
        if outcome is None:
            exclusions["noResult"] += 1
            continue
        early_p = had_probs((rec.get("lineupSeenOdds") or {}).get("had"))
        if early_p is None:
            exclusions["noEarlyOdds"] += 1
            continue
        close_state, close_at = replay_until(rec.get("snapshots") or [], kickoff)
        close_p = had_probs(close_state.get("had"))
        if close_at is None or close_p is None:
            exclusions["noPreKickoffClose"] += 1
            continue
        row = {"id": str(rec.get("matchId") or rec.get("code")), "matchId": rec.get("matchId"),
               "code": rec.get("code"), "league": rec.get("league"), "kickoff": rec["kickoff"],
               "date": kickoff.date().isoformat(), "lineupSeenAt": rec["lineupSeenAt"],
               "closeAt": close_at.isoformat(), "outcome": outcome,
               "earlyProp": early_p, "closeProp": close_p}
        absorption.append(row)
        early_inj = latest_injury_before(rec, lineup_at)
        close_inj = latest_injury_before(rec, close_at)
        if early_inj is None:
            exclusions["noEarlyInjury"] += 1
            continue
        if close_inj is None:
            exclusions["noCloseInjury"] += 1
            continue
        values = feature_vector(early_inj, close_inj)
        residual.append({**row, "features": dict(zip(FEATURES, values)), "x": values})
    return absorption, residual, exclusions


def score_probability_rows(rows: list[dict], probs: list[list[float]] | None = None,
                           key: str = "closeProp") -> list[dict]:
    scores = []
    for i, row in enumerate(rows):
        p = list(probs[i]) if probs is not None else list(row[key])
        y = row["outcome"]
        onehot = [float(cls == y) for cls in range(3)]
        cumulative = 0.5 * sum((sum(p[:k + 1]) - sum(onehot[:k + 1])) ** 2 for k in range(2))
        scores.append({"id": row["id"], "date": row["date"], "league": row["league"],
                       "outcome": y, "probs": p, "logloss": -math.log(max(p[y], CLIP)),
                       "rps": cumulative, "brier": sum((p[cls] - onehot[cls]) ** 2 for cls in range(3)),
                       "correct": int(max(range(3), key=lambda cls: p[cls]) == y)})
    return scores


def forward_folds(rows: list[dict], min_train: int = MIN_TRAIN, n_windows: int = N_WINDOWS):
    """按开赛时间排序；切点移到该日末，避免同比赛日同时出现在训练与测试。"""
    ordered = sorted(rows, key=lambda r: (r["kickoff"], r["id"]))
    if len(ordered) < min_train + 1:
        return [], ordered
    cuts = [min_train]
    for cut in cuts:
        if cut >= len(ordered):
            break
        day = ordered[cut]["date"]
        while cut < len(ordered) and ordered[cut]["date"] == day:
            cut += 1
        cuts[0] = cut
    remaining = len(ordered) - cuts[0]
    if remaining < n_windows:
        return [], ordered
    for window in range(1, n_windows):
        target = cuts[-1] + (len(ordered) - cuts[-1]) // (n_windows - window + 1)
        if target >= len(ordered):
            break
        day = ordered[target]["date"]
        while target < len(ordered) and ordered[target]["date"] == day:
            target += 1
        cuts.append(target)
    cuts.append(len(ordered))
    folds = []
    for i in range(n_windows):
        start, end = cuts[i], cuts[i + 1]
        if end > start:
            folds.append((ordered[:start], ordered[start:end]))
    return folds, ordered


def residual_probs(base: np.ndarray, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    base = np.clip(np.asarray(base, dtype=float), CLIP, 1.0)
    scores = np.log(base)
    for cls in range(2):
        scores[:, cls] += theta[cls, 0] + x @ theta[cls, 1:]
    scores -= np.max(scores, axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.sum(exp, axis=1, keepdims=True)


def fit_residual(rows: list[dict], l2: float = L2):
    base = np.array([r["closeProp"] for r in rows], dtype=float)
    x = np.array([r["x"] for r in rows], dtype=float)
    y = np.array([r["outcome"] for r in rows], dtype=int)
    n = len(rows)
    theta0 = np.zeros((2, 1 + x.shape[1]), dtype=float)

    def objective(flat):
        theta = flat.reshape(theta0.shape)
        p = residual_probs(base, x, theta)
        loss = -float(np.mean(np.log(np.clip(p[np.arange(n), y], CLIP, 1.0))))
        loss += 0.5 * l2 * float(np.sum(theta[:, 1:] ** 2)) / n
        probs = p.copy()
        probs[np.arange(n), y] -= 1.0
        grad = np.zeros_like(theta)
        for cls in range(2):
            grad[cls, 0] = float(np.mean(probs[:, cls]))
            grad[cls, 1:] = x.T @ probs[:, cls] / n + l2 * theta[cls, 1:] / n
        return loss, grad.ravel()

    fit = minimize(objective, theta0.ravel(), method="L-BFGS-B", jac=True,
                   options={"maxiter": 500, "ftol": 1e-12})
    if not fit.success:
        raise RuntimeError(f"残差模型优化失败: {fit.message}")
    return fit.x.reshape(theta0.shape), {"iterations": int(fit.nit), "objective": float(fit.fun)}


def absorption_report(rows: list[dict]) -> dict:
    early = score_probability_rows(rows, key="earlyProp")
    close = score_probability_rows(rows, key="closeProp")
    comparison = paired_improvement(early, close)
    n = comparison.get("n", 0)
    if n < ABSORPTION_MIN_N:
        verdict = "INSUFFICIENT"
    elif comparison["ci95"][0] > 0:
        verdict = "CLOSE_BETTER"
    elif comparison["ci95"][1] < 0:
        verdict = "EARLY_BETTER"
    else:
        verdict = "UNDETECTED"
    return {"earlyMarket": summarize(early), "closeMarket": summarize(close),
            "paired": comparison, "gate": {"minN": ABSORPTION_MIN_N}, "verdict": verdict}


def residual_report(rows: list[dict]) -> dict:
    folds, ordered = forward_folds(rows)
    n_test = sum(len(test) for _, test in folds)
    protocol = {"features": list(FEATURES), "l2": L2, "minTrain": MIN_TRAIN,
                "minTestTotal": MIN_TEST_TOTAL, "nWindows": N_WINDOWS,
                "passRule": "两个测试窗 gain 均>0，且合并配对 logloss 改善 CI95 下限>0"}
    if len(folds) != N_WINDOWS or not ordered or n_test < MIN_TEST_TOTAL or len(ordered) - n_test < MIN_TRAIN:
        return {"protocol": protocol, "verdict": "INSUFFICIENT", "n": len(rows),
                "nTest": n_test, "folds": []}
    fold_reports, all_market, all_residual = [], [], []
    for idx, (train, test) in enumerate(folds, start=1):
        theta, optimization = fit_residual(train)
        base = np.array([r["closeProp"] for r in test], dtype=float)
        x = np.array([r["x"] for r in test], dtype=float)
        predicted = residual_probs(base, x, theta)
        market_scores = score_probability_rows(test)
        residual_scores = score_probability_rows(test, predicted.tolist())
        comparison = paired_improvement(market_scores, residual_scores)
        fold_reports.append({
            "fold": idx, "nTrain": len(train), "nTest": len(test),
            "trainThrough": train[-1]["kickoff"], "testFrom": test[0]["kickoff"], "testThrough": test[-1]["kickoff"],
            "market": summarize(market_scores), "residual": summarize(residual_scores),
            "paired": comparison, "optimization": optimization,
            "thetaHomeDrawVsAway": theta.tolist(),
            "maxProbabilityShift": float(np.max(np.abs(predicted - base))),
        })
        all_market.extend(market_scores)
        all_residual.extend(residual_scores)
    combined = paired_improvement(all_market, all_residual)
    gains = [f["paired"]["meanLoglossGain"] for f in fold_reports]
    if combined["ci95"][0] > 0 and all(g > 0 for g in gains):
        verdict = "PASS"
    elif combined["meanLoglossGain"] <= 0 or any(g <= 0 for g in gains):
        verdict = "NO_INCREMENT"
    else:
        verdict = "UNDETECTED"
    return {"protocol": protocol, "verdict": verdict, "n": len(rows), "nTest": n_test,
            "folds": fold_reports, "market": summarize(all_market),
            "residual": summarize(all_residual), "paired": combined}


def main() -> int:
    records = {}
    for path in sorted(TRENDS_DIR.glob("*-lineups.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for key, rec in (doc.get("matches") or {}).items():
            if isinstance(rec, dict):
                records[str(rec.get("matchId") or key)] = rec
    absorption, residual, exclusions = build_experiment_rows(list(records.values()))
    result = {
        "schemaVersion": 1,
        "ranAt": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "predictionTime": "每场开赛前最后一个 HAD 快照；开赛后信息排除",
            "primaryMetric": "样本外逐场配对 logloss 改善",
            "secondaryMetrics": ["rps", "brier", "accuracy"],
            "bootstrap": {"B": 2000, "seed": SEED},
            "decisionBoundary": "PASS 才可考虑进入影子预测；本报告不直接改生产概率",
        },
        "data": {"files": len(list(TRENDS_DIR.glob('*-lineups.json'))), "records": len(records),
                 "absorptionEligible": len(absorption), "residualEligible": len(residual),
                 "sequentialExclusions": exclusions},
        "absorption": absorption_report(absorption),
        "residual": residual_report(residual),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "lineup-residual.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("accuracy", f"records={len(records)} absorption={len(absorption)} residual={len(residual)}")
    log("accuracy", f"市场吸收: {result['absorption']['verdict']} paired={result['absorption']['paired']}")
    log("accuracy", f"伤停残差: {result['residual']['verdict']} paired={result['residual'].get('paired')}")
    log("accuracy", f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
