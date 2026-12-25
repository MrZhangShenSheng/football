#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""低维市场概率校准：按赛季扩张式前推，检验样本外准确性增量。

协议在 docs/2026-12-25-accuracy-calibration-prereg.md 运行前冻结。
仅拟合 beta、H 截距、D 截距三项参数；不搜索模型、正则或折点。
两个候选臂分别要求两个测试窗改善均为正，且合并配对 log-loss
改善 95% CI 下限>0，才允许 PASS_SHADOW；本脚本不改生产预测。

用法：python engine/scripts/accuracy_calibration_experiment.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from accuracy_market_baseline import (BOOT_B, CLIP, DEFAULT_SEASONS, SEED,
                                      devig, load_market_rows, paired_improvement,
                                      rps, score_rows, summarize)
from common import ROOT, log

OUT_DIR = ROOT / "data" / "04-summaries" / "accuracy"
PREREG = "docs/2026-12-25-accuracy-calibration-prereg.md"
ARMS = {"early_shin": "early", "close_shin": "close"}
FOLD_SPECS = (
    ("2425_to_2526", ("2425",), "2526"),
    ("2425_2526_to_2627", ("2425", "2526"), "2627"),
)
L2 = 10.0
MIN_TEST_TOTAL = 1000
BETA_BOUNDS = (0.25, 4.0)
BIAS_BOUNDS = (-2.0, 2.0)


def calibrated_probs(base: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """beta*log(p) + H/D 截距；theta=[1,0,0] 时严格返回原概率。"""
    base = np.asarray(base, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if base.ndim != 2 or base.shape[1] != 3 or theta.shape != (3,):
        raise ValueError("base 必须为 n×3，theta 必须为 [beta, biasH, biasD]")
    scores = theta[0] * np.log(np.clip(base, CLIP, 1.0))
    scores[:, 0] += theta[1]
    scores[:, 1] += theta[2]
    scores -= np.max(scores, axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.sum(exp, axis=1, keepdims=True)


def fit_calibrator(scores: list[dict], l2: float = L2):
    """只用传入训练 scores 拟合；返回 theta 与优化元数据。"""
    if not scores:
        raise ValueError("空训练集")
    base = np.asarray([s["probs"] for s in scores], dtype=float)
    y = np.asarray([s["outcome"] for s in scores], dtype=int)
    n = len(scores)
    idx = np.arange(n)

    log_base = np.log(np.clip(base, CLIP, 1.0))
    onehot = np.eye(3)[y]

    def objective(theta):
        probs = calibrated_probs(base, theta)
        nll = -float(np.mean(np.log(np.clip(probs[idx, y], CLIP, 1.0))))
        penalty = 0.5 * l2 * ((theta[0] - 1.0) ** 2 + np.sum(theta[1:] ** 2)) / n
        # 解析梯度避免有限差分在对称小样本上过早停止，也降低大样本拟合耗时。
        grad_scores = (probs - onehot) / n
        grad = np.array([np.sum(grad_scores * log_base),
                         np.sum(grad_scores[:, 0]), np.sum(grad_scores[:, 1])])
        grad += l2 / n * (theta - np.array([1.0, 0.0, 0.0]))
        return float(nll + penalty), grad

    opt = minimize(objective, np.array([1.0, 0.0, 0.0]), method="L-BFGS-B", jac=True,
                   bounds=[BETA_BOUNDS, BIAS_BOUNDS, BIAS_BOUNDS],
                   options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
    if not opt.success:
        raise RuntimeError(f"校准器优化失败: {opt.message}")
    return np.asarray(opt.x, dtype=float), {
        "iterations": int(opt.nit), "objective": float(opt.fun),
        "trainNLLBefore": float(objective(np.array([1.0, 0.0, 0.0]))[0]),
    }


def score_probability_rows(scores: list[dict], probs: np.ndarray) -> list[dict]:
    """保留原 id，以新概率计算同一套指标，确保逐场配对可审计。"""
    probs = np.asarray(probs, dtype=float)
    if len(scores) != len(probs):
        raise ValueError("概率行数与比赛行数不一致")
    out = []
    for s, p in zip(scores, probs):
        p = np.asarray(p, dtype=float)
        p = p / p.sum()
        y = s["outcome"]
        onehot = [float(i == y) for i in range(3)]
        out.append({"id": s["id"], "date": s["date"], "league": s["league"],
                    "season": s["season"], "outcome": y, "probs": p.tolist(),
                    "logloss": -math.log(max(float(p[y]), CLIP)), "rps": rps(p.tolist(), y),
                    "brier": sum((float(p[i]) - onehot[i]) ** 2 for i in range(3)),
                    "correct": int(max(range(3), key=lambda i: p[i]) == y)})
    return out


def forward_folds(rows: list[dict]) -> list[dict]:
    """冻结的赛季前推；测试赛季绝不出现在对应训练集。"""
    paired = [r for r in rows if r.get("early") is not None]
    folds = []
    for name, train_seasons, test_season in FOLD_SPECS:
        train = [r for r in paired if r["season"] in train_seasons]
        test = [r for r in paired if r["season"] == test_season]
        train_ids = {r["id"] for r in train}
        test_ids = {r["id"] for r in test}
        if train_ids & test_ids:
            raise AssertionError("训练与测试比赛 ID 重叠")
        if any(s >= test_season for s in train_seasons):
            raise AssertionError("训练赛季不早于测试赛季")
        if not train or not test:
            raise ValueError(f"{name} 训练或测试为空")
        folds.append({"fold": name, "trainSeasons": list(train_seasons),
                      "testSeason": test_season, "trainRows": train, "testRows": test})
    return folds


def arm_verdict(folds: list[dict], pooled: dict) -> str:
    enough = pooled.get("n", 0) >= MIN_TEST_TOTAL
    both_positive = len(folds) == 2 and all(
        f["paired"].get("meanLoglossGain", float("nan")) > 0 for f in folds)
    ci = pooled.get("ci95") or [float("nan"), float("nan")]
    return "PASS_SHADOW" if enough and both_positive and ci[0] > 0 else "NO_INCREMENT"


def evaluate_arm(rows: list[dict], odds_key: str) -> dict:
    fold_reports, raw_oos, cal_oos = [], [], []
    for fold in forward_folds(rows):
        train = score_rows(fold["trainRows"], odds_key, "shin")
        raw_test = score_rows(fold["testRows"], odds_key, "shin")
        theta, optimization = fit_calibrator(train)
        cal_test = score_probability_rows(raw_test, calibrated_probs(
            np.asarray([s["probs"] for s in raw_test]), theta))
        paired = paired_improvement(raw_test, cal_test, boot_b=BOOT_B)
        shift = np.max(np.abs(np.asarray([s["probs"] for s in raw_test])
                              - np.asarray([s["probs"] for s in cal_test])))
        fold_reports.append({
            "fold": fold["fold"], "trainSeasons": fold["trainSeasons"],
            "testSeason": fold["testSeason"], "nTrain": len(train), "nTest": len(raw_test),
            "thetaBetaBiasHBiasD": theta.tolist(), "optimization": optimization,
            "market": summarize(raw_test), "calibrated": summarize(cal_test),
            "paired": paired, "maxProbabilityShift": float(shift),
        })
        raw_oos.extend(raw_test)
        cal_oos.extend(cal_test)
    pooled = paired_improvement(raw_oos, cal_oos, boot_b=BOOT_B)
    return {
        "verdict": arm_verdict(fold_reports, pooled),
        "folds": fold_reports,
        "outOfSample": {
            "market": summarize(raw_oos), "calibrated": summarize(cal_oos),
            "paired": pooled,
        },
    }


def evaluate(rows: list[dict]) -> dict:
    arms = {name: evaluate_arm(rows, odds_key) for name, odds_key in ARMS.items()}
    overall = "PASS_SHADOW" if all(a["verdict"] == "PASS_SHADOW" for a in arms.values()) else "NO_INCREMENT"
    return {"arms": arms, "overallVerdict": overall}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", help="输出 JSON 路径")
    args = ap.parse_args()
    rows, coverage = load_market_rows(seasons=DEFAULT_SEASONS)
    paired_n = sum(r.get("early") is not None for r in rows)
    result = {
        "schemaVersion": 1,
        "ranAt": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "preregistration": PREREG,
            "primaryMetric": "样本外逐场配对 logloss 改善",
            "secondaryMetrics": ["rps", "brier", "accuracy"],
            "bootstrap": {"B": BOOT_B, "seed": SEED},
            "model": "beta*log(market p) + H/D intercept vs A",
            "l2": L2, "betaBounds": list(BETA_BOUNDS), "biasBounds": list(BIAS_BOUNDS),
            "minTestTotal": MIN_TEST_TOTAL,
            "decisionBoundary": "PASS_SHADOW 仅允许影子预测与人工审阅，不直接改生产",
        },
        "data": {"coverage": coverage, "nCloseRows": len(rows), "nPairedRows": paired_n},
        "result": evaluate(rows),
    }
    out = Path(args.output) if args.output else OUT_DIR / "market-calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, arm in result["result"]["arms"].items():
        oos = arm["outOfSample"]
        log("calibration", f"{name}: {arm['verdict']} n={oos['paired']['n']} "
                           f"gain={oos['paired']['meanLoglossGain']:+.6f} CI={oos['paired']['ci95']}")
        for fold in arm["folds"]:
            log("calibration", f"  {fold['fold']}: gain={fold['paired']['meanLoglossGain']:+.6f} "
                               f"theta={np.round(fold['thetaBetaBiasHBiasD'], 6).tolist()}")
    log("calibration", f"overall={result['result']['overallVerdict']} → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
