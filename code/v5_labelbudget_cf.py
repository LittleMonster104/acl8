"""Cross-fitted label budget: how much target supervision restores coverage.

Why this file exists
--------------------
Table 25 of the paper (``mechanism_bound.json``) draws ``m`` calibration items
from the target split and then evaluates on the *same* split.  At ``m = n`` the
calibration and evaluation rows coincide, so that row is an in-sample number and
an optimistic bound.  A reviewer is entitled to read the whole curve as
optimistic, not just its last row.

This script recomputes the same curve with K-fold cross-fitting: the target rows
are partitioned into K folds, the calibrator for fold k sees only rows outside
fold k, and coverage is measured on the held-out fold.  At ``m = n`` each fold
calibrates on (K-1)/K of the data, which is the honest analogue of "all target
labels".

Outputs ``reports/labelbudget_cf.{json,md}`` and leaves the existing artifacts
untouched.

Usage
    python3 code/v5_labelbudget_cf.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conformal_baseline as cb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
ALPHA = 0.10
TARGET = 1 - ALPHA
FOLDS = 5
REPS = 200
M_GRID = (50, 100, 200, 300, 400, 600, 819)
SEED = 0

ARMS = {
    "Beetle UQ / RoBERTa-base": ("v4-beetle-uq-base-s[0-4]", "cap-beetle-uq-f065-s[0-4]"),
    "Beetle UQ / RoBERTa-large-MNLI": ("v4-beetle-uq-large-mnli-s[0-4]", None),
}


def expand(pattern: str) -> list[Path]:
    head, rest = pattern.split("[", 1)
    rng, tail = rest.split("]", 1)
    lo, hi = (int(x) for x in rng.split("-"))
    return [EXPS / f"{head}{i}{tail}" for i in range(lo, hi + 1)
            if (EXPS / f"{head}{i}{tail}" / "preds.npz").exists()]


def load(pattern: str) -> dict:
    d = expand(pattern)[0]
    z = np.load(d / "preds.npz", allow_pickle=False)
    return {"prob": z["prob"].astype(float), "y": z["y_true"].astype(int),
            "dir": d.name}


def curve(prob: np.ndarray, y: np.ndarray, m_grid, folds: int = FOLDS,
          reps: int = REPS, seed: int = SEED) -> list[dict]:
    n = len(y)
    rng = np.random.default_rng(seed)
    score = cb.score_all(prob, "lac", rng)
    rows = []
    for m in m_grid:
        if m > n:
            continue
        covs, sizes = [], []
        for _ in range(reps):
            order = rng.permutation(n)
            parts = np.array_split(order, folds)
            fold_cov, fold_size = [], []
            for k in range(folds):
                held = parts[k]
                pool = np.concatenate([parts[j] for j in range(folds) if j != k])
                take = min(m, len(pool))
                idx = rng.choice(pool, take, replace=False)
                s_cal = score[idx, y[idx]]
                q = cb.qhat(s_cal, ALPHA)
                sets = cb.predict_sets(score[held], q)
                fold_cov.append(float(sets[np.arange(len(held)), y[held]].mean()))
                fold_size.append(float(sets.sum(1).mean()))
            covs.append(float(np.mean(fold_cov)))
            sizes.append(float(np.mean(fold_size)))
        covs = np.array(covs)
        rows.append({
            "m": int(m), "frac": round(m / n, 3), "n": int(n),
            "usable": int(min(m, n - int(np.ceil(n / folds)))),
            "median": round(float(np.median(covs)), 4),
            "p10": round(float(np.percentile(covs, 10)), 4),
            "p90": round(float(np.percentile(covs, 90)), 4),
            "set_size": round(float(np.median(sizes)), 3),
            "share_at_or_above_target": round(float((covs >= TARGET).mean()), 4),
        })
    return rows


def in_sample(prob: np.ndarray, y: np.ndarray, m: int, reps: int = REPS,
              seed: int = SEED) -> dict:
    """The existing estimator, reproduced for the contrast row."""
    rng = np.random.default_rng(seed)
    score = cb.score_all(prob, "lac", rng)
    covs = []
    for _ in range(reps):
        idx = rng.choice(len(y), min(m, len(y)), replace=False)
        q = cb.qhat(score[idx, y[idx]], ALPHA)
        sets = cb.predict_sets(score, q)
        covs.append(float(sets[np.arange(len(y)), y].mean()))
    covs = np.array(covs)
    return {"m": int(min(m, len(y))),
            "median": round(float(np.median(covs)), 4),
            "p10": round(float(np.percentile(covs, 10)), 4),
            "p90": round(float(np.percentile(covs, 90)), 4)}


def qhat_report(prob: np.ndarray, y: np.ndarray) -> dict:
    """The in-sample quantile uses the evaluation rows themselves; report the
    gap between the in-sample and the cross-fitted qhat at m = n."""
    rng = np.random.default_rng(SEED)
    score = cb.score_all(prob, "lac", rng)
    q_all = cb.qhat(score[np.arange(len(y)), y], ALPHA)
    q_loo = []
    n = len(y)
    for k in range(FOLDS):
        held = np.array_split(np.arange(n), FOLDS)[k]
        pool = np.setdiff1d(np.arange(n), held)
        q_loo.append(cb.qhat(score[pool, y[pool]], ALPHA))
    return {"qhat_insample": round(float(q_all), 6),
            "qhat_crossfit_mean": round(float(np.mean(q_loo)), 6),
            "qhat_crossfit_sd": round(float(np.std(q_loo)), 6)}


def main() -> None:
    out = {"alpha": ALPHA, "folds": FOLDS, "reps": REPS, "arms": {}}
    for name, (pat, _) in ARMS.items():
        a = load(pat)
        rows = curve(a["prob"], a["y"], M_GRID)
        last = in_sample(a["prob"], a["y"], len(a["y"]))
        out["arms"][name] = {
            "dir": a["dir"], "n": int(len(a["y"])),
            "crossfit": rows, "insample_m_all": last,
            "qhat": qhat_report(a["prob"], a["y"]),
        }

    (REPORTS / "labelbudget_cf.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 标签预算：cross-fitting 版", "",
             f"alpha={ALPHA}, folds={FOLDS}, reps={REPS}", ""]
    for name, v in out["arms"].items():
        lines += [f"## {name}  (n={v['n']})", "",
                  "| m | 比例 | 可用于校准 | 中位覆盖 | 10–90% | 中位 \\|C\\| | P(cov≥0.90) |",
                  "|---|---|---|---|---|---|---|"]
        for r in v["crossfit"]:
            lines.append(
                f"| {r['m']} | {r['frac']:.3f} | {r['usable']} | {r['median']:.4f} | "
                f"[{r['p10']:.4f}, {r['p90']:.4f}] | {r['set_size']:.2f} | "
                f"{r['share_at_or_above_target']:.3f} |")
        i = v["insample_m_all"]
        lines += ["", f"同口径 in-sample（m=n，校准与评估同行）：覆盖中位 {i['median']:.4f}"
                      f" [{i['p10']:.4f}, {i['p90']:.4f}]，"
                      f"q̂ in-sample {v['qhat']['qhat_insample']:.6f} vs "
                      f"cross-fit {v['qhat']['qhat_crossfit_mean']:.6f}", ""]
    (REPORTS / "labelbudget_cf.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
