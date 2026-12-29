#!/usr/bin/env python3
"""Held-out-question sensitivity for budgeted coverage.

For each question fold, select the probability threshold using only the other
questions, maximising coverage subject to mean set size <= B. Apply that
threshold to the held-out question. Pool held-out hits and set sizes over all
questions. The OOF mean set size is reported rather than constrained after the
fact. Exact and grid-based in-sample values are included for comparison.

No training, model calls, downloads or annotations; inputs are saved arrays.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qba_core import threshold
import reversal_stats as rs
import conformal_baseline as cb
from reliability_tradeoff import budget_coverage

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
BUDGET = 2.0
SETTINGS = rs.SETTINGS + [("scientsbank", "ud", "test_ud", "SciEntsBank UD", 3)]


def select_threshold(prob: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    t = threshold(prob, BUDGET)
    h, sizes = apply_threshold(prob, y, t)
    return float(t), float(h.mean()), float(sizes.mean())


def load_system(system: str, corpus: str, sp: str, seed: int) -> dict:
    if sp != "ud" or system == "RoB-base":
        return rs.load_system(system, corpus, sp, seed)
    model = {"1.5B": "Qwen2.5-1.5B-Instruct",
             "7B": "Qwen2.5-7B-Instruct"}[system]
    f = ROOT / "experiments" / f"scientsbank_ud_llm-{model}" / "preds.npz"
    z = np.load(f, allow_pickle=True)
    p = z["prob"].astype(float)
    y = z["y_true"].astype(int)
    q = z["question"].astype(str)
    dp = z["dev_prob"].astype(float)
    dy = z["dev_y_true"].astype(int)
    rng = np.random.default_rng(rs.SEED)
    s_cal = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
    qhat = cb.qhat(s_cal, rs.ALPHA)
    sets = cb.predict_sets(cb.score_all(p, "lac", rng), qhat)
    _, inv = np.unique(q, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    covered = sets[np.arange(len(y)), y].astype(float)
    return {"path": str(f.relative_to(ROOT)), "n": len(y), "groups": groups,
            "question": q, "covered_cp": covered, "cov": float(covered.mean())}


def apply_threshold(prob: np.ndarray, y: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    sets = prob >= t
    return (sets[np.arange(len(y)), y].astype(float), sets.sum(axis=1).astype(float))


def evaluate(system: str, corpus: str, sp: str, n_seeds: int) -> dict:
    runs = 1 if system != "RoB-base" else n_seeds
    per_seed = []
    for seed in range(runs):
        a = load_system(system, corpus, sp, seed)
        z = np.load(ROOT / a["path"], allow_pickle=True)
        prob = z["prob"].astype(float)
        y = z["y_true"].astype(int)
        exact_t, exact_cov, exact_size = select_threshold(prob, y)
        oof_h = np.empty(len(y))
        oof_s = np.empty(len(y))
        folds = []
        for j, test_idx in enumerate(a["groups"]):
            train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
            t = threshold(prob[train_idx], BUDGET)
            train_hits, train_sizes = apply_threshold(prob[train_idx], y[train_idx], t)
            train_cov, train_size = float(train_hits.mean()), float(train_sizes.mean())
            h, s = apply_threshold(prob[test_idx], y[test_idx], t)
            oof_h[test_idx] = h
            oof_s[test_idx] = s
            folds.append({"question_index": j, "n_test": int(len(test_idx)),
                          "threshold": t, "train_coverage": train_cov,
                          "train_set_size": train_size,
                          "test_coverage": float(h.mean()),
                          "test_set_size": float(s.mean())})
        per_seed.append({
            "seed": seed,
            "grid_insample_coverage": float(budget_coverage(prob, y, BUDGET)),
            "exact_insample_coverage": exact_cov,
            "exact_insample_set_size": exact_size,
            "oof_coverage": float(oof_h.mean()),
            "oof_set_size": float(oof_s.mean()),
            "oof_singleton_rate": float((oof_s == 1).mean()),
            "folds": folds,
        })
    out = {}
    for key in ("grid_insample_coverage", "exact_insample_coverage",
                "exact_insample_set_size", "oof_coverage", "oof_set_size",
                "oof_singleton_rate"):
        vals = np.array([r[key] for r in per_seed])
        out[key] = float(vals.mean())
        out[key + "_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    out["n_seeds"] = runs
    out["per_seed"] = per_seed
    return out


def main() -> None:
    report = {"budget": BUDGET,
              "method": "leave-one-question-out threshold selection; pooled held-out answers",
              "settings": {}}
    for corpus, sp, _sp_long, label, n_seeds in SETTINGS:
        systems = {s: evaluate(s, corpus, sp, n_seeds) for s in rs.SYSTEMS}
        by_grid = max(rs.SYSTEMS, key=lambda s: systems[s]["grid_insample_coverage"])
        by_exact = max(rs.SYSTEMS, key=lambda s: systems[s]["exact_insample_coverage"])
        by_oof = max(rs.SYSTEMS, key=lambda s: systems[s]["oof_coverage"])
        cp = {s: float(np.mean([load_system(s, corpus, sp, j)["cov"]
                                for j in range(systems[s]["n_seeds"])])) for s in rs.SYSTEMS}
        by_cp = max(cp, key=cp.get)
        report["settings"][label] = {
            "systems": systems,
            "top_grid_insample": by_grid,
            "top_exact_insample": by_exact,
            "top_oof": by_oof,
            "top_marginal_coverage": by_cp,
            "reversal_grid": by_grid != by_cp,
            "reversal_exact": by_exact != by_cp,
            "reversal_oof": by_oof != by_cp,
        }
        print(f"{label:16s} CP={by_cp:8s} grid={by_grid:8s} "
              f"exact={by_exact:8s} OOF={by_oof:8s}", flush=True)

    (REPORTS / "budget_oof.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Held-out-question budgeted coverage", "",
             "Thresholds are selected on all other questions and applied to the held-out question; "
             "OOF set size is measured, not clipped to the budget.", "",
             "| Setting | System | Grid in-sample | Exact in-sample | OOF coverage | OOF mean set size |",
             "|---|---|---|---|---|---|"]
    for label, setting in report["settings"].items():
        for s, v in setting["systems"].items():
            lines.append(f"| {label} | {s} | {v['grid_insample_coverage']:.4f} | "
                         f"{v['exact_insample_coverage']:.4f} | {v['oof_coverage']:.4f} | "
                         f"{v['oof_set_size']:.3f} |")
        lines.append(f"| {label} | reversal, grid / exact / OOF | "
                     f"{setting['reversal_grid']} | {setting['reversal_exact']} | "
                     f"{setting['reversal_oof']} | |")
    (REPORTS / "budget_oof.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
