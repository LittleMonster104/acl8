#!/usr/bin/env python3
"""Cluster bootstrap for the reversal with the budget threshold re-selected.

The original reversal analysis selects the budgeted-coverage threshold once on
all test rows and keeps it fixed during resampling. This script repeats each
question-cluster bootstrap with the threshold optimised inside every resample,
so the intervals include threshold-selection variability. All inputs are saved
probability arrays; no training, model calls, downloads or annotations.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

import reversal_stats as rs
from v5_f1_matched import budget_tables

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPS = 4000
SEED = 20261117
BUDGET = 2.0
BLOCK = 100


def point_from_tables(hit: np.ndarray, size: np.ndarray) -> float:
    cov = hit.mean(axis=0)
    ok = size.mean(axis=0) <= BUDGET
    return float(cov[ok].max()) if ok.any() else 0.0


def nested_pair(a: dict, b: dict, pair_seed: int) -> dict:
    n = a["n"]
    grid = np.unique(np.concatenate([
        np.linspace(0.01, 0.99, 99),
        np.load(ROOT / a["path"], allow_pickle=True)["prob"].max(1).round(3),
        np.load(ROOT / b["path"], allow_pickle=True)["prob"].max(1).round(3),
    ]))
    pa = np.load(ROOT / a["path"], allow_pickle=True)["prob"].astype(float)
    pb = np.load(ROOT / b["path"], allow_pickle=True)["prob"].astype(float)
    ya = np.load(ROOT / a["path"], allow_pickle=True)["y_true"].astype(int)
    yb = np.load(ROOT / b["path"], allow_pickle=True)["y_true"].astype(int)
    ha, sa = budget_tables(pa, ya, grid)
    hb, sb = budget_tables(pb, yb, grid)
    ca, cb = a["covered_cp"], b["covered_cp"]

    groups = a["groups"]
    G = len(groups)
    inv = np.empty(n, dtype=int)
    for j, idx in enumerate(groups):
        inv[idx] = j
    assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(n))

    point = {
        "delta_coverage": float(ca.mean() - cb.mean()),
        "delta_budget": point_from_tables(ha, sa) - point_from_tables(hb, sb),
    }
    rng = np.random.default_rng(pair_seed)
    dc = np.empty(REPS)
    db = np.empty(REPS)
    rev = np.empty(REPS, dtype=bool)
    for lo in range(0, REPS, BLOCK):
        reps = min(BLOCK, REPS - lo)
        picks = rng.integers(0, G, size=(reps, G))
        counts = np.zeros((reps, G), dtype=float)
        for r in range(reps):
            counts[r] = np.bincount(picks[r], minlength=G)
        w = counts[:, inv]
        tot = w.sum(axis=1, keepdims=True)
        dc[lo:lo + reps] = (w @ (ca - cb) / tot[:, 0])

        cov_a = w @ ha / tot
        cov_b = w @ hb / tot
        ok_a = (w @ sa / tot) <= BUDGET
        ok_b = (w @ sb / tot) <= BUDGET
        ba = np.where(ok_a, cov_a, -np.inf).max(axis=1)
        bb = np.where(ok_b, cov_b, -np.inf).max(axis=1)
        db[lo:lo + reps] = ba - bb
        rev[lo:lo + reps] = (np.sign(dc[lo:lo + reps]) *
                             np.sign(db[lo:lo + reps]) < 0)

    def ci(x: np.ndarray) -> list[float]:
        return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]

    def p_two_sided(x: np.ndarray) -> float:
        # Monte Carlo floor avoids reporting zero from a finite resample.
        return float(min(1.0, max(2.0 / (REPS + 1),
                         2 * min((x <= 0).mean(), (x >= 0).mean()))))

    return {
        "delta_coverage": round(point["delta_coverage"], 4),
        "delta_budget": round(point["delta_budget"], 4),
        "coverage_ci": ci(dc),
        "budget_ci": ci(db),
        "coverage_p": round(p_two_sided(dc), 4),
        "budget_p": round(p_two_sided(db), 4),
        "reversal_probability": round(float(rev.mean()), 4),
        "n_thresholds": int(len(grid)),
    }


def main() -> None:
    old = json.loads((REPORTS / "reversal_stats.json").read_text())
    old_pairs = {(r["setting"], r["system_a"], r["system_b"]): r
                 for r in old["pairs"]}
    rows = []
    pair_seed = SEED
    for corpus, sp, _sp_long, label, _n_seeds in rs.SETTINGS:
        systems = {s: rs.load_system(s, corpus, sp, 0) for s in rs.SYSTEMS}
        for sa, sb in combinations(rs.SYSTEMS, 2):
            pair_seed += 1
            r = nested_pair(systems[sa], systems[sb], pair_seed)
            r.update({"setting": label, "system_a": sa, "system_b": sb})
            prev = old_pairs[(label, sa, sb)]
            r["fixed_threshold_budget_ci"] = prev["delta_budget_ci"]
            r["fixed_threshold_reversal_probability"] = prev["bootstrap_reversal_prob"]
            rows.append(r)
            print(f"{label:16s} {sa:8s}-{sb:4s} "
                  f"Dbudg={r['delta_budget']:+.4f} "
                  f"nested={r['budget_ci']} fixed={r['fixed_threshold_budget_ci']}",
                  flush=True)

    report = {
        "method": {
            "reps": REPS, "seed": SEED, "budget": BUDGET,
            "resampling_unit": "question",
            "threshold_selection": "re-optimised inside every bootstrap resample",
            "encoder_seed": 0,
            "llm_runs": "one deterministic forward pass per model",
        },
        "pairs": rows,
        "summary": {
            "coverage_ci_exclude_zero": sum(
                r["coverage_ci"][0] > 0 or r["coverage_ci"][1] < 0 for r in rows),
            "budget_ci_exclude_zero": sum(
                r["budget_ci"][0] > 0 or r["budget_ci"][1] < 0 for r in rows),
        },
    }
    (REPORTS / "reversal_nested.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Reversal bootstrap with threshold re-selection", "",
        f"question-cluster bootstrap, {REPS} resamples, budget={BUDGET}; "
        "the budget threshold is re-optimised inside each resample.", "",
        "| Setting | Pair | Δcoverage [95% CI] | Δbudg, nested [95% CI] | "
        "Δbudg, fixed [95% CI] | P(reversal) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        def interval(v):
            return f"[{v[0]:+.4f}, {v[1]:+.4f}]"
        lines.append(
            f"| {r['setting']} | {r['system_a']} − {r['system_b']} | "
            f"{r['delta_coverage']:+.4f} {interval(r['coverage_ci'])} | "
            f"{r['delta_budget']:+.4f} {interval(r['budget_ci'])} | "
            f"{interval(r['fixed_threshold_budget_ci'])} | "
            f"{r['reversal_probability']:.3f} |")
    lines += ["", f"Intervals excluding zero: coverage "
              f"{report['summary']['coverage_ci_exclude_zero']}/9; nested budg "
              f"{report['summary']['budget_ci_exclude_zero']}/9.", "",
              "These are descriptive paired diagnostics on saved probabilities, "
              "not a conformal guarantee or a correction for few-cluster inference."]
    (REPORTS / "reversal_nested.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
