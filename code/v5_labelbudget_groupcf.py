#!/usr/bin/env python3
"""Question-grouped cross-fitting for the target-label budget curve.

Questions, not answers, are assigned to five folds. Every calibrator excludes
all answers to the evaluated questions. Coverage and set size are pooled over
held-out answers within each repetition. All available training seeds are
reported separately and pooled. No training, downloads or annotations.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import conformal_baseline as cb
from v5_labelbudget_cf import ARMS, M_GRID, expand

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ALPHA = 0.10
TARGET = 1 - ALPHA
FOLDS = 5
REPS = 200
SEED = 20261117


def load(path: Path) -> dict:
    z = np.load(path / "preds.npz", allow_pickle=False)
    return {"prob": z["prob"].astype(float), "y": z["y_true"].astype(int),
            "question": z["question"].astype(str), "dir": path.name}


def one_seed(a: dict, seed: int) -> list[dict]:
    prob, y = a["prob"], a["y"]
    questions, inv = np.unique(a["question"], return_inverse=True)
    groups = [np.flatnonzero(inv == j) for j in range(len(questions))]
    rng = np.random.default_rng(seed)
    score = cb.score_all(prob, "lac", rng)
    out = []
    for m in M_GRID:
        covs, sizes, usable = [], [], []
        for _ in range(REPS):
            order = rng.permutation(len(groups))
            parts = np.array_split(order, FOLDS)
            all_hits, all_sizes = [], []
            used = []
            for part in parts:
                held = np.concatenate([groups[j] for j in part])
                pool = np.concatenate([groups[j] for j in order if j not in set(part)])
                take = min(m, len(pool))
                used.append(take)
                idx = rng.choice(pool, take, replace=False)
                q = cb.qhat(score[idx, y[idx]], ALPHA)
                sets = cb.predict_sets(score[held], q)
                all_hits.append(sets[np.arange(len(held)), y[held]].astype(float))
                all_sizes.append(sets.sum(axis=1).astype(float))
            covs.append(float(np.concatenate(all_hits).mean()))
            sizes.append(float(np.concatenate(all_sizes).mean()))
            usable.append(float(np.mean(used)))
        covs = np.asarray(covs)
        sizes = np.asarray(sizes)
        out.append({
            "m": int(m), "usable_mean": round(float(np.mean(usable)), 1),
            "coverage_mean": round(float(covs.mean()), 4),
            "coverage_median": round(float(np.median(covs)), 4),
            "coverage_p10": round(float(np.percentile(covs, 10)), 4),
            "coverage_p90": round(float(np.percentile(covs, 90)), 4),
            "set_size_mean": round(float(sizes.mean()), 4),
            "share_at_or_above_target": round(float((covs >= TARGET).mean()), 4),
            "_covs": covs, "_sizes": sizes,
        })
    return out


def main() -> None:
    report = {"alpha": ALPHA, "folds": FOLDS, "reps_per_seed": REPS,
              "seed": SEED, "grouping": "question", "arms": {}}
    for name, (pattern, _) in ARMS.items():
        paths = expand(pattern)
        seeds = []
        for j, path in enumerate(paths):
            rows = one_seed(load(path), SEED + j)
            seeds.append({"dir": path.name, "curve": rows})
            print(name, path.name, "done", flush=True)
        pooled = []
        for k, m in enumerate(M_GRID):
            covs = np.concatenate([s["curve"][k]["_covs"] for s in seeds])
            sizes = np.concatenate([s["curve"][k]["_sizes"] for s in seeds])
            pooled.append({
                "m": int(m),
                "usable_mean": round(float(np.mean([
                    s["curve"][k]["usable_mean"] for s in seeds])), 1),
                "coverage_mean": round(float(covs.mean()), 4),
                "coverage_median": round(float(np.median(covs)), 4),
                "coverage_p10": round(float(np.percentile(covs, 10)), 4),
                "coverage_p90": round(float(np.percentile(covs, 90)), 4),
                "set_size_mean": round(float(sizes.mean()), 4),
                "share_at_or_above_target": round(float((covs >= TARGET).mean()), 4),
            })
        for s in seeds:
            for row in s["curve"]:
                row.pop("_covs")
                row.pop("_sizes")
        report["arms"][name] = {"n_seeds": len(seeds), "seeds": seeds,
                                "pooled": pooled}
    (REPORTS / "labelbudget_groupcf.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Question-grouped cross-fitted label budget", "",
             f"five question folds, {REPS} repetitions per seed; coverage and set size "
             "are pooled over held-out answers before summarising.", ""]
    for name, arm in report["arms"].items():
        lines += [f"## {name} ({arm['n_seeds']} seeds)", "",
                  "| m | Mean usable | Coverage mean | 10 to 90% | Mean |C| | P(cov>=0.90) |",
                  "|---|---|---|---|---|---|"]
        for r in arm["pooled"]:
            lines.append(f"| {r['m']} | {r['usable_mean']:.1f} | "
                         f"{r['coverage_mean']:.4f} | [{r['coverage_p10']:.4f}, "
                         f"{r['coverage_p90']:.4f}] | {r['set_size_mean']:.3f} | "
                         f"{r['share_at_or_above_target']:.3f} |")
        lines.append("")
    (REPORTS / "labelbudget_groupcf.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
