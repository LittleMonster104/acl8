#!/usr/bin/env python3
"""Seed-mean cluster bootstrap for the capacity-matched control.

The encoder statistic is averaged over training seeds inside every resample;
the LLM contributes its single saved forward pass. Budget thresholds are
re-optimised inside each question-cluster resample. This replaces the earlier
seed-0-only paired intervals. No training, model calls or downloads.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import v5_f1_matched as fm

ROOT = Path(__file__).resolve().parents[1]
REPS = 4000
SEED = 20261117
BLOCK = 100


def point(hit: np.ndarray, size: np.ndarray) -> float:
    cov = hit.mean(axis=0)
    ok = size.mean(axis=0) <= fm.BUDGET
    return float(cov[ok].max()) if ok.any() else 0.0


def paired(arms: list[dict], llm: dict, seed: int) -> dict:
    n = len(llm["y"])
    grid = np.unique(np.concatenate(
        [np.linspace(0.01, 0.99, 99)] +
        [a["prob"].max(1).round(3) for a in arms + [llm]]))
    enc = []
    for a in arms:
        h, s = fm.budget_tables(a["prob"], a["y"], grid)
        c = fm.covered(a["prob"], a["y"], a["dev_prob"], a["dev_y"])
        enc.append((h, s, c))
    hb, sb = fm.budget_tables(llm["prob"], llm["y"], grid)
    cb = fm.covered(llm["prob"], llm["y"], llm["dev_prob"], llm["dev_y"])
    _, inv = np.unique(llm["question"].astype(str), return_inverse=True)
    G = inv.max() + 1

    point_cov = float(np.mean([c.mean() for _, _, c in enc]) - cb.mean())
    point_budg = float(np.mean([point(h, s) for h, s, _ in enc]) - point(hb, sb))
    rng = np.random.default_rng(seed)
    dc = np.empty(REPS)
    db = np.empty(REPS)
    for lo in range(0, REPS, BLOCK):
        reps = min(BLOCK, REPS - lo)
        picks = rng.integers(0, G, size=(reps, G))
        counts = np.zeros((reps, G))
        for r in range(reps):
            counts[r] = np.bincount(picks[r], minlength=G)
        w = counts[:, inv]
        tot = w.sum(axis=1, keepdims=True)
        cboot = w @ cb / tot[:, 0]
        cov_b = w @ hb / tot
        ok_b = (w @ sb / tot) <= fm.BUDGET
        bboot = np.where(ok_b, cov_b, -np.inf).max(axis=1)
        ca = np.zeros(reps)
        ba = np.zeros(reps)
        for h, s, c in enc:
            ca += (w @ c / tot[:, 0]) / len(enc)
            cov_a = w @ h / tot
            ok_a = (w @ s / tot) <= fm.BUDGET
            ba += np.where(ok_a, cov_a, -np.inf).max(axis=1) / len(enc)
        dc[lo:lo + reps] = ca - cboot
        db[lo:lo + reps] = ba - bboot

    def ci(x):
        return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]

    return {"delta_coverage": round(point_cov, 4), "coverage_ci": ci(dc),
            "delta_budg": round(point_budg, 4), "budg_ci": ci(db),
            "encoder_seeds": len(enc), "clusters": int(G)}


def main() -> None:
    report = {"reps": REPS, "seed": SEED,
              "method": "seed-mean encoder minus single-run LLM; thresholds re-selected per resample",
              "pairs": []}
    for setting, arms in fm.SETTINGS.items():
        llm_label = next(k for k in arms if "7B" in k)
        llm = fm.load_arm(fm.EXPS / arms[llm_label])
        for label, pattern in arms.items():
            if label == llm_label:
                continue
            dirs = fm.expand(pattern)
            enc = [fm.load_arm(d) for d in dirs]
            r = paired(enc, llm, SEED + len(report["pairs"]) + 1)
            r.update({"setting": setting, "arm": label, "dirs": [d.name for d in dirs]})
            report["pairs"].append(r)
            print(setting, label, r["delta_budg"], r["budg_ci"], flush=True)
    (ROOT / "reports" / "f1_matched_seedmean.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Capacity-matched control: seed-mean paired bootstrap", "",
             "The encoder is averaged over seeds inside every question-cluster resample; "
             "the LLM is a single forward pass. Budget thresholds are re-selected per resample.", "",
             "| Setting | Arm | Δcoverage [95% CI] | Δbudg [95% CI] | Seeds |",
             "|---|---|---|---|---|"]
    for r in report["pairs"]:
        lines.append(f"| {r['setting']} | {r['arm']} | {r['delta_coverage']:+.4f} "
                     f"[{r['coverage_ci'][0]:+.4f}, {r['coverage_ci'][1]:+.4f}] | "
                     f"{r['delta_budg']:+.4f} [{r['budg_ci'][0]:+.4f}, "
                     f"{r['budg_ci'][1]:+.4f}] | {r['encoder_seeds']} |")
    (ROOT / "reports" / "f1_matched_seedmean.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
