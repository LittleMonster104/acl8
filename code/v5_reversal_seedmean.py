#!/usr/bin/env python3
"""Seed-mean paired inference for the coverage--efficiency reversal.

The encoder statistic is the mean over training seeds, matching the main
trade-off table. Each LLM contributes one deterministic forward pass. Whole
questions are resampled, and each seed's budget threshold is re-optimised inside
every resample. All four main settings and all three system pairs are included.
No training, model calls, downloads or annotations.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

import reversal_stats as rs
import v5_budget_oof as bo
import v5_f1_matched as fm

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPS = 4000
SEED = 20261117
BLOCK = 100
BUDGET = 2.0


def arrays(a: dict) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(ROOT / a["path"], allow_pickle=True)
    return z["prob"].astype(float), z["y_true"].astype(int)


def point(hit: np.ndarray, size: np.ndarray) -> float:
    cov = hit.mean(axis=0)
    ok = size.mean(axis=0) <= BUDGET
    return float(cov[ok].max()) if ok.any() else 0.0


def prepare(arms: list[dict], grid: np.ndarray) -> list[tuple]:
    out = []
    for a in arms:
        p, y = arrays(a)
        h, s = fm.budget_tables(p, y, grid)
        out.append((h, s, a["covered_cp"], point(h, s)))
    return out


def paired(enc: list[dict], llm: dict, pair_seed: int) -> dict:
    grid = np.unique(np.concatenate(
        [np.linspace(0.01, 0.99, 99)] +
        [arrays(a)[0].max(1).round(3) for a in enc + [llm]]))
    ea = prepare(enc, grid)
    lb = prepare([llm], grid)[0]
    hb, sb, cb, point_b = lb
    n = len(cb)
    inv = np.empty(n, dtype=int)
    for j, idx in enumerate(llm["groups"]):
        inv[idx] = j
    G = len(llm["groups"])
    point_cov = float(np.mean([c.mean() for _, _, c, _ in ea]) - cb.mean())
    point_budg = float(np.mean([p for _, _, _, p in ea]) - point_b)
    rng = np.random.default_rng(pair_seed)
    dc = np.empty(REPS)
    db = np.empty(REPS)
    rev = np.empty(REPS, dtype=bool)
    for lo in range(0, REPS, BLOCK):
        reps = min(BLOCK, REPS - lo)
        picks = rng.integers(0, G, size=(reps, G))
        counts = np.zeros((reps, G))
        for r in range(reps):
            counts[r] = np.bincount(picks[r], minlength=G)
        w = counts[:, inv]
        tot = w.sum(axis=1, keepdims=True)
        cov_b = w @ hb / tot
        ok_b = (w @ sb / tot) <= BUDGET
        bb = np.where(ok_b, cov_b, -np.inf).max(axis=1)
        cboot = w @ cb / tot[:, 0]
        ca = np.zeros(reps)
        ba = np.zeros(reps)
        for h, s, c, _ in ea:
            ca += (w @ c / tot[:, 0]) / len(ea)
            cov_a = w @ h / tot
            ok_a = (w @ s / tot) <= BUDGET
            ba += np.where(ok_a, cov_a, -np.inf).max(axis=1) / len(ea)
        dc[lo:lo + reps] = ca - cboot
        db[lo:lo + reps] = ba - bb
        rev[lo:lo + reps] = (np.sign(dc[lo:lo + reps]) *
                             np.sign(db[lo:lo + reps]) < 0)

    def ci(x):
        return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]

    def pval(x):
        return float(min(1.0, max(2.0 / (REPS + 1),
                         2 * min((x <= 0).mean(), (x >= 0).mean()))))

    return {"delta_coverage": round(point_cov, 4), "coverage_ci": ci(dc),
            "delta_budget": round(point_budg, 4), "budget_ci": ci(db),
            "coverage_p": round(pval(dc), 4), "budget_p": round(pval(db), 4),
            "reversal_probability": round(float(rev.mean()), 4),
            "encoder_seeds": len(ea), "clusters": int(G)}


def point_summary(arms: dict[str, list[dict]]) -> dict:
    metrics = {}
    for system, runs in arms.items():
        cov = float(np.mean([a["cov"] for a in runs]))
        budg = float(np.mean([
            point(*fm.budget_tables(*arrays(a), np.unique(np.concatenate([
                np.linspace(0.01, 0.99, 99), arrays(a)[0].max(1).round(3)]))))
            for a in runs]))
        metrics[system] = {"coverage": cov, "budget": budg}
    top_cov = max(metrics, key=lambda s: metrics[s]["coverage"])
    top_budg = max(metrics, key=lambda s: metrics[s]["budget"])
    seed_verdicts = []
    for j in range(len(arms["RoB-base"])):
        row = {"RoB-base": {"coverage": arms["RoB-base"][j]["cov"],
                            "budget": point(*fm.budget_tables(*arrays(arms["RoB-base"][j]),
                np.unique(np.concatenate([np.linspace(0.01, 0.99, 99),
                    arrays(arms["RoB-base"][j])[0].max(1).round(3)]))))}}
        for system in ("1.5B", "7B"):
            row[system] = metrics[system]
        seed_verdicts.append(max(row, key=lambda s: row[s]["coverage"]) !=
                             max(row, key=lambda s: row[s]["budget"]))
    return {"systems": metrics, "top_coverage": top_cov, "top_budget": top_budg,
            "reversal": top_cov != top_budg,
            "seed_reversals": int(sum(seed_verdicts)),
            "n_encoder_seeds": len(seed_verdicts)}


def main() -> None:
    report = {"method": {"reps": REPS, "seed": SEED, "budget": BUDGET,
                         "resampling_unit": "question",
                         "encoder": "mean over seeds inside each resample",
                         "llm": "single deterministic forward pass",
                         "thresholds": "re-optimised inside every resample"},
              "settings": {}, "pairs": []}
    for corpus, sp, _long, label, n_seeds in bo.SETTINGS:
        arms = {"RoB-base": [bo.load_system("RoB-base", corpus, sp, j)
                             for j in range(n_seeds)],
                "1.5B": [bo.load_system("1.5B", corpus, sp, 0)],
                "7B": [bo.load_system("7B", corpus, sp, 0)]}
        report["settings"][label] = point_summary(arms)
        for sa, sb in combinations(rs.SYSTEMS, 2):
            r = paired(arms[sa], arms[sb][0], SEED + len(report["pairs"]) + 1)
            r.update({"setting": label, "system_a": sa, "system_b": sb})
            report["pairs"].append(r)
            print(label, sa, sb, r["delta_budget"], r["budget_ci"], flush=True)
    report["summary"] = {
        "coverage_ci_exclude_zero": sum(
            r["coverage_ci"][0] > 0 or r["coverage_ci"][1] < 0 for r in report["pairs"]),
        "budget_ci_exclude_zero": sum(
            r["budget_ci"][0] > 0 or r["budget_ci"][1] < 0 for r in report["pairs"]),
        "reversal_probability_range_shifted": [
            min(r["reversal_probability"] for r in report["pairs"] if "UA" not in r["setting"]),
            max(r["reversal_probability"] for r in report["pairs"] if "UA" not in r["setting"])],
    }
    (REPORTS / "reversal_seedmean.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Seed-mean reversal analysis", "",
             "Encoder means over seeds are matched to the main trade-off table; "
             "each LLM is one forward pass. Questions are resampled and thresholds "
             "re-optimised inside every resample.", "",
             "| Setting | Pair | Δcoverage [95% CI] | Δbudg [95% CI] | P(reversal) |",
             "|---|---|---|---|---|"]
    for r in report["pairs"]:
        lines.append(f"| {r['setting']} | {r['system_a']} − {r['system_b']} | "
                     f"{r['delta_coverage']:+.4f} [{r['coverage_ci'][0]:+.4f}, "
                     f"{r['coverage_ci'][1]:+.4f}] | {r['delta_budget']:+.4f} "
                     f"[{r['budget_ci'][0]:+.4f}, {r['budget_ci'][1]:+.4f}] | "
                     f"{r['reversal_probability']:.3f} |")
    lines += ["", json.dumps(report["summary"], ensure_ascii=False)]
    (REPORTS / "reversal_seedmean.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
