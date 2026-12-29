#!/usr/bin/env python3
"""Evaluate the complete Mohler CV artifact without selecting folds or seeds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import conformal_baseline as cb
import v5_budget_oof as bo
import v5_f1_matched as fm
import v5_mohler_cv as cv
import v5_reversal_seedmean as rsm
from reversal_stats import budget_mask

ROOT = Path(__file__).resolve().parents[1]
OUT = cv.OUT
REPORTS = ROOT / "reports"
ALPHA = 0.10
N_IID = 20
SEED = 20261118


def fold_arrays(system: str, fold: int, seed: int = 0) -> tuple[Path, Path]:
    if system == "RoB-base":
        return OUT / f"fold{fold}_s{seed}" / "preds.npz", OUT / f"fold{fold}_s{seed}" / "preds.npz"
    return (OUT / f"llm_{system}_fold{fold}" / "preds.npz",
            OUT / f"llm_{system}_fold{fold}" / "preds.npz")


def collect(system: str, n_seeds: int) -> list[dict]:
    runs = []
    for seed in range(n_seeds):
        probs, ys, questions, covered, sizes = [], [], [], [], []
        for fold in range(cv.N_FOLDS):
            path, _ = fold_arrays(system, fold, seed)
            z = np.load(path, allow_pickle=True)
            p = z["prob"].astype(float)
            y = z["y_true"].astype(int)
            q = z["question"].astype(str)
            dp = z["dev_prob"].astype(float)
            dy = z["dev_y_true"].astype(int)
            rng = np.random.default_rng(0)
            sc = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
            qhat = cb.qhat(sc, ALPHA)
            sets = cb.predict_sets(cb.score_all(p, "lac", rng), qhat)
            probs.append(p)
            ys.append(y)
            questions.append(q)
            covered.append(sets[np.arange(len(y)), y].astype(float))
            sizes.append(sets.sum(axis=1).astype(float))
        p = np.concatenate(probs)
        y = np.concatenate(ys)
        q = np.concatenate(questions)
        hit = np.concatenate(covered)
        size = np.concatenate(sizes)
        _, inv = np.unique(q, return_inverse=True)
        groups = [np.flatnonzero(inv == j) for j in range(inv.max() + 1)]
        runs.append({"prob": p, "y": y, "question": q, "groups": groups,
                     "covered_cp": hit, "size": size,
                     "coverage": float(hit.mean()), "set_size": float(size.mean())})
    return runs


def iid_coverage(run: dict) -> dict:
    rng = np.random.default_rng(SEED)
    vals = []
    n = len(run["y"])
    for _ in range(N_IID):
        hits = []
        for fold in range(cv.N_FOLDS):
            path, _ = fold_arrays("RoB-base", fold, 0)
            z = np.load(path, allow_pickle=True)
            fold_q = z["question"].astype(str)
            idx = np.flatnonzero(np.isin(run["question"], np.unique(fold_q)))
            perm = rng.permutation(idx)
            half = len(perm) // 2
            cal, test = perm[:half], perm[half:]
            p, y = run["prob"], run["y"]
            sc = 1 - p[cal, y[cal]]
            q = cb.qhat(sc, ALPHA)
            sets = cb.predict_sets(1 - p[test], q)
            hits.append(sets[np.arange(len(test)), y[test]].astype(float))
        vals.append(float(np.concatenate(hits).mean()))
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
            "reps": N_IID}


def threshold_sensitivity(run: dict) -> dict:
    exact_t, exact_cov, exact_size = bo.select_threshold(run["prob"], run["y"])
    oof_h = np.empty(len(run["y"]))
    oof_s = np.empty(len(run["y"]))
    all_idx = np.arange(len(run["y"]))
    for test_idx in run["groups"]:
        train_idx = np.setdiff1d(all_idx, test_idx)
        t, _, _ = bo.select_threshold(run["prob"][train_idx], run["y"][train_idx])
        h, s = bo.apply_threshold(run["prob"][test_idx], run["y"][test_idx], t)
        oof_h[test_idx] = h
        oof_s[test_idx] = s
    return {"grid": fm.budg_point(run["prob"], run["y"]),
            "exact": exact_cov, "exact_size": exact_size,
            "oof": float(oof_h.mean()), "oof_size": float(oof_s.mean())}


def summary(run: dict) -> dict:
    p, y = run["prob"], run["y"]
    pred = p.argmax(axis=1)
    _, budg_hit, _ = budget_mask(p, y, 2.0)
    q_cov = [float(run["covered_cp"][g].mean()) for g in run["groups"]]
    q_budg = [float(budg_hit[g].mean()) for g in run["groups"]]
    out = {"coverage": run["coverage"], "set_size": run["set_size"],
           "question_macro_coverage": float(np.mean(q_cov)),
           "question_macro_budg": float(np.mean(q_budg)),
           "worst_question_coverage": float(np.min(q_cov)),
           "worst_question_budg": float(np.min(q_budg)),
           "all_class": float((run["size"] == 5).mean()),
           "singleton": float((run["size"] == 1).mean()),
           "ece": float(cb.ece(p, y)["ece"]),
           "accuracy": float((pred == y).mean()),
           "macro_f1": float(f1_score(y, pred, labels=list(range(5)),
                                      average="macro", zero_division=0)),
           "iid": iid_coverage(run)}
    out.update(threshold_sensitivity(run))
    return out


def save_aggregated(system: str, runs: list[dict]) -> list[dict]:
    arms = []
    for j, run in enumerate(runs):
        name = f"{system.replace('.', 'p')}_s{j}"
        path = OUT / f"aggregated_{name}" / "preds.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, prob=run["prob"], y_true=run["y"],
                            question=run["question"])
        arms.append({"path": str(path.relative_to(ROOT)),
                     "covered_cp": run["covered_cp"], "cov": run["coverage"],
                     "groups": run["groups"]})
    return arms


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        out[i] = min(running, 1.0)
    return out


def main() -> None:
    enc = collect("RoB-base", cv.N_SEEDS)
    llm15 = collect("1.5B", 1)
    llm7 = collect("7B", 1)
    runs = {"RoB-base": enc, "1.5B": llm15, "7B": llm7}
    summaries = {system: [summary(r) for r in rs] for system, rs in runs.items()}
    mean_summary = {}
    for system, rows in summaries.items():
        keys = ["coverage", "question_macro_coverage", "worst_question_coverage",
                "question_macro_budg", "worst_question_budg", "set_size",
                "all_class", "singleton", "ece", "accuracy", "macro_f1", "grid",
                "exact", "exact_size", "oof", "oof_size"]
        mean_summary[system] = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        mean_summary[system]["iid_mean"] = float(np.mean([r["iid"]["mean"] for r in rows]))
        mean_summary[system]["iid_sd"] = float(np.mean([r["iid"]["sd"] for r in rows]))
        mean_summary[system]["n_seeds"] = len(rows)

    arms = {system: save_aggregated(system, rows) for system, rows in runs.items()}
    pairs = []
    for system in ("1.5B", "7B"):
        r = rsm.paired(arms["RoB-base"], arms[system][0], SEED + len(pairs) + 1)
        r.update({"pair": f"RoB-base - {system}"})
        pairs.append(r)
    for metric in ("coverage", "budget"):
        for r, adjusted in zip(pairs, holm([r[metric + "_p"] for r in pairs])):
            r[metric + "_holm"] = adjusted

    top_cov = max(mean_summary, key=lambda s: mean_summary[s]["coverage"])
    top_budg = max(mean_summary, key=lambda s: mean_summary[s]["grid"])
    seed_reversals = []
    for j, er in enumerate(enc):
        for system, llm_runs in (("1.5B", llm15), ("7B", llm7)):
            seed_reversals.append(bool(llm_runs[0]["coverage"] > er["coverage"]
                                       and summaries[system][0]["grid"] < summaries["RoB-base"][j]["grid"]))
    report = {
        "protocol": "reports/mohler_cv_protocol.json",
        "n": len(enc[0]["y"]), "questions": len(enc[0]["groups"]),
        "alpha": ALPHA, "budget": 2.0,
        "systems": mean_summary, "per_seed": summaries, "pairs": pairs,
        "top_coverage": top_cov, "top_budget": top_budg,
        "top1_reversal": top_cov != top_budg,
        "pairwise_reversal": {s: bool(mean_summary[s]["coverage"] > mean_summary["RoB-base"]["coverage"]
                                      and mean_summary[s]["grid"] < mean_summary["RoB-base"]["grid"])
                              for s in ("1.5B", "7B")},
        "seed_reversals": int(sum(seed_reversals)),
        "seed_comparisons": len(seed_reversals),
        "note": "All five outer folds and all five encoder seeds are retained. budg remains a descriptive diagnostic; OOF and exact variants are sensitivity checks.",
    }
    (REPORTS / "mohler_cv_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Mohler question-level CV replication", "",
             f"five folds, five encoder seeds, {report['n']} answers, "
             f"{report['questions']} question clusters; alpha=0.10, B=2.", "",
             "| System | Seeds | macro-F1 | Shift cov. | iid cov. | |C| | All-class | ECE | budg | OOF budg | OOF |C| |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for system, v in mean_summary.items():
        lines.append(f"| {system} | {v['n_seeds']} | {v['macro_f1']:.4f} | "
                     f"{v['coverage']:.4f} | {v['iid_mean']:.4f} | {v['set_size']:.3f} | "
                     f"{v['all_class']:.3f} | {v['ece']:.3f} | {v['grid']:.4f} | "
                     f"{v['oof']:.4f} | {v['oof_size']:.3f} |")
    lines += ["", f"Top coverage={top_cov}; top budg={top_budg}; reversal={report['top1_reversal']}.",
              f"Pairwise reversal={report['pairwise_reversal']}; seed-level reversals="
              f"{report['seed_reversals']}/{report['seed_comparisons']}.", ""]
    for r in pairs:
        lines.append(f"{r['pair']}: Δcoverage={r['delta_coverage']:+.4f} "
                     f"[{r['coverage_ci'][0]:+.4f},{r['coverage_ci'][1]:+.4f}], "
                     f"Δbudg={r['delta_budget']:+.4f} [{r['budget_ci'][0]:+.4f},"
                     f"{r['budget_ci'][1]:+.4f}], P(reversal)={r['reversal_probability']:.3f}.")
    (REPORTS / "mohler_cv_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
