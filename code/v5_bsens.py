#!/usr/bin/env python3
r"""Budget sensitivity of the cov_B diagnostic (M4).

The paper fixes the set-size budget at B = 2.  This script recomputes the
budgeted coverage and the top-1 verdict for B in {1.5, 2.0, 2.5, 3.0} on the
primary analysis systems (RoB-base seed 0, Qwen 1.5B, Qwen 7B, exactly as in
code/reversal_stats.py), so the reversal claim can be shown to be an
ordering-level statement rather than an artefact of one budget choice.

Output: reports/bsens.json and reports/bsens.md.  Zero new training; the
saved probability arrays are reused.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import conformal_baseline as cb

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"

ALPHA = 0.10
BUDGETS = [1.5, 2.0, 2.5, 3.0]
SEED = 20261112

SYSTEMS = ["RoB-base", "1.5B", "7B"]
SETTINGS = [
    ("beetle", "ua", "Beetle UA"),
    ("beetle", "uq", "Beetle UQ"),
    ("scientsbank", "uq", "SciEntsBank UQ"),
]


def prob_path(system: str, corpus: str, sp: str) -> Path:
    if system == "RoB-base":
        return EXPS / f"v4-{corpus}-{sp}-base-s0" / "preds.npz"
    model = {"1.5B": "Qwen2.5-1.5B-Instruct",
             "7B": "Qwen2.5-7B-Instruct"}[system]
    return EXPS / f"llmprob-{model}-{corpus}-test_{sp}" / "preds.npz"


def cov_b(prob: np.ndarray, y: np.ndarray, budget: float) -> float:
    ts = np.unique(np.concatenate(
        [np.linspace(0.01, 0.99, 99), prob.max(1).round(3)]))
    best = 0.0
    idx = np.arange(len(y))
    for t in ts:
        sets = prob >= t
        if sets.sum(1).mean() > budget:
            continue
        cov = float(sets[idx, y].mean())
        if cov > best:
            best = cov
    return best


def main() -> None:
    report = {
        "method": {
            "alpha": ALPHA, "budgets": BUDGETS, "seed": SEED,
            "systems": "RoB-base seed 0 (primary analysis of reversal_stats), "
                       "zero-shot 1.5B and 7B",
            "cov_b": "max coverage over max-prob thresholds with mean |C| <= B",
        },
        "settings": {},
    }
    for corpus, sp, label in SETTINGS:
        cov_b_by_system = {s: {} for s in SYSTEMS}
        for s in SYSTEMS:
            f = prob_path(s, corpus, sp)
            z = np.load(f, allow_pickle=True)
            p = np.asarray(z["prob"], dtype=float)
            y = np.asarray(z["y_true"], dtype=int)
            for b in BUDGETS:
                cov_b_by_system[s][str(b)] = round(cov_b(p, y, b), 4)
        tops = {
            str(b): max(SYSTEMS, key=lambda s: cov_b_by_system[s][str(b)])
            for b in BUDGETS
        }
        top_cov = {  # marginal coverage ordering, budget-independent
            s: round(float((np.asarray(
                np.load(prob_path(s, corpus, sp), allow_pickle=True)["prob"],
                dtype=float).argmax(1) == np.asarray(
                np.load(prob_path(s, corpus, sp), allow_pickle=True)["y_true"],
                dtype=int)).mean()), 4) for s in SYSTEMS
        }
        # marginal coverage ordering uses conformal cov, not argmax accuracy;
        # recompute conformal coverage exactly as reversal_stats.load_system
        conf_cov = {}
        for s in SYSTEMS:
            z = np.load(prob_path(s, corpus, sp), allow_pickle=True)
            p = np.asarray(z["prob"], dtype=float)
            y = np.asarray(z["y_true"], dtype=int)
            dp = np.asarray(z["dev_prob"], dtype=float)
            dy = np.asarray(z["dev_y_true"], dtype=int)
            rng = np.random.default_rng(SEED)
            s_cal = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
            qhat = cb.qhat(s_cal, ALPHA)
            sets = cb.predict_sets(cb.score_all(p, "lac", rng), qhat)
            conf_cov[s] = round(float(sets[np.arange(len(y)), y].mean()), 4)
        top_marginal = max(SYSTEMS, key=lambda s: conf_cov[s])
        report["settings"][label] = {
            "cov_b": cov_b_by_system,
            "cov_b_top": tops,
            "marginal_cov": conf_cov,
            "marginal_top": top_marginal,
            "reversal_by_budget": {
                str(b): tops[str(b)] != top_marginal for b in BUDGETS},
            "reversal_stable_over_budgets": len(
                set(tops[str(b)] != top_marginal for b in BUDGETS)) == 1,
        }

    out = REPORTS / "bsens.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    lines = [
        "# cov_B 预算敏感性（M4，零新实验）",
        "",
        "系统与主分析一致（RoB-base seed 0、零样本 1.5B/7B）。",
        "cov_B = 平均 $|C|\\le B$ 下 max-prob 阈值扫描的最高覆盖。",
        "",
        "| 设定 | 边际覆盖首位 | " + " | ".join(f"B={b}" for b in BUDGETS) + " |",
        "|---|---|" + "---|" * len(BUDGETS),
    ]
    for label, s in report["settings"].items():
        row = [f"| {label} | {s['marginal_top']} " + f"(cov {s['marginal_cov'][s['marginal_top']]:.3f})"]
        for b in BUDGETS:
            top = s["cov_b_top"][str(b)]
            rev = "R" if s["reversal_by_budget"][str(b)] else "."
            row.append(f"{top} {rev}")
        lines.append(" | ".join(row) + " |")
    lines += ["", "R = 预算首位与边际首位不同（反转）。稳定性行：",
              ""]
    for label, s in report["settings"].items():
        lines.append(f"- {label}: 反转判定在全部 B 上{'一致' if s['reversal_stable_over_budgets'] else '不一致'}"
                     f"（{ {b: ('R' if s['reversal_by_budget'][str(b)] else '.') for b in BUDGETS} }）")
    (REPORTS / "bsens.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} and reports/bsens.md")
    for label, s in report["settings"].items():
        print(f"  {label:16s} marginal_top={s['marginal_top']:9s} "
              f"budget_tops={[s['cov_b_top'][str(b)] for b in BUDGETS]} "
              f"reversal={[s['reversal_by_budget'][str(b)] for b in BUDGETS]}")


if __name__ == "__main__":
    main()
