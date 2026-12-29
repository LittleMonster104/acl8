#!/usr/bin/env python3
"""Legacy sensitivity analysis. The current manuscript uses qba_audit.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import conformal_baseline as cb
from reliability_tradeoff import budget_coverage
from qba_core import conformal_sets, log_power, threshold

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"

ALPHA = 0.10
TARGET = 0.90
BUDGET = 2.0
GAMMAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
M_GRID = (20, 40, 80, 160, 320, 819)
REPS = 200
SEED = 20261115

ENCODERS = [
    ("Beetle UA / base", "v4-beetle-ua-base-s{n}"),
    ("Beetle UQ / base", "v4-beetle-uq-base-s{n}"),
    ("Beetle UQ / large-MNLI", "v4-beetle-uq-large-mnli-s{n}"),
    ("SciEntsBank UQ / base", "v4-scientsbank-uq-base-s{n}"),
    ("SciEntsBank UD / base", "v4-scientsbank-ud-base-s{n}"),
]
LLMS = [
    ("Beetle UA / 1.5B", "llmprob-Qwen2.5-1.5B-Instruct-beetle-test_ua"),
    ("Beetle UA / 7B", "llmprob-Qwen2.5-7B-Instruct-beetle-test_ua"),
    ("Beetle UQ / 1.5B", "llmprob-Qwen2.5-1.5B-Instruct-beetle-test_uq"),
    ("Beetle UQ / 7B", "llmprob-Qwen2.5-7B-Instruct-beetle-test_uq"),
    ("SciEntsBank UQ / 1.5B", "llmprob-Qwen2.5-1.5B-Instruct-scientsbank-test_uq"),
    ("SciEntsBank UQ / 7B", "llmprob-Qwen2.5-7B-Instruct-scientsbank-test_uq"),
]


def reparam(prob: np.ndarray, gamma: float) -> np.ndarray:
    """Strictly increasing reparameterisation, renormalised to a pmf."""
    return np.exp(log_power(prob, gamma))


def csets(prob: np.ndarray, dev_prob: np.ndarray, dev_y: np.ndarray) -> tuple:
    cutoff = -cb.qhat(-dev_prob[np.arange(len(dev_y)), dev_y], ALPHA)
    return prob >= cutoff, float(1 - cutoff)


def budget_topk(prob: np.ndarray, y: np.ndarray, budget: float = BUDGET) -> float:
    """Coverage of the best top-k set whose mean size respects the budget.

    Depends only on the ordering of the rows, so it is invariant under any
    strictly increasing reparameterisation.
    """
    K = prob.shape[1]
    order = np.argsort(-prob, axis=1, kind="stable")
    best = 0.0
    for k in range(1, K + 1):
        if k > budget:
            continue
        top = order[:, :k]
        hit = (top == y[:, None]).any(1).mean()
        best = max(best, float(hit))
    return best


def budget_dense(prob: np.ndarray, y: np.ndarray,
                 budget: float = BUDGET) -> float:
    t = threshold(prob, budget)
    return float((prob[np.arange(len(y)), y] >= t).mean())


def macro_f1(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    f1s = []
    for c in range(k):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def per_seed_arrays(pattern: str) -> list:
    out = []
    for s in range(5):
        p = EXPS / pattern.format(n=s) / "preds.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        out.append((z["prob"].astype(float), z["y_true"].astype(int),
                    z["dev_prob"].astype(float), z["dev_y_true"].astype(int)))
    return out


def single_arrays(name: str) -> list:
    p = EXPS / name / "preds.npz"
    if not p.exists():
        return []
    z = np.load(p, allow_pickle=False)
    return [(z["prob"].astype(float), z["y_true"].astype(int),
             z["dev_prob"].astype(float), z["dev_y_true"].astype(int))]


def analyse(name: str, arrays: list) -> dict:
    """Scale sensitivity and label budget for one system."""
    if not arrays:
        return {}
    K = arrays[0][0].shape[1]
    scale_rows = []
    for g in GAMMAS:
        cov, size, bscan, btop, bdense, acc, f1 = [], [], [], [], [], [], []
        for prob, y, dp, dy in arrays:
            logp, logcal = log_power(prob, g), log_power(dp, g)
            p = np.exp(logp)
            sets = conformal_sets(logp, logcal, dy, ALPHA)
            cov.append(float(sets[np.arange(len(y)), y].mean()))
            size.append(float(sets.sum(1).mean()))
            bscan.append(float(budget_coverage(p, y, BUDGET)))
            btop.append(budget_topk(logp, y))
            bdense.append(budget_dense(logp, y))
            pred = logp.argmax(1)
            acc.append(float((pred == y).mean()))
            f1.append(macro_f1(y, pred, K))
        scale_rows.append({
            "gamma": g,
            "coverage": round(float(np.mean(cov)), 4),
            "sd": round(float(np.std(cov)), 4),
            "set_size": round(float(np.mean(size)), 3),
            "budget_scan": round(float(np.mean(bscan)), 4),
            "budget_topk": round(float(np.mean(btop)), 4),
            "budget_dense": round(float(np.mean(bdense)), 4),
            "accuracy": round(float(np.mean(acc)), 4),
            "macro_f1": round(float(np.mean(f1)), 4),
        })

    prob, y, dp, dy = arrays[0]
    rng = np.random.default_rng(SEED)
    bu = round(float(budget_topk(prob, y)), 4)
    budget_rows = []
    for m in M_GRID:
        if m > len(y):
            continue
        covs, sizes = [], []
        for _ in range(REPS):
            idx = rng.choice(len(y), m, replace=False)
            s_cal = cb.score_all(prob[idx], "lac", rng)[np.arange(m), y[idx]]
            q = cb.qhat(s_cal, ALPHA)
            sets = cb.predict_sets(cb.score_all(prob, "lac", rng), q)
            covs.append(float(sets[np.arange(len(y)), y].mean()))
            sizes.append(float(sets.sum(1).mean()))
        budget_rows.append({
            "m": m, "frac": round(m / len(y), 3),
            "median": round(float(np.median(covs)), 4),
            "p10": round(float(np.percentile(covs, 10)), 4),
            "p90": round(float(np.percentile(covs, 90)), 4),
            "set_size": round(float(np.median(sizes)), 3),
            "budget": bu,
            "share_at_or_above_target": round(
                float(np.mean(np.array(covs) >= TARGET)), 4),
        })
    return {"K": K, "n": int(len(y)), "scale": scale_rows,
            "label_budget": budget_rows}


def structure_rows() -> list:
    """One row per measured setting: who leads on coverage, by how much, and
    whether the budgeted criterion disagrees.

    """
    out = []
    trade = json.loads((REPORTS / "reliability_tradeoff.json").read_text())
    groups = {}
    for key, v in trade["rows"].items():
        setting, sysname = key.split("|")
        groups.setdefault(setting, []).append((sysname, v))
    label = {"beetle/test_ua": "Beetle UA", "beetle/test_uq": "Beetle UQ",
             "scientsbank/test_uq": "SciEntsBank UQ",
             "scientsbank/test_ud": "SciEntsBank UD"}
    for setting, rows in groups.items():
        K = 5
        if len(rows) < 2:
            # SciEntsBank UD has a single encoder row here; its LLM arm is
            # added from reports/scientsbank_ud_llm.json below.
            continue
        rows.sort(key=lambda z: -z[1]["coverage"])
        lead, run = rows[0], rows[1]
        out.append({
            "setting": label.get(setting, setting),
            "K": K,
            "leader": lead[0], "runner": run[0],
            "cov_lead": round(lead[1]["coverage"], 4),
            "cov_margin": round(lead[1]["coverage"] - run[1]["coverage"], 4),
            "degeneracy": round(lead[1]["set_size"] / K, 3),
            "budg_lead": round(lead[1]["budget_cov"], 4),
            "budg_runner": round(run[1]["budget_cov"], 4),
            "budg_gap": round(run[1]["budget_cov"] - lead[1]["budget_cov"], 4),
            "reversal": bool(lead[1]["budget_cov"] < run[1]["budget_cov"]),
            "source": "reports/reliability_tradeoff.json",
        })

    ud = json.loads((REPORTS / "scientsbank_ud_llm.json").read_text())
    enc = ud["encoder_baseline_roberta_ud"]["mean"]
    ud15 = json.loads((REPORTS / "scientsbank_ud_llm_1p5B.json").read_text())
    systems = [("RoBERTa-base", enc), ("Qwen2.5-1.5B (zero-shot)", ud15["zero_shot_llm"]),
               ("Qwen2.5-7B (zero-shot)", ud["zero_shot_llm"])]
    (first, lead), (second, run) = sorted(systems, key=lambda x: -x[1]["coverage"])[:2]
    ud_row = {
        "setting": "SciEntsBank UD", "K": 5,
        "leader": first, "runner": second,
        "cov_lead": round(lead["coverage"], 4),
        "cov_margin": round(lead["coverage"] - run["coverage"], 4),
        "degeneracy": round(lead["set_size"] / 5, 3),
        "budg_lead": round(lead["cov_b"], 4),
        "budg_runner": round(run["cov_b"], 4),
        "budg_gap": round(run["cov_b"] - lead["cov_b"], 4),
        "reversal": bool(lead["cov_b"] < run["cov_b"]),
        "source": "reports/scientsbank_ud_llm_1p5B.json",
    }
    out = [r for r in out if r["setting"] != "SciEntsBank UD"] + [ud_row]

    mn = json.loads((REPORTS / "mnli_llm_covb.json").read_text())
    enc, llm = mn["encoder_baseline_roberta_large_mnli"], mn["zero_shot_llm"]
    out.append({
        "setting": "MNLI mismatched", "K": 3,
        "leader": "RoBERTa-large-MNLI", "runner": "Qwen2.5-7B (zero-shot)",
        "cov_lead": round(enc["coverage"], 4),
        "cov_margin": round(enc["coverage"] - llm["coverage"], 4),
        "degeneracy": round(enc["set_size"] / 3, 3),
        "budg_lead": round(enc["cov_b"], 4),
        "budg_runner": round(llm["cov_b"], 4),
        "budg_gap": round(enc["cov_b"] - llm["cov_b"], 4),
        "reversal": bool(enc["cov_b"] < llm["cov_b"]),
        "source": "reports/mnli_llm_covb.json",
    })
    return out


def main() -> None:
    out = {"alpha": ALPHA, "budget": BUDGET, "reps": REPS, "systems": {}}
    for name, pat in ENCODERS:
        out["systems"][name] = analyse(name, per_seed_arrays(pat))
    for name, d in LLMS:
        out["systems"][name] = analyse(name, single_arrays(d))
    out["structure"] = structure_rows()

    (REPORTS / "mechanism_bound.json").write_text(
        json.dumps(out, indent=2) + "\n")

    lines = ["# Mechanism bound: scale sensitivity, label budget, structure", "",
             f"alpha={ALPHA}, budget={BUDGET}, reps={REPS}", ""]
    for name, v in out["systems"].items():
        if not v:
            continue
        lines += [f"## {name}  (K={v['K']}, n={v['n']})", "",
                  "| gamma | cov | sd | |C| | budg(grid) | budg(top-k) | budg(dense) | acc | macro-F1 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in v["scale"]:
            lines.append(
                f"| {r['gamma']} | {r['coverage']:.4f} | {r['sd']:.4f} | "
                f"{r['set_size']:.3f} | {r['budget_scan']:.4f} | "
                f"{r['budget_topk']:.4f} | {r['budget_dense']:.4f} | "
                f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} |")
        lines += ["", "| m | frac | median cov | p10 | p90 | median |C| | budg (m-invariant) | P(cov>=0.90) |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in v["label_budget"]:
            lines.append(
                f"| {r['m']} | {r['frac']:.3f} | {r['median']:.4f} | "
                f"{r['p10']:.4f} | {r['p90']:.4f} | {r['set_size']:.3f} | "
                f"{r['budget']:.4f} | {r['share_at_or_above_target']:.3f} |")
        lines.append("")
    lines += ["## Structure criterion", "",
              "| setting | leader | cov | cov margin | leader |C|/K | budg (lead) | budg (runner) | reversal |",
              "|---|---|---|---|---|---|---|---|"]
    for r in out["structure"]:
        lines.append(
            f"| {r['setting']} | {r['leader']} | {r['cov_lead']:.4f} | "
            f"{r['cov_margin']:+.4f} | {r['degeneracy']:.3f} | "
            f"{r['budg_lead']:.4f} | {r['budg_runner']:.4f} | "
            f"{r['reversal']} |")
    lines.append("")
    (REPORTS / "mechanism_bound.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {REPORTS/'mechanism_bound.json'} and .md")


if __name__ == "__main__":
    main()
