#!/usr/bin/env python3
r"""Content-level assurance analyses A1--A5 (second-round review follow-up).

Every computation consumes only saved probability arrays in
experiments/*/preds.npz or the already-generated reports/*.json. No training,
no model forward pass, no download, no new annotation, no new dataset.

A1 Uncalibrated control quantities. Nine system pairs are compared on
   per-answer top-1 accuracy and maximum softmax probability, neither of
   which passes through the shared alpha=0.10 conformal calibration. The
   same question-clustered paired bootstrap as reports/reversal_stats.json
   is used. Pre-registered reading (fixed before running): if the
   uncalibrated differences exclude zero in markedly more pairs than the
   calibrated marginal-coverage differences (0/9), the 0/9 result is mainly
   a consequence of calibrating every system to one nominal target; if they
   do not, few-cluster sampling variance is the main explanation.

A2 RAPS-regularised score control. A2 applies the regularised APS score of
   Angelopoulos et al. (2021) to the saved 7B probabilities on Beetle/UQ.
   Pre-registered rule: a configuration counts as a score-function
   explanation if it lowers mean |C| by >= 1.0 while keeping coverage in
   [0.85, 0.95]. cov_B is deliberately NOT part of this rule: it is a
   threshold sweep over the saved probabilities and is invariant to the
   conformal score function, so requiring it to rise would make the test
   vacuous. A small (lambda, k_reg) grid is reported in full, with no
   post-hoc selection of the best cell.

A3 LAC versus APS on the six dev-to-test settings, extracted from the
   existing reports/conformal_baseline.json (which already computed both
   score functions at four alpha values for every setting).

A4 Calibration-set size sensitivity. Question-disjoint dev arrays are
   subsampled without replacement at five absolute sizes with 20 resamples
   each, recomputing the LAC quantile and test coverage. This is a
   subsample of the existing dev split, not a new train/dev partition.

A5 Leave-one-question-out with the cov_B threshold re-selected inside each
   fold, versus the fixed full-test threshold used in reversal_stats.py.
   This measures the winner's-curse direction that the paper only declared.

Output: reports/content_assurance.json and reports/content_assurance.md
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

import conformal_baseline as cb
from reversal_stats import (SEED as REV_SEED, SETTINGS, SYSTEMS, budget_mask,
                            holm, prob_path)

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"

ALPHA = 0.10
BUDGET = 2.0
N_BOOT = 4000
SEED = 20261113

# (corpus, split key, display, seed-0 experiment pattern) for A4
CALIB_ROWS = [
    ("beetle", "ua", "Beetle UA base", "v4-beetle-ua-base-s{n}"),
    ("beetle", "ua", "Beetle UA large-MNLI", "v4-beetle-ua-large-mnli-s{n}"),
    ("beetle", "uq", "Beetle UQ base", "v4-beetle-uq-base-s{n}"),
    ("beetle", "uq", "Beetle UQ large-MNLI", "v4-beetle-uq-large-mnli-s{n}"),
    ("scientsbank", "uq", "SciEntsBank UQ base",
     "v4-scientsbank-uq-base-s{n}"),
    ("scientsbank", "ud", "SciEntsBank UD base",
     "v4-scientsbank-ud-base-s{n}"),
]
CALIB_FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
CALIB_REPEATS = 20

RAPS_LAMBDAS = [0.01, 0.05, 0.10]
RAPS_KREGS = [1, 3, 5]
RAPS_PRIMARY = (0.05, 3)


def ci(samples: np.ndarray) -> list[float]:
    return [round(float(np.quantile(samples, 0.025)), 4),
            round(float(np.quantile(samples, 0.975)), 4)]


def load_raw(system: str, corpus: str, sp: str) -> dict:
    f = prob_path(system, corpus, sp, 0)
    z = np.load(f, allow_pickle=True)
    p = np.asarray(z["prob"], dtype=float)
    y = np.asarray(z["y_true"], dtype=int)
    q = np.asarray(z["question"]).astype(str)
    uniq, inv = np.unique(q, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    return {
        "p": p, "y": y, "groups": groups,
        "acc": (p.argmax(1) == y).astype(float),
        "maxp": p.max(1),
        "path": str(f.relative_to(ROOT)),
    }


def pair_boot(d: np.ndarray, groups, rng) -> dict:
    point = float(d.mean())
    ng = len(groups)
    bs = np.empty(N_BOOT)
    for k in range(N_BOOT):
        idx = np.concatenate([groups[j] for j in rng.integers(0, ng, ng)])
        bs[k] = d[idx].mean()
    c = ci(bs)
    # Same bootstrap tail probability as reversal_stats.py::paired_bootstrap:
    # the null is not imposed by centring, so a distribution entirely on one
    # side of zero gives p = 0 at the Monte Carlo resolution of 2/N_BOOT.
    p = 2.0 * min(float((bs <= 0).mean()), float((bs >= 0).mean()))
    return {"delta": round(point, 4), "ci": c,
            "excludes_zero": bool(c[0] > 0 or c[1] < 0),
            "p": round(min(p, 1.0), 4)}


def a1_uncalibrated(rng) -> dict:
    pairs = []
    for corpus, sp, sp_long, label, _ in SETTINGS:
        sysd = {s: load_raw(s, corpus, sp) for s in SYSTEMS}
        groups = sysd["RoB-base"]["groups"]
        for s in SYSTEMS:
            assert len(sysd[s]["y"]) == len(sysd["RoB-base"]["y"])
            assert [len(g) for g in sysd[s]["groups"]] == [len(g) for g in groups]
        for a, b in combinations(SYSTEMS, 2):
            ra = pair_boot(sysd[a]["acc"] - sysd[b]["acc"], groups, rng)
            rb = pair_boot(sysd[a]["maxp"] - sysd[b]["maxp"], groups, rng)
            pairs.append({
                "setting": label, "system_a": a, "system_b": b,
                "delta_accuracy": ra, "delta_maxprob": rb,
            })
    acc_holm = holm([r["delta_accuracy"]["p"] for r in pairs])
    max_holm = holm([r["delta_maxprob"]["p"] for r in pairs])
    for r, pa, pm in zip(pairs, acc_holm, max_holm):
        r["delta_accuracy"]["holm_p"] = pa
        r["delta_maxprob"]["holm_p"] = pm
    n_acc = sum(r["delta_accuracy"]["excludes_zero"] for r in pairs)
    n_max = sum(r["delta_maxprob"]["excludes_zero"] for r in pairs)
    n_acc_h = sum(r["delta_accuracy"]["holm_p"] < 0.05 for r in pairs)
    n_max_h = sum(r["delta_maxprob"]["holm_p"] < 0.05 for r in pairs)
    rule = ("If uncalibrated differences exclude zero in markedly more of "
            "the nine pairs than the calibrated marginal-coverage "
            "differences (0/9), the shared calibration target is a major "
            "source of the 0/9 result; otherwise few-cluster sampling "
            "variance is the main source. Holm-adjusted counts are reported "
            "alongside raw intervals and are part of the reading, not an "
            "afterthought.")
    rev = json.loads((REPORTS / "reversal_stats.json").read_text())
    max_dcov = max(abs(r["delta_coverage"]) for r in rev["pairs"])
    max_dacc = max(abs(r["delta_accuracy"]["delta"]) for r in pairs)
    max_dmax = max(abs(r["delta_maxprob"]["delta"]) for r in pairs)
    n_raw = max(n_acc, n_max)
    if n_raw >= 5 and max(n_acc_h, n_max_h) == 0:
        verdict = ("constructive compression confirmed, with few-cluster "
                   "variance as a co-explanation")
    elif n_raw >= 5:
        verdict = "shared calibration target dominates the 0/9 non-separation"
    elif n_raw >= 2:
        verdict = "both the calibration target and cluster variance contribute"
    else:
        verdict = "few-cluster sampling variance dominates the 0/9 result"
    if max(n_acc_h, n_max_h) > 0:
        holm_clause = (
            f"Holm adjustment leaves {n_acc_h}/9 (accuracy) and "
            f"{n_max_h}/9 (max-probability) significant, against 0/9 for "
            "the calibrated marginal differences, so the shared calibration "
            "target is the dominant source of the 0/9 non-separation. "
            "Few-cluster variance still limits all three quantities.")
    else:
        holm_clause = (
            "Holm adjustment leaves 0/9 significant for every quantity, so "
            "few-cluster sampling variance is a co-explanation.")
    caveat = ("Raw intervals for the uncalibrated quantities exclude zero in "
              f"{n_raw}/9 pairs. " + holm_clause +
              " The magnitude comparison is independent of significance: "
              f"|Delta cov| is at most {max_dcov:.3f}, while "
              f"|Delta accuracy| reaches {max_dacc:.3f} and "
              f"|Delta max-prob| {max_dmax:.3f}. The 0/9 result is not "
              "evidence of low discriminative power of the scalar coverage "
              "statistic in general.")
    return {
        "rule": rule, "pairs": pairs,
        "n_accuracy_excludes_zero": n_acc,
        "n_maxprob_excludes_zero": n_max,
        "n_accuracy_holm_sig": n_acc_h,
        "n_maxprob_holm_sig": n_max_h,
        "calibrated_marginal_excludes_zero": 0,
        "max_abs_delta_coverage": round(max_dcov, 4),
        "max_abs_delta_accuracy": round(max_dacc, 4),
        "max_abs_delta_maxprob": round(max_dmax, 4),
        "verdict": verdict,
        "caveat": caveat,
        "note": "The same question draw is shared by all metrics within a "
                "replicate. Holm is applied within each metric's family of "
                "nine pairs.",
    }


def raps_score(prob: np.ndarray, lam: float, k_reg: int,
               rng: np.random.Generator) -> np.ndarray:
    """Regularised APS score matrix (lower is more plausible)."""
    order = np.argsort(-prob, axis=1)
    sorted_p = np.take_along_axis(prob, order, axis=1)
    u = rng.random((len(prob), 1))
    cum = np.cumsum(sorted_p, axis=1) - u * sorted_p
    ranks = np.arange(1, prob.shape[1] + 1, dtype=float)[None, :]
    s_sorted = cum + lam * np.maximum(0.0, ranks - k_reg)
    out = np.empty_like(prob)
    np.put_along_axis(out, order, s_sorted, axis=1)
    return out


def raps_metrics(p_test, y_test, p_dev, y_dev, lam, k_reg) -> dict:
    rng = np.random.default_rng(0)
    s_cal = raps_score(p_dev, lam, k_reg, rng)[np.arange(len(y_dev)), y_dev]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(raps_score(p_test, lam, k_reg, rng), q)
    sizes = sets.sum(1)
    cov_b, _, _ = budget_mask(p_test, y_test, BUDGET)
    return {
        "lambda": lam, "k_reg": k_reg,
        "coverage": round(float(sets[np.arange(len(y_test)), y_test].mean()), 4),
        "set_size": round(float(sizes.mean()), 4),
        "all_class": round(float((sizes == p_test.shape[1]).mean()), 4),
        "qhat": round(float(q), 4),
        "cov_b": round(float(cov_b), 4),
    }


def lac_metrics(p_test, y_test, p_dev, y_dev) -> dict:
    """The LAC baseline actually used in the paper, for reference."""
    rng = np.random.default_rng(0)
    s_cal = cb.score_all(p_dev, "lac", rng)[np.arange(len(y_dev)), y_dev]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(p_test, "lac", rng), q)
    sizes = sets.sum(1)
    cov_b, _, _ = budget_mask(p_test, y_test, BUDGET)
    return {
        "lambda": 0.0, "k_reg": p_test.shape[1],
        "coverage": round(float(sets[np.arange(len(y_test)), y_test].mean()), 4),
        "set_size": round(float(sizes.mean()), 4),
        "all_class": round(float((sizes == p_test.shape[1]).mean()), 4),
        "qhat": round(float(q), 4),
        "cov_b": round(float(cov_b), 4),
        "arm": "LAC (paper baseline)",
    }


def a2_raps() -> dict:
    f = prob_path("7B", "beetle", "uq", 0)
    z = np.load(f, allow_pickle=True)
    p = np.asarray(z["prob"], dtype=float)
    y = np.asarray(z["y_true"], dtype=int)
    dp = np.asarray(z["dev_prob"], dtype=float)
    dy = np.asarray(z["dev_y_true"], dtype=int)
    arms = {"LAC_paper_baseline": lac_metrics(p, y, dp, dy)}
    baseline = raps_metrics(p, y, dp, dy, 0.0, p.shape[1])
    baseline["arm"] = "APS, no regularisation"
    arms["APS_baseline"] = baseline
    for lam in RAPS_LAMBDAS:
        for k in RAPS_KREGS:
            key = f"RAPS_l{lam:g}_k{k}"
            m = raps_metrics(p, y, dp, dy, lam, k)
            m["arm"] = f"lambda={lam:g}, k_reg={k}"
            m["is_primary"] = (lam, k) == RAPS_PRIMARY
            arms[key] = m
    rule = ("A configuration counts as a score-function explanation if it "
            "lowers mean |C| by >= 1.0 relative to the unregularised APS "
            "baseline while keeping coverage in [0.85, 0.95]. cov_B is not "
            "part of the rule because it is invariant to the conformal "
            "score function. All nine grid cells are reported; none is "
            "selected post hoc.")
    triggered = [k for k, m in arms.items()
                 if k.startswith("RAPS_")
                 and baseline["set_size"] - m["set_size"] >= 1.0
                 and 0.85 <= m["coverage"] <= 0.95]
    return {
        "source": str(f.relative_to(ROOT)),
        "n_test": int(len(y)), "n_dev": int(len(dy)),
        "primary": {"lambda": RAPS_PRIMARY[0], "k_reg": RAPS_PRIMARY[1]},
        "grid": {"lambdas": RAPS_LAMBDAS, "k_regs": RAPS_KREGS},
        "arms": arms, "rule": rule, "triggered_arms": triggered,
        "score_function_dominated": bool(triggered),
        "interpretation": ("A regularised conformal score shrinks the "
                           "near-all-class sets, so the LAC score structure "
                           "is a substantial cause." if triggered else
                           "No regularised score in the pre-registered grid "
                           "shrinks the near-all-class sets by the required "
                           "margin; the degeneracy is not removed by changing "
                           "the conformal score on these saved probabilities. "
                           "cov_B is unchanged across all arms by construction."),
    }


def a3_aps() -> dict:
    d = json.loads((REPORTS / "conformal_baseline.json").read_text())
    shift = d["shift_dev"]
    rows = []
    for key, v in shift.items():
        lac = v["scores"]["lac"]["0.1"]
        aps = v["scores"]["aps"]["0.1"]
        rows.append({
            "setting": key,
            "lac_coverage": lac["coverage"], "lac_set_size": lac["mean_set_size"],
            "aps_coverage": aps["coverage"], "aps_set_size": aps["mean_set_size"],
            "aps_coverage_sd": aps["coverage_sd"],
            "delta": round(aps["coverage"] - lac["coverage"], 4),
        })
    alphas = ["0.05", "0.1", "0.15", "0.2"]
    grid = {}
    for a in alphas:
        vals = [(v["scores"]["lac"][a]["coverage"],
                 v["scores"]["aps"][a]["coverage"])
                for v in shift.values()]
        grid[a] = {
            "mean_lac": round(float(np.mean([x[0] for x in vals])), 4),
            "mean_aps": round(float(np.mean([x[1] for x in vals])), 4),
            "n_aps_below_target": sum(x[1] < 0.90 - 1e-9 for x in vals),
            "n_settings": len(vals),
        }
    below = sum(r["aps_coverage"] < 0.90 - 1e-9 for r in rows)
    return {
        "source": "reports/conformal_baseline.json (shift_dev)",
        "note": "These values come from the single-seed shift_dev block of "
                "conformal_baseline.json and are NOT the 5-seed means of "
                "Table tab:coverage; the two must not be compared as if they "
                "were the same statistic. LAC is deterministic here "
                "(coverage_sd = 0), while APS uses a randomised score whose "
                "reported coverage is a mean over resamples with a nonzero "
                "sd. The comparison is within the single-seed block only.",
        "rows": rows, "alpha_grid": grid,
        "n_aps_below_target_at_alpha_010": below,
        "verdict": ("The dev-to-test coverage shortfall is not specific to "
                    "LAC: APS stays below the 0.90 target on "
                    f"{below} of {len(rows)} settings at alpha=0.10."),
    }


def a4_calibration_size() -> dict:
    rows = []
    for corpus, sp, label, pattern in CALIB_ROWS:
        f = EXPS / pattern.format(n=0) / "preds.npz"
        z = np.load(f, allow_pickle=True)
        p = np.asarray(z["prob"], dtype=float)
        y = np.asarray(z["y_true"], dtype=int)
        dp = np.asarray(z["dev_prob"], dtype=float)
        dy = np.asarray(z["dev_y_true"], dtype=int)
        n_full = len(dy)
        cells = []
        rng = np.random.default_rng(SEED)
        for frac in CALIB_FRACTIONS:
            n = max(10, int(round(frac * n_full)))
            covs, ss = [], []
            for _ in range(CALIB_REPEATS):
                sel = rng.choice(n_full, size=n, replace=False)
                r = np.random.default_rng(0)
                sc = cb.score_all(dp[sel], "lac", r)[np.arange(n), dy[sel]]
                q = cb.qhat(sc, ALPHA)
                sets = cb.predict_sets(cb.score_all(p, "lac", r), q)
                covs.append(float(sets[np.arange(len(y)), y].mean()))
                ss.append(float(sets.sum(1).mean()))
            cells.append({
                "fraction": frac, "n_cal": n,
                "coverage_mean": round(float(np.mean(covs)), 4),
                "coverage_sd": round(float(np.std(covs, ddof=1)), 4),
                "set_size_mean": round(float(np.mean(ss)), 4),
            })
        rows.append({"setting": label, "n_dev_full": n_full, "cells": cells})
    return {
        "fractions": CALIB_FRACTIONS,
        "repeats": CALIB_REPEATS,
        "note": "Subsets are drawn without replacement from the existing "
                "question-disjoint dev arrays; no new split of the training "
                "data is created. Coverage is LAC at alpha=0.10 on the "
                "unchanged official test split. At 100% of dev every "
                "resample selects the same calibration set, so that column "
                "reproduces the original quantile and its sd is zero.",
        "rows": rows,
    }


def budget_on(prob, y, idx, budget=BUDGET) -> float:
    sub = prob[idx]
    ts = np.unique(np.concatenate(
        [np.linspace(0.01, 0.99, 99), sub.max(1).round(3)]))
    best = 0.0
    for t in ts:
        sets = sub >= t
        if sets.sum(1).mean() > budget:
            continue
        cov = float(sets[np.arange(len(idx)), y[idx]].mean())
        best = max(best, cov)
    return best


def a5_refold() -> dict:
    out = {}
    for corpus, sp, sp_long, label, _ in SETTINGS:
        sysd = {}
        for s in SYSTEMS:
            f = prob_path(s, corpus, sp, 0)
            z = np.load(f, allow_pickle=True)
            p = np.asarray(z["prob"], dtype=float)
            y = np.asarray(z["y_true"], dtype=int)
            q = np.asarray(z["question"]).astype(str)
            dp = np.asarray(z["dev_prob"], dtype=float)
            dy = np.asarray(z["dev_y_true"], dtype=int)
            rng = np.random.default_rng(0)
            sc = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
            qh = cb.qhat(sc, ALPHA)
            sets = cb.predict_sets(cb.score_all(p, "lac", rng), qh)
            sysd[s] = {
                "p": p, "y": y,
                "covered_cp": sets[np.arange(len(y)), y].astype(float),
            }
        _, inv = np.unique(np.asarray(z["question"]).astype(str),
                           return_inverse=True)
        groups = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
        n = len(y)
        fixed_kept = reselect_kept = 0
        per_fold = []
        for j, g in enumerate(groups):
            mask = np.ones(n, dtype=bool)
            mask[g] = False
            idx = np.flatnonzero(mask)
            cov = {s: float(sysd[s]["covered_cp"][mask].mean()) for s in SYSTEMS}
            # fixed threshold: threshold selected once on the full test set
            bud_fixed = {s: budget_on(sysd[s]["p"], sysd[s]["y"],
                                      np.arange(n)) for s in SYSTEMS}
            # re-selected threshold: budget sweep restricted to this fold
            bud_re = {s: budget_on(sysd[s]["p"], sysd[s]["y"], idx)
                      for s in SYSTEMS}
            top_cov = max(cov, key=cov.get)
            kf = int(top_cov != max(bud_fixed, key=bud_fixed.get))
            kr = int(top_cov != max(bud_re, key=bud_re.get))
            fixed_kept += kf
            reselect_kept += kr
            per_fold.append({"question_index": j,
                             "fixed_reversal": bool(kf),
                             "reselect_reversal": bool(kr)})
        out[label] = {
            "n_questions": len(groups),
            "fixed_threshold_kept": fixed_kept,
            "reselect_threshold_kept": reselect_kept,
            "fixed_rate": round(fixed_kept / len(groups), 4),
            "reselect_rate": round(reselect_kept / len(groups), 4),
            "per_fold": per_fold,
        }
    return {
        "note": "The fixed-threshold arm reuses the threshold sweep on the "
                "full test set, matching reports/reversal_stats.json. The "
                "re-selected arm repeats the sweep inside each fold. Both "
                "arms compare top-1 systems by marginal coverage against "
                "top-1 by budgeted coverage.",
        "settings": out,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    report = {
        "method": {
            "alpha": ALPHA, "budget": BUDGET, "n_bootstrap": N_BOOT,
            "seed": SEED,
            "inputs": "saved preds.npz probability arrays and "
                      "reports/conformal_baseline.json only",
            "compute": "no training, no forward pass, no download, no "
                       "annotation, no new dataset",
        },
        "A1": a1_uncalibrated(rng),
        "A2": a2_raps(),
        "A3": a3_aps(),
        "A4": a4_calibration_size(),
        "A5": a5_refold(),
    }
    out = REPORTS / "content_assurance.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    (REPORTS / "content_assurance.md").write_text(
        render_md(report), encoding="utf-8")
    print(f"wrote {out} and reports/content_assurance.md")
    print('A1 verdict:', report["A1"]["verdict"],
          '| accuracy', report["A1"]["n_accuracy_excludes_zero"],
          '/9 | maxprob', report["A1"]["n_maxprob_excludes_zero"], '/9')
    print('A2 triggered:', report["A2"]["triggered_arms"],
          '| primary |C|:', report["A2"]["arms"]["RAPS_l0.05_k3"]["set_size"],
          'vs baseline', report["A2"]["arms"]["APS_baseline"]["set_size"])
    print('A3:', report["A3"]["verdict"])
    print('A5:', {k: (v["fixed_rate"], v["reselect_rate"])
                  for k, v in report["A5"]["settings"].items()})


def render_md(r: dict) -> str:
    a1, a2, a3, a4, a5 = r["A1"], r["A2"], r["A3"], r["A4"], r["A5"]
    L = ["# 内容层补充分析 A1--A5（后处理，零新实验）", "",
         "全部输入为已保存的 `preds.npz` 概率与既有 `reports/*.json`；"
         f"无训练、无模型前向、无下载、无新标注。bootstrap {N_BOOT} 次，"
         f"seed {SEED}，重抽样单位为题目。", "",
         "## A1 未校准对照量（分离构造性成分）", "",
         "预注册判据：" + a1["rule"], "",
         "| 设定 | 对 (A − B) | Δacc [95% CI] | Δmaxprob [95% CI] | 排除 0 |",
         "|---|---|---|---|---|"]
    for p in a1["pairs"]:
        da, dm = p["delta_accuracy"], p["delta_maxprob"]
        L.append(f"| {p['setting']} | {p['system_a']} − {p['system_b']} "
                 f"| {da['delta']:+.3f} [{da['ci'][0]:+.3f}, {da['ci'][1]:+.3f}] "
                 f"| {dm['delta']:+.3f} [{dm['ci'][0]:+.3f}, {dm['ci'][1]:+.3f}] "
                 f"| acc {'是' if da['excludes_zero'] else '否'} / "
                 f"maxp {'是' if dm['excludes_zero'] else '否'} |")
    L += ["", f"汇总：Δacc 排除 0 **{a1['n_accuracy_excludes_zero']}/9**"
          f"（Holm 后 {a1['n_accuracy_holm_sig']}/9），Δmaxprob 排除 0 "
          f"**{a1['n_maxprob_excludes_zero']}/9**（Holm 后 "
          f"{a1['n_maxprob_holm_sig']}/9）；已校准的边际覆盖差为 0/9。",
          f"判定：**{a1['verdict']}**。", "", a1["caveat"], "",
          "## A2 RAPS 正则化 score 对照（Beetle/UQ 7B）", "",
          "预注册判据：" + a2["rule"], "",
          "| 臂 | λ | k_reg | 覆盖 | \\|C\\| | 全集率 | q̂ | cov_B |",
          "|---|---|---|---|---|---|---|---|"]
    for key, m in a2["arms"].items():
        L.append(f"| {key} | {m['lambda']:g} | {m['k_reg']} | "
                 f"{m['coverage']:.4f} | {m['set_size']:.3f} | "
                 f"{m['all_class']:.3f} | {m['qhat']:.4f} | {m['cov_b']:.3f} |")
    L += ["", f"触发臂：{a2['triggered_arms'] or '无'}。{a2['interpretation']}",
          "", "## A3 LAC 与 APS（α=0.10，dev→test）", "",
          a3["note"], "",
          "| 设定 | LAC 覆盖 | LAC \\|C\\| | APS 覆盖 | APS \\|C\\| | Δ(APS−LAC) |",
          "|---|---|---|---|---|---|"]
    for x in a3["rows"]:
        L.append(f"| {x['setting']} | {x['lac_coverage']:.4f} | "
                 f"{x['lac_set_size']:.3f} | {x['aps_coverage']:.4f} "
                 f"(sd {x['aps_coverage_sd']:.4f}) | {x['aps_set_size']:.3f} "
                 f"| {x['delta']:+.4f} |")
    L += ["", a3["verdict"], "",
          "α 网格（6 设定均值）：", "",
          "| α | LAC 均值 | APS 均值 | APS 低于 0.90 的设定数 |",
          "|---|---|---|---|"]
    for a, v in a3["alpha_grid"].items():
        L.append(f"| {a} | {v['mean_lac']:.4f} | {v['mean_aps']:.4f} | "
                 f"{v['n_aps_below_target']}/{v['n_settings']} |")
    L += ["", "## A4 校准集规模敏感性", "", a4["note"], "",
          "| 设定 | " + " | ".join(f"{f:.0%} dev" for f in a4["fractions"]) + " |",
          "|---|" + "---|" * len(a4["fractions"])]
    for row in a4["rows"]:
        L.append(f"| {row['setting']} | " + " | ".join(
            f"{c['coverage_mean']:.3f}±{c['coverage_sd']:.3f}"
            for c in row["cells"]) + " |")
    L += ["", "## A5 每折重选预算阈值", "", a5["note"], "",
          "| 设定 | 题目数 | 固定阈值保持 | 重选阈值保持 |",
          "|---|---|---|---|"]
    for k, v in a5["settings"].items():
        L.append(f"| {k} | {v['n_questions']} | "
                 f"{v['fixed_threshold_kept']}/{v['n_questions']} "
                 f"({v['fixed_rate']:.3f}) | "
                 f"{v['reselect_threshold_kept']}/{v['n_questions']} "
                 f"({v['reselect_rate']:.3f}) |")
    L += ["", "## 边界", "",
          "- A1 的未校准量与覆盖量在同一批答案上计算，配对 bootstrap 共用题目抽样；"
          "它们是诊断量，不构成新的可靠性保证。",
          "- A2 的 RAPS 实现作用于已保存概率，与重新跑模型得到的 RAPS 分数不等价；"
          "网格全部报告，未择优。",
          "- A3 的 APS 数值来自既有 20-resample 产物，LAC 侧无随机化故 sd=0。",
          "- A4 只重抽现有 dev 数组，不改变 train/dev 的题目隔离定义。",
          "- A5 的每折重选只在剩余题目上扫阈值，样本量小于全 test，属稳定性检查。"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
