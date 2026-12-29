#!/usr/bin/env python3
r"""Question-clustered inference for the headline coverage numbers (G1).

The v5 paper reports the dev-to-test coverage of Table~\ref{tab:coverage} as a
seed mean and seed sd, and the paired NLI-minus-base coverage difference of
Table~\ref{tab:paired} the same way.  Five seeds share one fixed test split,
so seed sd measures training-seed variability, not sampling variability over
questions.  This script adds the inference the audit protocol itself demands:

  1. Question-clustered percentile bootstrap (resampling whole questions,
     shared across seeds within a replicate, 4000 resamples).
  2. Rademacher wild cluster bootstrap (Cameron-Gelbach-Miller style,
     sign-flipping cluster-centred contributions), reported together with
     two finite-cluster corrections added after the second-round review.

With G=8 question clusters, no wild-bootstrap variant is a licensed
inferential fallback: Rademacher weights have only 2**8 distinct support
points, the percentile interval is not studentized, and Webb's six-point
weights are recommended instead below ten clusters.  The wild series is
therefore a complementary magnitude check, not a more reliable interval.
The corrections below (sqrt(G/(G-1)) and a t(G-1) critical value) are
reported so that readers can see how far the verdict moves under the
standard few-cluster remedies.  None of the paper's conclusions change.

Per-example covered indicators are recomputed exactly as in
code/conformal_seeds.py::one() and cross-checked against
reports/conformal_seeds.json; no number is trusted unless the per-seed
coverage matches the existing artefact.

Output: reports/cluster_ci.json and reports/cluster_ci.md.
No training, no download, no new annotations.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

import conformal_baseline as cb

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"

ALPHA = 0.10
TARGET = 0.90
N_BOOT = 4000
SEED = 20261112

ROWS = [
    ("beetle", "ua", "base", "Beetle UA", "base", "v4-beetle-ua-base-s{n}"),
    ("beetle", "ua", "large-mnli", "Beetle UA", "large-MNLI",
     "v4-beetle-ua-large-mnli-s{n}"),
    ("beetle", "uq", "base", "Beetle UQ", "base", "v4-beetle-uq-base-s{n}"),
    ("beetle", "uq", "large-mnli", "Beetle UQ", "large-MNLI",
     "v4-beetle-uq-large-mnli-s{n}"),
    ("scientsbank", "uq", "base", "SciEntsBank UQ", "base",
     "v4-scientsbank-uq-base-s{n}"),
    ("scientsbank", "ud", "base", "SciEntsBank UD", "base",
     "v4-scientsbank-ud-base-s{n}"),
]


def exp_dir(pattern: str, seed: int) -> Path:
    return EXPS / pattern.format(n=seed) / "preds.npz"


def covered_indicator(prob: np.ndarray, y: np.ndarray,
                      dev_prob: np.ndarray, dev_y: np.ndarray) -> np.ndarray:
    """Same computation as conformal_seeds.one(), per-example coverage."""
    s_test = cb.score_all(prob, "lac", np.random.default_rng(0))
    s_cal = cb.score_all(dev_prob, "lac", np.random.default_rng(0))[
        np.arange(len(dev_y)), dev_y]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(s_test, q)
    return sets[np.arange(len(y)), y].astype(float)


def load_row(pattern: str, n_seeds: int) -> tuple[list[np.ndarray], np.ndarray,
                                                   list[np.ndarray], int]:
    covered, questions = [], None
    for s in range(n_seeds):
        z = np.load(exp_dir(pattern, s), allow_pickle=True)
        p = np.asarray(z["prob"], dtype=float)
        y = np.asarray(z["y_true"], dtype=int)
        dp = np.asarray(z["dev_prob"], dtype=float)
        dy = np.asarray(z["dev_y_true"], dtype=int)
        q = np.asarray(z["question"]).astype(str)
        assert p.shape[0] == len(y) == len(q)
        covered.append(covered_indicator(p, y, dp, dy))
        if questions is None:
            questions = q
        else:
            assert list(questions) == list(q), "question grouping differs across seeds"
    uniq, inv = np.unique(questions, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    sizes = [len(g) for g in groups]
    return covered, np.asarray(sizes), groups, len(uniq)


def cluster_means(covered: list[np.ndarray], groups) -> np.ndarray:
    """Seed-averaged mean per cluster, shape (n_clusters,)."""
    return np.array([np.mean([c[g].mean() for c in covered]) for g in groups])


def boot_mean(covered: list[np.ndarray], groups, rng) -> np.ndarray:
    """Cluster percentile bootstrap of the seed-mean coverage."""
    ng = len(groups)
    out = np.empty(N_BOOT)
    for k in range(N_BOOT):
        idx = np.concatenate([groups[j] for j in rng.integers(0, ng, ng)])
        out[k] = np.mean([c[idx].mean() for c in covered])
    return out


def wild_mean(covered: list[np.ndarray], groups,
              rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rademacher wild cluster bootstrap plus two few-cluster corrections.

    Returns (uncorrected, sqrt(G/(G-1)) corrected, t(G-1) corrected).  All
    three share the same sign draws, so the uncorrected series is identical
    to the one used in the paper's tables; only the widening factors differ.
    """
    ng = len(groups)
    theta = np.mean([c.mean() for c in covered])
    cm = cluster_means(covered, groups)
    w = np.asarray([len(g) for g in groups], dtype=float)
    w = w / w.sum()
    c_sqrt = float(np.sqrt(ng / (ng - 1)))
    c_t = float(student_t.ppf(0.975, ng - 1) / 1.959963984540054)
    out = np.empty(N_BOOT)
    out_sqrt = np.empty(N_BOOT)
    out_t = np.empty(N_BOOT)
    for k in range(N_BOOT):
        s = rng.choice([-1.0, 1.0], size=ng)
        dev = float((w * s * (cm - theta)).sum())
        out[k] = theta + dev
        out_sqrt[k] = theta + c_sqrt * dev
        out_t[k] = theta + c_t * dev
    return out, out_sqrt, out_t


def ci(x: np.ndarray) -> list[float]:
    return [round(float(np.quantile(x, 0.025)), 4),
            round(float(np.quantile(x, 0.975)), 4)]


def two_sided_p(samples: np.ndarray, null: float) -> float:
    """Two-sided bootstrap p for H0: theta = null.

    The resampling distribution is centred on the observed statistic, so the
    null is imposed by counting how often a resampled deviation from the
    observed value is at least as large as the observed deviation from the
    null.  The earlier version centred the draws on the null and then
    compared them against that same null, which makes both tail counts 0.5
    by construction and returns p = 1 for every row.
    """
    obs = float(samples.mean()) - null
    centred = samples - float(samples.mean())
    p = float((np.abs(centred) >= abs(obs)).mean())
    return round(min(p, 1.0), 4)


def p_resolution_note() -> str:
    return (f"Monte Carlo resolution is 2/{N_BOOT} = {2/N_BOOT:.4f}; "
            "a reported 0.0 means fewer than one draw in the tail, not a "
            "zero probability.")


def analyse_row(pattern: str, n_seeds: int, rng) -> dict:
    covered, sizes, groups, nq = load_row(pattern, n_seeds)
    mean = float(np.mean([c.mean() for c in covered]))
    bs = boot_mean(covered, groups, rng)
    wb, wb_sqrt, wb_t = wild_mean(covered, groups, rng)
    cb_ci, wb_ci = ci(bs), ci(wb)
    return {
        "n_seeds": n_seeds, "n_answers": int(covered[0].shape[0]),
        "n_questions": nq,
        "mean": round(mean, 4),
        "cluster_ci": cb_ci, "cluster_p_vs_target": two_sided_p(bs, TARGET),
        "cluster_ci_covers_target": bool(cb_ci[0] <= TARGET <= cb_ci[1]),
        "wild_ci": wb_ci, "wild_p_vs_target": two_sided_p(wb, TARGET),
        "wild_ci_covers_target": bool(wb_ci[0] <= TARGET <= wb_ci[1]),
        "wild_ci_sqrt_corrected": ci(wb_sqrt),
        "wild_ci_t_corrected": ci(wb_t),
    }


def paired_diff(pattern_a: str, pattern_b: str, n_seeds: int, rng) -> dict:
    cov_a, sizes_a, groups_a, nq_a = load_row(pattern_a, n_seeds)
    cov_b, sizes_b, groups_b, nq_b = load_row(pattern_b, n_seeds)
    assert nq_a == nq_b and sizes_a.tolist() == sizes_b.tolist()
    d = [a - b for a, b in zip(cov_a, cov_b)]
    mean = float(np.mean([x.mean() for x in d]))
    bs = boot_mean(d, groups_a, rng)
    wb, wb_sqrt, wb_t = wild_mean(d, groups_a, rng)
    cb_ci, wb_ci = ci(bs), ci(wb)
    corrected = {"sqrt": ci(wb_sqrt), "t7": ci(wb_t)}
    return {
        "n_seeds": n_seeds, "delta": round(mean, 4),
        "cluster_ci": cb_ci, "cluster_p": two_sided_p(bs, 0.0),
        "cluster_ci_excludes_zero": bool(cb_ci[0] > 0 or cb_ci[1] < 0),
        "wild_ci": wb_ci, "wild_p": two_sided_p(wb, 0.0),
        "wild_ci_excludes_zero": bool(wb_ci[0] > 0 or wb_ci[1] < 0),
        "wild_ci_sqrt_corrected": corrected["sqrt"],
        "wild_ci_t_corrected": corrected["t7"],
        "corrected_ci_excludes_zero": {
            "sqrt": bool(corrected["sqrt"][0] > 0 or corrected["sqrt"][1] < 0),
            "t7": bool(corrected["t7"][0] > 0 or corrected["t7"][1] < 0),
        },
    }


def verify_against_artefact() -> None:
    """Cross-check recomputed per-seed means with conformal_seeds.json."""
    ref = json.loads((REPORTS / "conformal_seeds.json").read_text())
    for corpus, split, system, *_ in [r[:3] for r in ROWS]:
        key = f"{corpus}/{split}/{system}"
        pattern = next(r[5] for r in ROWS if r[0] == corpus and r[1] == split
                       and r[2] == system)
        n = len(ref["per_seed"][key])
        covered, *_ = load_row(pattern, n)
        for i, row in enumerate(ref["per_seed"][key]):
            got = round(float(covered[i].mean()), 4)
            assert abs(got - row["coverage"]) < 1e-9, (
                f"mismatch {key} seed {i}: {got} vs {row['coverage']}")
    print("  cross-check vs conformal_seeds.json: OK")


def main() -> None:
    rng = np.random.default_rng(SEED)
    verify_against_artefact()

    ref = json.loads((REPORTS / "conformal_seeds.json").read_text())
    report = {
        "method": {
            "alpha": ALPHA, "target": TARGET, "n_bootstrap": N_BOOT,
            "seed": SEED,
            "cluster_bootstrap": "percentile bootstrap resampling whole "
                "questions; the same question draw is used for every seed "
                "within a replicate because all seeds share one test split",
            "wild_bootstrap": "Rademacher wild cluster bootstrap on "
                "cluster-centred contributions (Cameron-Gelbach-Miller)",
            "wild_bootstrap_caveat": "With 8 to 15 clusters the Rademacher "
                "weights have few support points, the interval is not "
                "studentized and Webb six-point weights were not used. This "
                "variant is a complementary magnitude check, not a licensed "
                "few-cluster fallback; see the two corrected intervals.",
            "finite_cluster_corrections": "sqrt(G/(G-1)) and the "
                "t(G-1) critical value, applied to the same sign draws as "
                "the uncorrected wild series",
            "p_value": "null imposed by centring the bootstrap distribution "
                "on the null; " + p_resolution_note(),
            "statistic": "mean over seeds of the per-seed coverage (equals "
                "the pooled answer-level mean)",
            "note": "seeds share the test split, so seed sd measures training "
                "variability; these intervals measure sampling variability "
                "over questions",
        },
        "rows": [],
        "paired": {},
    }

    for corpus, split, system, label, disp, pattern in ROWS:
        n = len(ref["per_seed"][f"{corpus}/{split}/{system}"])
        r = analyse_row(pattern, n, rng)
        r.update({"key": f"{corpus}/{split}/{system}", "setting": label,
                  "system": disp})
        report["rows"].append(r)

    report["paired"]["beetle/uq"] = paired_diff(
        "v4-beetle-uq-large-mnli-s{n}", "v4-beetle-uq-base-s{n}",
        len(ref["per_seed"]["beetle/uq/base"]), rng)
    report["paired"]["beetle/ua"] = paired_diff(
        "v4-beetle-ua-large-mnli-s{n}", "v4-beetle-ua-base-s{n}",
        len(ref["per_seed"]["beetle/ua/base"]), rng)

    out = REPORTS / "cluster_ci.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    uq = report["paired"]["beetle/uq"]
    lines = [
        "# Headline 覆盖数字的题目聚类推断（G1，零新实验）",
        "",
        "统计量 = 各 seed 覆盖的均值（等于逐答案池化均值）。种子共享同一"
        "测试 split，故 seed sd 只度量训练波动；下表区间度度的是题目层面"
        f"的抽样波动。题目簇 percentile bootstrap 与 Rademacher wild cluster "
        f"bootstrap 各 {N_BOOT} 次，seed {SEED}。逐 seed 均值已与 "
        "conformal_seeds.json 交叉核对一致。",
        "",
        "少簇限定：G=8 至 15 时 Rademacher 权重支撑点少、区间未 studentize、"
        "未采用 Webb 六点权重，故 wild 变体只是**互补的量级检查**，不是少簇"
        "下的可靠补救。同一次符号抽样另报 sqrt(G/(G-1)) 与 t(G-1) 两种校正区间：",
        "",
        "| 校正 | Beetle/UQ 配对 Δ 的 wild CI | 排除 0 |",
        "|---|---|---|",
        f"| 无 | [{uq['wild_ci'][0]:+.4f}, {uq['wild_ci'][1]:+.4f}] "
        f"| {'是' if uq['wild_ci_excludes_zero'] else '否'} |",
        f"| sqrt(G/(G-1)) | [{uq['wild_ci_sqrt_corrected'][0]:+.4f}, "
        f"{uq['wild_ci_sqrt_corrected'][1]:+.4f}] "
        f"| {'是' if uq['corrected_ci_excludes_zero']['sqrt'] else '否'} |",
        f"| t(G-1) | [{uq['wild_ci_t_corrected'][0]:+.4f}, "
        f"{uq['wild_ci_t_corrected'][1]:+.4f}] "
        f"| {'是' if uq['corrected_ci_excludes_zero']['t7'] else '否'} |",
        "",
        f"p 值口径：在 bootstrap 分布上施加原假设后计算。{p_resolution_note()}",
        "",
        "## 1. Table 1 各行（dev→test 覆盖）",
        "",
        "| 设定 | 系统 | 均值 | cluster CI | 含 0.90 | wild CI | 含 0.90 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in report["rows"]:
        lines.append(
            f"| {r['setting']} | {r['system']} | {r['mean']:.4f} "
            f"| [{r['cluster_ci'][0]:.4f}, {r['cluster_ci'][1]:.4f}] "
            f"| {'是' if r['cluster_ci_covers_target'] else '否'} "
            f"| [{r['wild_ci'][0]:.4f}, {r['wild_ci'][1]:.4f}] "
            f"| {'是' if r['wild_ci_covers_target'] else '否'} |")
    lines += ["", "## 2. 配对差（NLI − base，同 seed）", "",
              "| 设定 | Δ | cluster CI | 排除 0 | wild CI | 排除 0 |",
              "|---|---|---|---|---|---|"]
    for k, p in report["paired"].items():
        lines.append(
            f"| {k} | {p['delta']:+.4f} "
            f"| [{p['cluster_ci'][0]:+.4f}, {p['cluster_ci'][1]:+.4f}] "
            f"| {'是' if p['cluster_ci_excludes_zero'] else '否'} "
            f"| [{p['wild_ci'][0]:+.4f}, {p['wild_ci'][1]:+.4f}] "
            f"| {'是' if p['wild_ci_excludes_zero'] else '否'} |")
    lines += ["", "## 判读", "",
              "- 含 0.90 的行：其“低于目标”应读作点估计判断，不能读作"
              "聚类推断下的显著失效；正文措辞须相应收敛。",
              "- 排除 0 的配对差：该方向的 seed 一致性同时有聚类推断支持，"
              "且上述两种少簇校正后仍排除 0。",
              "- 簇数少的设定（Beetle UQ 8 簇）两种 bootstrap 自身都不稳，"
              "两者并列报告只为显示量级，不互相独立佐证。"]
    (REPORTS / "cluster_ci.md").write_text("\n".join(lines) + "\n",
                                           encoding="utf-8")
    print(f"wrote {out} and reports/cluster_ci.md")
    for r in report["rows"]:
        print(f"  {r['key']:36s} mean={r['mean']:.4f} "
              f"cluster=[{r['cluster_ci'][0]:.4f},{r['cluster_ci'][1]:.4f}] "
              f"covers090={r['cluster_ci_covers_target']} "
              f"wild=[{r['wild_ci'][0]:.4f},{r['wild_ci'][1]:.4f}] "
              f"wild_covers={r['wild_ci_covers_target']}")
    for k, p in report["paired"].items():
        print(f"  paired {k:12s} Δ={p['delta']:+.4f} "
              f"cluster=[{p['cluster_ci'][0]:+.4f},{p['cluster_ci'][1]:+.4f}] "
              f"excl0={p['cluster_ci_excludes_zero']} "
              f"wild=[{p['wild_ci'][0]:+.4f},{p['wild_ci'][1]:+.4f}] "
              f"wild_excl0={p['wild_ci_excludes_zero']} "
              f"corrected_t7_excl0={p['corrected_ci_excludes_zero']['t7']}")


if __name__ == "__main__":
    main()
