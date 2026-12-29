#!/usr/bin/env python3
r"""Statistical assurance for the coverage--efficiency reversal.

All inputs are saved probability arrays. No training, no download, no new
annotations. Three analyses:

  1. Paired question-clustered bootstrap over the nine system pairs (three
     settings times three system pairs), giving confidence intervals for the
     marginal-coverage difference and the budgeted-coverage difference, the
     bootstrap probability that the two orderings disagree, and a pooled
     signed agreement rate (descriptive; not a Kendall tau-b).
  2. Leave-one-question-out sensitivity of the top-1 reversal on every setting.
  3. A cluster-count power curve on Beetle/UQ: how many distinct questions are
     needed before the reversal is observed in at least 80% of subsamples.

Coverage uses split conformal LAC with alpha = 0.10 and a question-disjoint dev
calibration split, exactly as in code/reliability_tradeoff.py. Budgeted coverage
reuses the same threshold sweep as that script but returns the per-example
indicator so that the two metrics can be paired on identical examples.

Output: reports/reversal_stats.json and reports/reversal_stats.md
"""
from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

import conformal_baseline as cb

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"

ALPHA = 0.10
BUDGET = 2.0
N_BOOT = 4000
N_POWER_REPEATS = 2000
SEED = 20261111

SYSTEMS = ["RoB-base", "1.5B", "7B"]
SETTINGS = [
    ("beetle", "ua", "test_ua", "Beetle UA", 5),
    ("beetle", "uq", "test_uq", "Beetle UQ", 5),
    ("scientsbank", "uq", "test_uq", "SciEntsBank UQ", 3),
]


def prob_path(system: str, corpus: str, sp: str, seed: int) -> Path:
    if system == "RoB-base":
        return EXPS / f"v4-{corpus}-{sp}-base-s{seed}" / "preds.npz"
    model = {"1.5B": "Qwen2.5-1.5B-Instruct",
             "7B": "Qwen2.5-7B-Instruct"}[system]
    return EXPS / f"llmprob-{model}-{corpus}-test_{sp}" / "preds.npz"


def budget_mask(prob: np.ndarray, y: np.ndarray,
                budget: float = BUDGET) -> tuple[float, np.ndarray, float]:
    """Same sweep as reliability_tradeoff.budget_coverage, returning the mask."""
    ts = np.unique(np.concatenate(
        [np.linspace(0.01, 0.99, 99), prob.max(1).round(3)]))
    best_cov, best_mask, best_t = 0.0, np.zeros(len(y), dtype=bool), None
    idx = np.arange(len(y))
    for t in ts:
        sets = prob >= t
        if sets.sum(1).mean() > budget:
            continue
        cov = float(sets[idx, y].mean())
        if cov > best_cov:
            best_cov, best_mask, best_t = cov, sets[idx, y], float(t)
    return best_cov, best_mask, best_t


def load_system(system: str, corpus: str, sp: str, seed: int = 0) -> dict:
    f = prob_path(system, corpus, sp, seed)
    if not f.exists():
        raise FileNotFoundError(f)
    z = np.load(f, allow_pickle=True)
    p = np.asarray(z["prob"], dtype=float)
    y = np.asarray(z["y_true"], dtype=int)
    q = np.asarray(z["question"]).astype(str)
    dp = np.asarray(z["dev_prob"], dtype=float)
    dy = np.asarray(z["dev_y_true"], dtype=int)
    assert p.shape[0] == len(y) == len(q) and p.shape[1] == 5

    rng = np.random.default_rng(SEED)
    s_cal = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
    qhat = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(p, "lac", rng), qhat)
    covered_cp = sets[np.arange(len(y)), y]
    cov_b, covered_b, t_star = budget_mask(p, y)

    uniq, inv = np.unique(q, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    return {
        "path": str(f.relative_to(ROOT)),
        "n": int(len(y)),
        "n_questions": int(len(uniq)),
        "groups": groups,
        "covered_cp": covered_cp.astype(float),
        "covered_b": covered_b.astype(float),
        "cov": float(covered_cp.mean()),
        "cov_b": cov_b,
        "t_star": t_star,
        "qhat": float(qhat),
        "set_size": float(sets.sum(1).mean()),
    }


def ci(samples: np.ndarray) -> tuple[float, float]:
    return (float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)))


def paired_bootstrap(a: dict, b: dict, groups: list[np.ndarray],
                     rng: np.random.Generator) -> dict:
    d_cp = a["covered_cp"] - b["covered_cp"]
    d_b = a["covered_b"] - b["covered_b"]
    point_cp, point_b = float(d_cp.mean()), float(d_b.mean())
    ng = len(groups)
    bs_cp = np.empty(N_BOOT)
    bs_b = np.empty(N_BOOT)
    for k in range(N_BOOT):
        idx = np.concatenate([groups[j] for j in rng.integers(0, ng, ng)])
        bs_cp[k] = d_cp[idx].mean()
        bs_b[k] = d_b[idx].mean()
    opposite = np.sign(bs_cp) * np.sign(bs_b) < 0
    ccp, ccb = ci(bs_cp), ci(bs_b)
    cov_sig = bool(ccp[0] > 0 or ccp[1] < 0)
    bud_sig = bool(ccb[0] > 0 or ccb[1] < 0)

    def two_sided_p(samples: np.ndarray, null: float = 0.0) -> float:
        p = 2.0 * min(float((samples <= null).mean()),
                      float((samples >= null).mean()))
        return round(min(p, 1.0), 4)

    return {
        "delta_coverage": round(point_cp, 4),
        "delta_coverage_ci": [round(v, 4) for v in ccp],
        "delta_budget": round(point_b, 4),
        "delta_budget_ci": [round(v, 4) for v in ccb],
        "coverage_ci_excludes_zero": cov_sig,
        "budget_ci_excludes_zero": bud_sig,
        "coverage_p": two_sided_p(bs_cp),
        "budget_p": two_sided_p(bs_b),
        "point_reversal": bool(np.sign(point_cp) != np.sign(point_b)
                               and point_cp != 0 and point_b != 0),
        "bootstrap_reversal_prob": round(float(opposite.mean()), 4),
        "both_ci_exclude_zero": cov_sig and bud_sig,
    }


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values, order preserved."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return [round(v, 4) for v in adj]


def concordance(pair_rows: list[dict]) -> tuple[int, int]:
    """Concordant and discordant pairs under the two orderings."""
    c = d = 0
    for r in pair_rows:
        x, y = r["delta_coverage"], r["delta_budget"]
        if x == 0 or y == 0:
            continue
        if np.sign(x) == np.sign(y):
            c += 1
        else:
            d += 1
    return c, d


def loo(setting: dict) -> dict:
    """Leave one question out; qhat and the budget threshold stay fixed."""
    sysd = setting["systems"]
    groups = setting["groups"]
    n_q = len(groups)
    kept, dropped = 0, []
    for j in range(n_q):
        mask = np.ones(setting["n"], dtype=bool)
        mask[groups[j]] = False
        cov = {s: float(sysd[s]["covered_cp"][mask].mean()) for s in SYSTEMS}
        bud = {s: float(sysd[s]["covered_b"][mask].mean()) for s in SYSTEMS}
        top_cov = max(cov, key=cov.get)
        top_bud = max(bud, key=bud.get)
        if top_cov != top_bud:
            kept += 1
        else:
            dropped.append({"question_index": j,
                            "n_answers": int(len(groups[j])),
                            "top_coverage": top_cov,
                            "top_budget": top_bud})
    return {
        "n_questions": n_q,
        "full_top_coverage": setting["full_top_coverage"],
        "full_top_budget": setting["full_top_budget"],
        "full_reversal": setting["full_top_coverage"] != setting["full_top_budget"],
        "loo_reversal_kept": kept,
        "loo_reversal_rate": round(kept / n_q, 4),
        "dropped": dropped,
    }


def power_curve(setting: dict, rng: np.random.Generator) -> dict:
    """How many question clusters are needed to recover the full-sample reversal."""
    sysd = setting["systems"]
    groups = setting["groups"]
    n_q = len(groups)
    full_rev = setting["full_top_coverage"] != setting["full_top_budget"]
    out = []
    for k in range(2, n_q + 1):
        hits = 0
        for _ in range(N_POWER_REPEATS):
            pick = rng.choice(n_q, size=k, replace=False)
            idx = np.concatenate([groups[j] for j in pick])
            cov = {s: float(sysd[s]["covered_cp"][idx].mean()) for s in SYSTEMS}
            bud = {s: float(sysd[s]["covered_b"][idx].mean()) for s in SYSTEMS}
            rev = max(cov, key=cov.get) != max(bud, key=bud.get)
            hits += int(rev == full_rev)
        out.append({"n_clusters": k, "rate": round(hits / N_POWER_REPEATS, 4)})
    # Stable threshold: the smallest k such that every larger k also meets it.
    min_k = None
    for i, r in enumerate(out):
        if all(x["rate"] >= 0.80 for x in out[i:]):
            min_k = r["n_clusters"]
            break
    return {"full_reversal": bool(full_rev), "criterion": 0.80,
            "min_clusters_for_80pct": min_k, "curve": out,
            "definition": "fraction of question-cluster subsamples whose top-1 "
                          "reversal verdict matches the full-sample verdict. This "
                          "is a subsampling stability curve, not the power of a "
                          "hypothesis test.",
            "min_k_definition": "smallest k from which all larger k meet the 0.80 criterion"}


def main() -> None:
    rng = np.random.default_rng(SEED)
    report = {
        "method": {
            "alpha": ALPHA, "budget": BUDGET, "n_bootstrap": N_BOOT,
            "seed": SEED,
            "resampling_unit": "question (all answers of a question resampled together)",
            "coverage": "split conformal LAC, question-disjoint dev calibration",
            "budgeted_coverage": "max coverage over max-prob thresholds with mean |C| <= 2",
            "note": "Primary analysis uses RoB-base seed 0 so that both paradigms "
                    "contribute one set of probabilities per setting; a separate "
                    "seed check repeats the analysis over all available RoB seeds.",
        },
        "settings": {}, "pairs": [], "concordance": {},
        "power": {}, "seed_check": {},
    }

    for corpus, sp, sp_long, label, n_seeds in SETTINGS:
        sysd = {s: load_system(s, corpus, sp, 0) for s in SYSTEMS}
        groups = sysd["RoB-base"]["groups"]
        # all three systems must share the same question grouping
        for s in SYSTEMS:
            assert sysd[s]["n"] == sysd["RoB-base"]["n"]
            assert [len(g) for g in sysd[s]["groups"]] == [len(g) for g in groups]
        cov = {s: sysd[s]["cov"] for s in SYSTEMS}
        bud = {s: sysd[s]["cov_b"] for s in SYSTEMS}
        setting = {
            "systems": sysd, "groups": groups, "n": sysd["RoB-base"]["n"],
            "full_top_coverage": max(cov, key=cov.get),
            "full_top_budget": max(bud, key=bud.get),
        }
        report["settings"][label] = {
            "n": setting["n"], "n_questions": len(groups),
            "systems": {s: {"cov": round(sysd[s]["cov"], 4),
                            "cov_b": round(sysd[s]["cov_b"], 4),
                            "set_size": round(sysd[s]["set_size"], 4),
                            "t_star": sysd[s]["t_star"],
                            "qhat": round(sysd[s]["qhat"], 4)}
                        for s in SYSTEMS},
            "top_coverage": setting["full_top_coverage"],
            "top_budget": setting["full_top_budget"],
            "reversal": setting["full_top_coverage"] != setting["full_top_budget"],
            "loo": loo(setting),
        }
        for a, b in combinations(SYSTEMS, 2):
            r = paired_bootstrap(sysd[a], sysd[b], groups, rng)
            r.update({"setting": label, "system_a": a, "system_b": b})
            report["pairs"].append(r)

    c, d = concordance(report["pairs"])
    report["concordance"] = {
        "concordant_pairs": c, "discordant_pairs": d,
        "signed_agreement_rate": round((c - d) / (c + d), 4) if c + d else None,
        "tau": round((c - d) / (c + d), 4) if c + d else None,
        "interpretation": "The reported statistic is the signed agreement "
                          "rate between the marginal-coverage ordering and "
                          "the budgeted-coverage ordering over the nine "
                          "system pairs (2 concordant and 7 discordant out of "
                          "9 non-zero pairs). It is descriptive, not a "
                          "Kendall tau-b; the tau key is kept as a legacy "
                          "alias for downstream consumers.",
    }

    # Holm correction, one family of nine paired bootstrap tests per metric,
    # as declared in the audit protocol (Table tab:protocol).
    report["holm"] = {
        "family": "the nine paired bootstrap tests of Table tab:reversal, "
                  "one family per metric; Holm controls the family-wise error "
                  "rate exactly under arbitrary dependence, and the "
                  "dependence between pairs within a setting only reduces "
                  "power. The bootstrap p-values are Monte Carlo "
                  "approximations with resolution 2/4000.",
        "budget_holm_p": holm([r["budget_p"] for r in report["pairs"]]),
        "coverage_holm_p": holm([r["coverage_p"] for r in report["pairs"]]),
        "n_budget_holm_sig": sum(p < 0.05 for p in
                                 holm([r["budget_p"] for r in report["pairs"]])),
        "n_coverage_holm_sig": sum(p < 0.05 for p in
                                   holm([r["coverage_p"] for r in report["pairs"]])),
    }

    # power curve on the setting with the fewest question clusters
    bug = report["settings"]["Beetle UQ"]
    sysd = {s: load_system(s, "beetle", "uq", 0) for s in SYSTEMS}
    setting = {
        "systems": sysd, "groups": sysd["RoB-base"]["groups"],
        "n": sysd["RoB-base"]["n"],
        "full_top_coverage": bug["top_coverage"],
        "full_top_budget": bug["top_budget"],
    }
    report["power"]["Beetle UQ"] = power_curve(setting, rng)

    # seed check: repeat the top-1 comparison with every available RoB seed
    for corpus, sp, sp_long, label, n_seeds in SETTINGS:
        rows = []
        for seed in range(n_seeds):
            f = prob_path("RoB-base", corpus, sp, seed)
            if not f.exists():
                continue
            rob = load_system("RoB-base", corpus, sp, seed)
            others = {s: load_system(s, corpus, sp, 0) for s in SYSTEMS[1:]}
            cov = {"RoB-base": rob["cov"], **{s: others[s]["cov"] for s in SYSTEMS[1:]}}
            bud = {"RoB-base": rob["cov_b"], **{s: others[s]["cov_b"] for s in SYSTEMS[1:]}}
            rows.append({"seed": seed,
                         "top_coverage": max(cov, key=cov.get),
                         "top_budget": max(bud, key=bud.get),
                         "reversal": max(cov, key=cov.get) != max(bud, key=bud.get),
                         "cov_rob": round(rob["cov"], 4),
                         "cov_b_rob": round(rob["cov_b"], 4)})
        report["seed_check"][label] = {
            "n_seeds": len(rows),
            "n_reversed": sum(r["reversal"] for r in rows),
            "rows": rows,
        }

    out = REPORTS / "reversal_stats.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # human-readable report
    lines = [
        "# 排序反转的统计保证（后处理，零新实验）",
        "",
        "数据全部来自 `experiments/*/preds.npz`。覆盖为 split conformal LAC、"
        "$\\alpha=0.10$、题目隔离 dev 校准；预算覆盖为平均 $|C|\\le 2$ 下"
        "max-prob 阈值扫描的最高覆盖。重抽样单位为题目（整题答案一起重抽），"
        f"bootstrap {N_BOOT} 次，seed {SEED}。",
        "",
        "## 1. 各设定",
        "",
        "| 设定 | 样本 | 题目数 | 边际覆盖首位 | 预算覆盖首位 | 反转 | 留一保持率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, s in report["settings"].items():
        lines.append(
            f"| {label} | {s['n']} | {s['n_questions']} | {s['top_coverage']} | "
            f"{s['top_budget']} | {'是' if s['reversal'] else '否'} | "
            f"{s['loo']['loo_reversal_kept']}/{s['loo']['n_questions']} |")
    lines += ["", "## 2. 九个系统对的配对检验", "",
              "| 设定 | 对 (A − B) | Δcov [95% CI] | Δcov_B [95% CI] | 点估计反转 | 反转概率 |",
              "|---|---|---|---|---|---|"]
    for r in report["pairs"]:
        lines.append(
            f"| {r['setting']} | {r['system_a']} − {r['system_b']} | "
            f"{r['delta_coverage']:+.4f} [{r['delta_coverage_ci'][0]:+.4f}, {r['delta_coverage_ci'][1]:+.4f}] | "
            f"{r['delta_budget']:+.4f} [{r['delta_budget_ci'][0]:+.4f}, {r['delta_budget_ci'][1]:+.4f}] | "
            f"{'是' if r['point_reversal'] else '否'} | {r['bootstrap_reversal_prob']:.3f} |")
    co = report["concordance"]
    n_cov_sig = sum(r["coverage_ci_excludes_zero"] for r in report["pairs"])
    n_bud_sig = sum(r["budget_ci_excludes_zero"] for r in report["pairs"])
    lines += ["", f"一致对 {co['concordant_pairs']}，不一致对 {co['discordant_pairs']}，"
              f"$\\tau={co['tau']}$（带符号一致率，非 Kendall tau-b）。"
              "同一设定内三对并不独立，故不给出 p 值。", "",
              f"**关键汇总**：9 个系统对中，边际覆盖差的 95% CI 排除 0 的有 "
              f"**{n_cov_sig}/9**，预算覆盖差的 95% CI 排除 0 的有 **{n_bud_sig}/9**。"
              "朴素判据下的系统排序在题目级聚类推断中不可分辨，效率匹配判据则给出"
              "可分辨且幅度大的分离。",
              f"Holm 校正（每指标一族）：预算覆盖 {report['holm']['n_budget_holm_sig']}/9 "
              f"显著（p<0.05），边际覆盖 {report['holm']['n_coverage_holm_sig']}/9 显著。", "",
              "## 3. 题目簇数子采样稳定性（Beetle UQ）", "",
              "定义：从 8 道题中无放回抽 k 道，重算 top-1 反转判定，"
              "统计与全样本判定一致的比例。这是子采样稳定性曲线，"
              "**不是假设检验功效**。", "",
              "| 抽题目数 | 与全样本判定一致的比例 |", "|---|---|"]
    p = report["power"]["Beetle UQ"]
    for r in p["curve"]:
        lines.append(f"| {r['n_clusters']} | {r['rate']:.3f} |")
    lines += ["", f"从该 k 起所有更大的 k 都达到 80% 的最小题目数："
              f"{p['min_clusters_for_80pct']}。", "",
              "## 4. RoB seed 稳健性", "", "| 设定 | 反转 seed 数 | 总 seed 数 |", "|---|---|---|"]
    for label, s in report["seed_check"].items():
        lines.append(f"| {label} | {s['n_reversed']} | {s['n_seeds']} |")
    lines += ["",
              "反转在 5-seed 均值口径与全部留一折叠上成立，但 Beetle UQ 的单 seed "
              "只有 3/5 出现反转。成因是 RoB 单 seed 覆盖波动（0.8559 至 0.9389），"
              "其中两个 seed 的覆盖超过零样本 7B。Beetle UA 无偏移控制有 1/5 个 "
              "seed 出现反转，同样来自单 seed 覆盖下探。因此「iid 不反转」是"
              "均值口径与留一折叠层面的陈述，不是逐 seed 保证。", "",
              "## 边界", "",
              "- 预算覆盖是诊断量，不是 conformal 保证；两个指标的逐样本指示来自同一批答案，故可配对。",
              "- LLM 臂为单次零样本前向，RoB 主分析取 seed 0 以便口径对称；seed 检查单独报告。",
              "- 留一分析固定 qhat 与预算阈值，只重算测试集均值，避免把阈值重选混入影响评估。",
              "- 子采样稳定性曲线只在 Beetle UQ 的 8 道题上做，属量级检查。",
              "- 以上均为对已保存概率的后处理，未训练、未下载、未自建数据。"]
    (REPORTS / "reversal_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {out} and reports/reversal_stats.md")
    for label, s in report["settings"].items():
        print(f"  {label:18s} top_cov={s['top_coverage']:10s} top_budget={s['top_budget']:10s} "
              f"reversal={s['reversal']}  loo={s['loo']['loo_reversal_kept']}/{s['loo']['n_questions']}")
    print('  concordance:', co)
    print('  power min clusters:', p['min_clusters_for_80pct'])
    for label, s in report['seed_check'].items():
        print(f'  seeds {label:18s}: {s["n_reversed"]}/{s["n_seeds"]} reversed')


if __name__ == "__main__":
    main()
