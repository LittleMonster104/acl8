#!/usr/bin/env python3
"""W3 诊断：边际覆盖与集合效率的反转（coverage--efficiency reversal）。

背景
  w3_scales_report.py 判 `not_monotonic`：Qwen-7B zero-shot 在题目级偏移下的
  dev 校准覆盖（0.8974）反而高于微调 RoBERTa-base（0.8869）。
  本脚本核查该"覆盖达标"是否由无信息的巨大预测集买来，并给出统一口径的
  三规模对照 + 固定集合预算下的覆盖。

统一口径
  - LAC score、qhat、evaluate、ece 全部复用 conformal_baseline.py；
  - RoBERTa 取 conformal_seeds.json 的 5-seed 均值（微调、dev 校准）；
  - LLM 取 llmprob-*/preds.npz 的单次前向（zero-shot、公开 train 抽 300 条校准）；
  - macro-F1：RoBERTa 取 v4_numbers.json（5-seed），LLM 当场计算。

不改动任何既有实验产物；不翻转 w3_scales.md 的 `not_monotonic` 判定
（那是按写死门槛得出的），本文件是独立补充诊断。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import conformal_baseline as cb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
ALPHA = 0.10
SCALES = ["roberta-base", "Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct"]
SETTINGS = [("beetle", "test_ua"), ("beetle", "test_uq"),
            ("scientsbank", "test_uq")]
SHORT = {"roberta-base": "RoB-base",
         "Qwen2.5-1.5B-Instruct": "Qwen-1.5B",
         "Qwen2.5-7B-Instruct": "Qwen-7B"}


def llm_rows() -> dict:
    out = {}
    for d in sorted(EXPS.glob("llmprob-*")):
        if d.name.endswith("-smoke") or not (d / "preds.npz").exists():
            continue
        for sc in SCALES[1:]:
            if sc not in d.name:
                continue
            tail = d.name.split(sc + "-", 1)[-1]
            corpus, split = tail.rsplit("-", 1)
            z = np.load(d / "preds.npz", allow_pickle=False)
            p, y = z["prob"].astype(float), z["y_true"].astype(int)
            dp, dy = z["dev_prob"].astype(float), z["dev_y_true"].astype(int)
            rng = np.random.default_rng(0)
            s_cal = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
            q = cb.qhat(s_cal, ALPHA)
            score = cb.score_all(p, "lac", rng)
            sets = cb.predict_sets(score, q)
            ev = cb.evaluate(sets, y)
            sizes = sets.sum(1)
            out[(sc, corpus, split)] = {
                "coverage": round(float(ev["coverage"]), 4),
                "set_size": round(float(ev["mean_set_size"]), 3),
                "singleton": round(float(ev["singleton_rate"]), 4),
                "full5": round(float((sizes == 5).mean()), 4),
                "ece": round(float(cb.ece(p, y)["ece"]), 4),
                "accuracy": round(float((p.argmax(1) == y).mean()), 4),
                "macro_f1": round(float(f1_score(
                    y, p.argmax(1), labels=list(range(5)),
                    average="macro", zero_division=0)), 4),
                "n": int(len(y)), "n_calib": int(len(dy)),
                "qhat": round(float(q), 4),
                "budget_cov": round(float(budget_coverage(p, y, 2.0)), 4),
            }
            break
    return out


def budget_coverage(prob: np.ndarray, y: np.ndarray, budget: float) -> float:
    """固定平均集合大小预算下能达到的最高覆盖。

    扫描 max-prob 型阈值 t，集合 = {k: p_k >= t}；在 mean |C| <= budget 的
    阈值中取覆盖最大者。这不是 CP，只是效率可比性诊断。
    """
    ts = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99),
                                   prob.max(1).round(3)]))
    best = 0.0
    for t in ts:
        sets = prob >= t
        if sets.sum(1).mean() > budget:
            continue
        cov = sets[np.arange(len(y)), y].mean()
        best = max(best, float(cov))
    return best


def roberta_rows() -> dict:
    seeds = json.loads((REPORTS / "conformal_seeds.json").read_text())
    v4 = json.loads((REPORTS / "v4_numbers.json").read_text())
    label2key = {
        "Beetle / UA": ("beetle", "test_ua"),
        "Beetle / UQ": ("beetle", "test_uq"),
        "SciEntsBank / UA": ("scientsbank", "test_ua"),
        "SciEntsBank / UQ": ("scientsbank", "test_uq"),
        "SciEntsBank / UD": ("scientsbank", "test_ud"),
    }
    f1_map = {label2key[label]: v["base"]["f1"]["mean"]
              for label, v in v4["settings"].items() if label in label2key}
    out = {}
    for key, a in seeds["summary"].items():
        parts = key.split("/")
        if len(parts) != 3 or parts[2] != "base":
            continue
        corpus, sp = parts[0], {"ua": "test_ua", "uq": "test_uq",
                               "ud": "test_ud"}[parts[1]]
        # 5 seeds 的 preds.npz 用于固定预算覆盖（逐 seed 后取均值）
        bc = []
        for s in range(5):
            f = EXPS / f"v4-{corpus}-{parts[1]}-base-s{s}" / "preds.npz"
            if f.exists():
                z = np.load(f, allow_pickle=False)
                bc.append(budget_coverage(z["prob"].astype(float),
                                          z["y_true"].astype(int), 2.0))
        out[(SCALES[0], corpus, sp)] = {
            "coverage": round(a["coverage"]["mean"], 4),
            "set_size": round(a["set_size"]["mean"], 3),
            "singleton": round(a["singleton"]["mean"], 4),
            "full5": None,                      # 5-seed 汇总未存，标 --
            "ece": round(a["ece"]["mean"], 4),
            "accuracy": round(a["accuracy"]["mean"], 4),
            "macro_f1": round(f1_map.get((corpus, sp), float("nan")), 4)
            if (corpus, sp) in f1_map else None,
            "n": a["coverage"]["n"],
            "budget_cov": round(float(np.mean(bc)), 4) if bc else None,
        }
    return out


def main() -> None:
    rows = {**roberta_rows(), **llm_rows()}
    # 判定：覆盖排序与效率调整后排序是否反转
    rev = {}
    for corpus, split in SETTINGS:
        present = [(sc, rows[(sc, corpus, split)]) for sc in SCALES
                   if (sc, corpus, split) in rows]
        if len(present) < 2:
            continue
        by_cov = max(present, key=lambda z: z[1]["coverage"])[0]
        by_budget = max(present, key=lambda z: z[1]["budget_cov"] or 0)[0]
        llm_bigger = all(rows[(sc, corpus, split)]["set_size"] >
                         rows[(SCALES[0], corpus, split)]["set_size"]
                         for sc in SCALES[1:] if (sc, corpus, split) in rows)
        rev[f"{corpus}/{split}"] = {
            "best_by_coverage": by_cov, "best_by_budget_coverage": by_budget,
            "reversal": by_cov != by_budget,
            "llm_sets_larger": llm_bigger,
            "roberta_set_size": rows[(SCALES[0], corpus, split)]["set_size"],
            "coverage_range": [min(v["coverage"] for _, v in present),
                               max(v["coverage"] for _, v in present)],
        }
    out = {"alpha": ALPHA, "budget": 2.0, "rows": {
        f"{c}/{s}|{sc}": v for (sc, c, s), v in rows.items()},
        "reversal": rev,
        "verdict": "coverage_efficiency_reversal" if any(
            r["reversal"] for r in rev.values()) else "no_reversal"}
    (REPORTS / "reliability_tradeoff.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W3 补充诊断：边际覆盖与集合效率的反转", "",
         f"α={ALPHA}，LAC，dev/源分布校准 → test；固定预算 = 平均集合大小 ≤ 2.0（5 类）。",
         "", "**这是独立于 `w3_scales.md` 的补充诊断，不翻转其 `not_monotonic` 判定。**",
         "", "| 设定 | 规模 | macro-F1 | 覆盖 | 集合大小 | 单元素率 | 全类集合 | ECE | 预算内覆盖 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for corpus, split in SETTINGS:
        for sc in SCALES:
            if (sc, corpus, split) not in rows:
                continue
            v = rows[(sc, corpus, split)]
            f1 = f"{v['macro_f1']:.4f}" if v["macro_f1"] is not None else "--"
            full5 = f"{v['full5']:.3f}" if v["full5"] is not None else "--"
            bc = f"{v['budget_cov']:.4f}" if v["budget_cov"] is not None else "--"
            L.append(f"| {corpus}/{split} | {SHORT[sc]} | {f1} | "
                     f"{v['coverage']:.4f} | {v['set_size']:.3f} | "
                     f"{v['singleton']:.4f} | {full5} | {v['ece']:.4f} | {bc} |")
    L += ["", "## 排序反转", ""]
    for k, r in rev.items():
        L.append(f"- **{k}**：按覆盖最优 = `{r['best_by_coverage']}`；"
                 f"按固定预算覆盖最优 = `{r['best_by_budget_coverage']}`；"
                 f"反转 = **{r['reversal']}**；LLM 集合更大 = {r['llm_sets_larger']}；"
                 f"RoBERTa 集合大小 {r['roberta_set_size']:.3f}；"
                 f"覆盖极差 {r['coverage_range'][0]:.4f}–{r['coverage_range'][1]:.4f}。")
    L += ["", "## 读法（写进论文时不得越界）", "",
          "1. LLM 为 **zero-shot**，未在任何 SRA 数据上训练，F1 显著低于微调 RoBERTa；"
          "两者能力不在同一起跑线，本表不用于比较模型优劣。",
          "2. CP 各自在源分布上校准，覆盖数字可比较；但 LLM 的 q̂≈1，预测集接近全类，"
          "**覆盖达标是平凡保证**，不表示置信度可用（ECE 0.43–0.59 亦印证）。",
          "3. 因此「越强/越大 → 部署覆盖越差」**不能**宣称推广到 LLM 规模；"
          "`w3_scales.md` 的 `not_monotonic` 判定维持不变。",
          "4. 可写进论文的结论是**指标层面**的：只报告边际覆盖会把最不具信息量的"
          "系统评为最可靠；覆盖必须与集合效率（及校准）成对报告。", ""]
    (REPORTS / "reliability_tradeoff.md").write_text("\n".join(L), encoding="utf-8")

    if not TABLES.exists():
        TABLES.mkdir(parents=True)
    t = ["\\begin{table}[t]", "  \\centering", "  \\small",
         "  \\begin{tabular}{llrrrrrr}", "    \\toprule",
         "    Setting & System & macro-F1 & Cov. & $|C|$ & Single. & ECE & "
         "Cov.@$|C|\\!\\le\\!2$ \\\\", "    \\midrule"]
    for corpus, split in SETTINGS:
        for sc in SCALES:
            if (sc, corpus, split) not in rows:
                continue
            v = rows[(sc, corpus, split)]
            f1 = f"{v['macro_f1']:.3f}" if v["macro_f1"] is not None else "--"
            bc = f"{v['budget_cov']:.3f}" if v["budget_cov"] is not None else "--"
            t.append(f"    {corpus}/{split[-2:]} & {SHORT[sc]} & {f1} & "
                     f"{v['coverage']:.3f} & {v['set_size']:.2f} & "
                     f"{v['singleton']:.3f} & {v['ece']:.3f} & {bc} \\\\")
    t += ["    \\bottomrule", "  \\end{tabular}",
          "  \\caption{Marginal coverage alone ranks zero-shot LLMs as reliable "
          "on unseen questions, but their prediction sets are near-degenerate "
          "($|C|\\approx 4$ of 5 labels). Under a fixed set-size budget ($\\le 2$) "
          "the ranking reverses. LLM systems are zero-shot and RoBERTa is "
          "fine-tuned; this table is a measurement diagnostic, not a model "
          "comparison.}", "  \\label{tab:tradeoff}", "\\end{table}", ""]
    (TABLES / "v5_tradeoff.tex").write_text("\n".join(t), encoding="utf-8")

    print(f"verdict: {out['verdict']}")
    for k, r in rev.items():
        print(f"  {k:24s} best_by_cov={r['best_by_coverage']:26s} "
              f"best_by_budget={r['best_by_budget_coverage']:26s} "
              f"reversal={r['reversal']}")
    print(f"-> {REPORTS/'reliability_tradeoff.md'}")
    print(f"-> {TABLES/'v5_tradeoff.tex'}")


if __name__ == "__main__":
    main()
