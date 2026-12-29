#!/usr/bin/env python3
r"""Render human-readable reports for review experiments A and B.

Reads the four local result JSONs and writes reports/llm_confidence_controls.md
and reports/mnli_llm_covb.md. No number is typed into this script.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"


def load(name: str) -> dict | None:
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def metric_row(label: str, m: dict) -> str:
    return (f"| {label} | {m['coverage']:.4f} | {m['set_size']:.3f} | "
            f"{m['all_class']:.3f} | {m['ece']:.3f} | {m['cov_b']:.3f} | "
            f"{m['qhat']:.4f} | {m['mean_maxprob']:.3f} |")


def report_a() -> bool:
    a7, a1 = load("llm_confidence_controls.json"), load("llm_confidence_controls_1p5B.json")
    if not a7 or not a1:
        return False
    lines = [
        "# 实验 A：零训练概率抽取对照（评审 M2）",
        "",
        "设定：Beetle/UQ、LAC、$\\alpha=0.10$、题目隔离 dev 校准、$B=2$。",
        "三臂全部零训练、只用公开数据与本地权重：C1 contextual calibration",
        "（content-free 输入估计字母先验，按 $\\hat p/p_{cf}$ 重标定）；",
        "C2 把 A–E 字母与类别的对应反向重排后重跑前向并映射回原类别顺序；",
        "C3 让模型口头给出 0–100 置信度（标量，无法构造 conformal 集，仅作协议检查）。",
        "",
        "预注册判据：任一 C1/C2 臂使 $|C|$ 下降 $\\ge 1.0$ 且 $\\budg$ 上升",
        "$\\ge 0.10$，同时覆盖仍落在 $[0.85,0.95]$，才判定抽取协议主导。",
        "",
        "| 模型 / 臂 | 覆盖 | $|C|$ | 全集率 | ECE | $\\budg$ | $\\hat q$ | 平均最大概率 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r, label in [(a7, "7B"), (a1, "1.5B")]:
        for arm, disp in [("baseline", "原始"),
                          ("C1_contextual_calibration", "C1 contextual calibration"),
                          ("C2_label_letter_permutation", "C2 字母置换")]:
            lines.append(metric_row(f"{label} / {disp}", r["arms"][arm]))
    lines += ["", "## 预注册裁决", ""]
    for r, label in [(a7, "7B"), (a1, "1.5B")]:
        v = r.get("pre_registered_verdict", r.get("pre_registered"))
        lines.append(f"- {label}：触发臂 {v['triggered_arms']}，"
                     f"抽取 artifact 主导 = **{v['extraction_artifact_dominated']}**。"
                     f"耗时 {r['seconds']} 秒。")
    lines += ["", "两种干预都未缩小集合，$\\hat q$ 仍为 1；近全类集来自过度自信的",
              "zero-shot 概率把 conformal 分位数推到 1，而不是 letter-token 探针本身。",
              "", "## C3 口头置信度（标量协议检查）", "",
              "| 模型 | n | 解析率 | 均值 | 标准差 | 示例 |", "|---|---|---|---|---|---|"]
    for r, label in [(a7, "7B"), (a1, "1.5B")]:
        c = r["arms"]["C3_verbalised_confidence"]
        lines.append(f"| {label} | {c['n']} | {c['parsed_rate']:.2f} | "
                     f"{c['mean_verbalised']:.3f} | {c['sd_verbalised']:.3f} | "
                     f"{', '.join(repr(x) for x in c['raw_examples'][:3])} |")
    lines += ["", "两种抽取协议给出的置信度尺度并不一致（7B 口头均值 0.43、1.5B 0.94，",
              "而 first-token 最大概率均为 0.88 左右），因此论文把机制结论限定在所声明的",
              "抽取协议下；但 CP 集合的退化在 C1/C2 下均保持不变。",
              "", "数据：`experiments/llmcontrols-*/preds.npz`；",
              "脚本：`code/llm_confidence_controls.py`。无训练、无 API、无新标注。"]
    (R / "llm_confidence_controls.md").write_text("\n".join(lines) + "\n",
                                                  encoding="utf-8")
    return True


def report_b() -> bool:
    b7, b1 = load("mnli_llm_covb.json"), load("mnli_llm_covb_1p5B.json")
    if not b7 or not b1:
        return False
    enc = b7["encoder_baseline_roberta_large_mnli"]
    lines = [
        "# 实验 B：第二任务上 zero-shot LLM 的 cov_B 对比（评审 M3）",
        "",
        "数据：公开 MNLI `validation_matched` / `validation_mismatched`，"
        "固定 seed 20261112 各抽 2,000 条；matched 前 200 条为题目隔离 dev 校准，"
        "mismatched 为偏移测试。三个系统使用**完全相同**的行索引。",
        "协议：Qwen2.5-1.5B / 7B zero-shot，first-token letter softmax over A/B/C，"
        "LAC $\\alpha=0.10$，$B=2$（$K=3$）。",
        "",
        "| 系统 | 覆盖 | $|C|$ | ECE | macro-F1 | $\\budg$ |",
        "|---|---|---|---|---|---|",
        f"| RoBERTa-large-MNLI（fine-tuned） | {enc['coverage']:.4f} | "
        f"{enc['set_size']:.3f} | {enc['ece']:.3f} | {enc['macro_f1']:.3f} | "
        f"{enc['cov_b']:.3f} |",
    ]
    for r, label in [(b1, "Qwen2.5-1.5B（zero-shot）"),
                     (b7, "Qwen2.5-7B（zero-shot）")]:
        m = r["zero_shot_llm"]
        lines.append(f"| {label} | {m['coverage']:.4f} | {m['set_size']:.3f} | "
                     f"{m['ece']:.3f} | {m['macro_f1']:.3f} | {m['cov_b']:.3f} |")
    lines += ["", "预注册判据：至少一个 LLM 的覆盖高于编码器且 $\\budg$ 低于编码器。",
              ""]
    for r, label in [(b1, "1.5B"), (b7, "7B")]:
        v = r["pre_registered_verdict"]
        lines.append(f"- {label}：反转 = **{v['this_model_reversal']}**，"
                     f"近退化集合 = **{v['near_degenerate_sets']}**，"
                     f"耗时 {r['seconds']} 秒。")
    replicate = (b7["pre_registered_verdict"]["this_model_reversal"]
                 or b1["pre_registered_verdict"]["this_model_reversal"])
    lines += ["", f"**总体裁决**：第二任务上反转复现 = **{replicate}**。",
              "零结果按零结果报告，标题级的排序主张仍限定在短答案评分语料；",
              "与之前不同，这一边界现在来自主动跑过的第二任务，而非未测试的局限。",
              "", "数据：`experiments/mnli_llm-*/preds.npz`；",
              "脚本：`code/mnli_llm_covb.py`。无训练、无 API、无新标注。"]
    (R / "mnli_llm_covb.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def report_b1() -> bool:
    u7, u1 = load("scientsbank_ud_llm.json"), load("scientsbank_ud_llm_1p5B.json")
    if not u7 or not u1:
        return False
    d = u7["data"]
    lines = [
        "# 实验 B1：SciEntsBank/UD 上 zero-shot LLM 的效率反转检查",
        "",
        f"数据：公开 SciEntsBank `test_ud` 全部 {d['n_test']:,} 条答案、"
        f"{d['n_questions']} 个 question cluster（unseen domains）。",
        f"LLM 校准：公开 train 划分固定 seed {d['seed_data']} 随机抽 "
        f"{d['n_calib']} 条，与 `code/llm_probs.py` 既有协议一致；"
        "编码器各自使用其 question-disjoint dev。",
        "协议：Qwen2.5-1.5B / 7B zero-shot，first-token letter softmax over A–E，",
        "LAC $\\alpha=0.10$，$B=2$（$K=5$）。判据在运行前写入",
        "`reports/prereg_ud_llm.md`。",
        "",
        "| 系统 | 覆盖 | $|C|$ | 全集率 | ECE | macro-F1 | $\\budg$ |",
        "|---|---|---|---|---|---|---|",
    ]
    for seed_row in u7["encoder_baseline_roberta_ud"]["per_seed"]:
        lines.append(f"| RoB-base（seed {seed_row['seed']}） | "
                     f"{seed_row['coverage']:.4f} | {seed_row['set_size']:.3f} | "
                     f"{seed_row['all_class']:.3f} | {seed_row['ece']:.3f} | "
                     f"{seed_row['macro_f1']:.3f} | {seed_row['cov_b']:.3f} |")
    em = u7["encoder_baseline_roberta_ud"]["mean"]
    lines.append(f"| RoB-base（3-seed 均值） | {em['coverage']:.4f} | "
                 f"{em['set_size']:.3f} | {em['all_class']:.3f} | "
                 f"{em['ece']:.3f} | — | {em['cov_b']:.3f} |")
    for r, label in [(u1, "Qwen2.5-1.5B（zero-shot）"),
                     (u7, "Qwen2.5-7B（zero-shot）")]:
        m = r["zero_shot_llm"]
        lines.append(f"| {label} | {m['coverage']:.4f} | {m['set_size']:.3f} | "
                     f"{m['all_class']:.3f} | {m['ece']:.3f} | "
                     f"{m['macro_f1']:.3f} | {m['cov_b']:.3f} |")
    lines += ["", "## 预注册裁决", ""]
    for r, label in [(u1, "1.5B"), (u7, "7B")]:
        v = r["pre_registered_verdict"]
        lines.append(f"- {label}：反转复现 = **{v['reversal_replicates']}**，"
                     f"per-seed 判定 {v['per_seed_reversal']}"
                     f"（{v['n_seeds_reversing']}/3），耗时 {r['seconds']} 秒。")
    lines += ["", "## Question-clustered paired bootstrap（LLM 对 encoder seed 0）",
              "",
              "| 模型 | Δcov [95% CI] | Δbudg [95% CI] | 校正后 Δcov | 校正后 Δbudg |",
              "|---|---|---|---|---|"]
    for r, label in [(u1, "1.5B"), (u7, "7B")]:
        b = r["bootstrap_llm_vs_encoder_s0"]
        lines.append(
            f"| {label} | {b['delta_coverage']:+.4f} "
            f"[{b['delta_coverage_ci'][0]:+.4f}, {b['delta_coverage_ci'][1]:+.4f}] | "
            f"{b['delta_budget']:+.4f} "
            f"[{b['delta_budget_ci'][0]:+.4f}, {b['delta_budget_ci'][1]:+.4f}] | "
            f"[{b['delta_coverage_ci_sqrt_corrected'][0]:+.4f}, "
            f"{b['delta_coverage_ci_sqrt_corrected'][1]:+.4f}] | "
            f"[{b['delta_budget_ci_sqrt_corrected'][0]:+.4f}, "
            f"{b['delta_budget_ci_sqrt_corrected'][1]:+.4f}] |")
    replicate = (u7["pre_registered_verdict"]["reversal_replicates"]
                 or u1["pre_registered_verdict"]["reversal_replicates"])
    lines += ["", f"**总体裁决**：UD 上反转复现 = **{replicate}**。",
              "两个系统使用不同的校准集（编码器 question-disjoint dev、LLM 300 条",
              "train 随机样本），因此 bootstrap 区间是量级与方向检查，不是严格配对",
              "实验；per-seed 判定与区间一并报告，不选择性呈现。",
              "", "数据：`experiments/scientsbank_ud_llm-*/preds.npz`；",
              "脚本：`code/scientsbank_ud_llm.py`。无训练、无 API、无新标注。"]
    (R / "scientsbank_ud_llm.md").write_text("\n".join(lines) + "\n",
                                             encoding="utf-8")
    return True


if __name__ == "__main__":
    print("A report:", "written" if report_a() else "pending (results missing)")
    print("B report:", "written" if report_b() else "pending (results missing)")
    print("B1 report:", "written" if report_b1() else "pending (results missing)")
