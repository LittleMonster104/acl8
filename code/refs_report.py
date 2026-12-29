r"""第二臂判定：题目级"正确要素集"（all_refs, standard==2）是否带来信息增量。

与第一臂同门槛，但**额外把 swap 下降设为硬条件**——第一臂正是死在
"F1 略涨、inc/con 混淆反升"上，不能再放过一个只会提高整体准确率的改动。

三臂统一 max_len=192 / 6 epoch / 同超参：
  none       无上下文基线（复用第一臂同配置 run，属共享对照）
  refs       拼接同题 standard==2 的正确要素表述（目标方法）
  refs_shuf  拼接别题的要素表述，数量/文本类型/标签符完全相同（隔离"题目匹配"）

只有 refs 同时跑赢 none 与 refs_shuf、且 swap 下降，才判 worth_scaling。
pilot 仅 2 seeds，结论只回答"值不值得扩到 5 seeds"，不是论文级显著性。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from context_report import (REPORTS, compare, read_jsonl, summarize,
                            swap_change)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--src", default="context_refs.jsonl")
    args = ap.parse_args()

    # none 臂的目录名与第一臂相同，run_context_pilot.py 会 skip 且不写 jsonl，
    # 因此必须从第一臂的 jsonl 取回同配置的 none 记录。两者同脚本、同 seed、
    # 同 max_len=192 / 6 epoch / 同超参，只是运行批次相隔约一小时；
    # 这一点在报告里如实注明，不声称"同批次重跑"。
    recs = (read_jsonl(REPORTS / "context_pilot.jsonl")
            + read_jsonl(REPORTS / args.src))
    keep = {"none", "refs", "refs_shuf"}
    rows = {}
    for r in recs:
        if r.get("mode") not in keep:
            continue
        rows[(r["mode"], r["seed"])] = r       # 同名取最后一条
    modes = sorted({m for m, _ in rows})
    seeds = sorted({s for _, s in rows})

    stats = {m: {"f1": summarize([rows.get((m, s), {}).get("macro_f1_5")
                                 for s in seeds]),
                 "swap": summarize([rows.get((m, s), {}).get("inc_con_swap_rate")
                                    for s in seeds])}
             for m in modes}
    pairs = []
    for a, b in [("none", "refs"), ("refs_shuf", "refs")]:
        if a in modes and b in modes:
            c = compare(rows, a, b, "ua", args.n_boot)
            if c:
                pairs.append(c)

    p_none = next((p for p in pairs if p["a"] == "none"), None)
    p_shuf = next((p for p in pairs if p["a"] == "refs_shuf"), None)
    none_sd = stats.get("none", {}).get("f1", {}).get("sd") or 0.0
    ready = all(m in modes for m in ("none", "refs", "refs_shuf"))

    sl = stats.get("refs", {}).get("swap", {}).get("per_seed", [])
    sn = stats.get("none", {}).get("swap", {}).get("per_seed", [])
    swap_down = bool(sl and sn and len(sl) == len(sn)
                     and all(a < b for a, b in zip(sl, sn)))

    checks = {
        "all_three_arms_present": ready,
        "refs_beats_none_all_seeds": bool(p_none and p_none["positive_seeds"] == p_none["n_paired"]),
        "refs_beats_shuf_all_seeds": bool(p_shuf and p_shuf["positive_seeds"] == p_shuf["n_paired"]),
        "delta_exceeds_none_noise": bool(p_none and p_none["mean_delta"] > none_sd),
        "answer_level_ci_support_vs_shuf": bool(p_shuf and p_shuf["n_answer_ci_positive"] >= 1),
        "swap_decreases_vs_none": swap_down,
    }
    n_pass = sum(1 for v in checks.values() if v is True)
    if not ready:
        verdict, note = "incomplete", "三臂未跑齐，不能判定。"
    elif n_pass == len(checks):
        verdict = "worth_scaling"
        note = ("题目级正确要素集在公平基线与跨题打乱对照下方向一致地更优，"
                "且 inc/con swap 下降。值得扩到 5 seeds + UQ + 配对 CI 正式检验。")
    else:
        verdict = "no_signal"
        note = ("未同时满足全部门槛：增益可能来自多喂文本、题目记忆或噪声，"
                "或 F1 涨了但 inc/con 混淆没改善。按预设纪律不扩量。")

    lines = [
        "# 第二臂 — 题目级正确要素集 pilot 判定", "",
        f"**判定：`{verdict}`** — {note}", "",
        f"配对 bootstrap {args.n_boot} 次；pilot seeds = {seeds}；"
        "统一 max_len=192 / 6 epoch / bs16 / lr2e-5 / MPS。", "",
        "> `none` 臂复用第一臂同配置 run（同脚本 / 同 seed / 同超参，目录名相同故未重跑），"
        "运行批次相隔约一小时。这是**共享对照**而非同批次重跑，配对检验有效但须如实注明。", "",
        "> **数据来源与官方定义**：`data/public/sra/beetle/all_refs.parquet` 即 "
        "`nkazi/Beetle` 的 `all_reference_answers` 配置（已与 HF 原始 parquet "
        "逐行核对：242 行、id 与 (id, text) 集合完全一致，`cc-by-4.0`）。"
        "数据集卡片定义 `standard` 为参考答案质量三档 **best / good / minimal**，"
        "默认配置只取每题第一条 best；本臂取 `standard==2`（TF-IDF 与 correct "
        "学生答案余弦 0.665 最高，推断为 best 档）。覆盖 UA 36/36、UQ 8/8 题。", "",
        "> ⚠️ **两条固有限制**：① 71 条 best 表述中 **51 条与主 `reference_answer` "
        "完全相同**，每题平均仅 1.69 条，净新增信息有限；② SciEntsBank 无该配置，"
        "即使成功也只在 Beetle 成立，不得包装成通用方法。", "",
        "> ⚠️ 仅 2 seeds，t(1)=12.7，跨 seed CI 极宽；本判定只回答「值不值得扩量」。", "",
        "## 1. 各臂描述统计", "",
        "| 臂 | macro-F1 | inc/con swap |", "|---|---|---|",
    ]
    for m in modes:
        f, s = stats[m]["f1"], stats[m]["swap"]
        sd = f"±{f['sd']:.4f}" if f.get("sd") is not None else ""
        lines.append(f"| {m} | n={f['n']} {f.get('mean', 0):.4f}{sd} "
                     f"({f.get('per_seed', [])}) | {s.get('mean', float('nan')):.4f} "
                     f"({s.get('per_seed', [])}) |")
    lines += ["", "## 2. 逐 seed 配对差", "",
              "| 对照 (b − a) | n | ΔF1 | 95% t-CI | 正 seed | 答案级 CI 为正 | p_Holm |",
              "|---|---|---|---|---|---|---|"]
    for p in pairs:
        ci = p["ci95_seed_t"]
        lines.append(f"| {p['b']} − {p['a']} | {p['n_paired']} | "
                     f"{p['mean_delta']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                     f"{p['positive_seeds']}/{p['n_paired']} | "
                     f"{p['n_answer_ci_positive']}/{p['n_paired']} | "
                     f"{min(p['p_holm']):.3f} |")
    lines += ["", "## 3. 判定检查（6 项全过才扩量）", ""]
    for k, v in checks.items():
        lines.append(f"- `{k}`: {v}")
    lines += ["", f"通过 {n_pass}/{len(checks)} 项；基线 seed 级 sd = {none_sd:.4f}。", "",
              "## 4. 下一动作", "",
              "- `worth_scaling` → 5 seeds + Beetle UQ（检验是否只靠题目记忆）"
              "+ SciEntsBank 对照（需说明其无多参考）+ 正式三重判据。",
              "- `no_signal` → 两臂信息侧路径均失败；把「输入信息也不改 swap」"
              "并入诊断性结论，回到评测协议/负结果定位，不再盲目找正面方法。", ""]

    (REPORTS / "refs_pilot.md").write_text("\n".join(lines), encoding="utf-8")
    (REPORTS / "refs_pilot_verdict.json").write_text(
        json.dumps({"verdict": verdict, "note": note, "checks": checks,
                    "stats": stats, "pairs": pairs}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n".join(lines[:4]))
    print("-> reports/refs_pilot.md")


if __name__ == "__main__":
    main()
