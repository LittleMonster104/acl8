#!/usr/bin/env python3
"""离线审计：题目级聚类结构对 NLP 评测不确定性的影响（零训练）。

研究动机（新 RQ 的可行性判据）
--------------------------------
公开 SRA 基准的测试集由「少量题目 × 每题目几十条学生答案」构成。
所有既有工作（包括本项目 v1–v4）都把每条答案当作独立观测做
答案级 bootstrap / 报答案级 macro-F1。若同题答案高度相关，
答案级置信区间会系统性偏窄，方法间「显著改进」可能是假的。

本脚本只用已经落盘的 experiments/v4-*/preds.npz（含 y_true / pred /
prob / question），不启动任何训练，产出：

  1. 单系统 macro-F1 的三种 95% CI：iid 答案级、题目聚类、以及设计效应 DEFF；
  2. 配对比较（large-mnli − base 等）的两种 CI：答案级配对、题目聚类配对；
  3. 两种噪声源的量级：run 级（5 seeds）sd vs 题目聚类 bootstrap sd；
  4. 各协议下的最小可检测效应 MDE（α=0.05, power=0.8, 双侧）；
  5. 一份 Markdown 报告 + 机器可读 JSON，供下一步决定研究问题。

注意：少簇（Beetle/UQ 仅 8 题）时普通 cluster bootstrap 本身也会失真，
这是本审计要暴露的事实之一，不是要隐藏的 bug；报告里会显式标注。

用法：
  python3 code/eval_design_pilot.py --n-boot 2000
  python3 code/eval_design_pilot.py --n-boot 200 --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
LABELS = list(range(5))

# 只取统一口径、MPS、5-seed 主表 run；CPU 复核单独保留不混入
SETTINGS = [
    ("beetle", "ua", "base"),
    ("beetle", "ua", "large"),
    ("beetle", "ua", "large-mnli"),
    ("beetle", "ua", "scibert"),
    ("beetle", "uq", "base"),
    ("beetle", "uq", "large"),
    ("beetle", "uq", "large-mnli"),
    ("beetle", "uq", "scibert"),
    ("scientsbank", "uq", "base"),
    ("scientsbank", "ud", "base"),
]
PAIRS = [
    ("beetle", "ua", "base", "large-mnli"),
    ("beetle", "uq", "base", "large-mnli"),
    ("beetle", "ua", "base", "scibert"),
    ("beetle", "uq", "base", "scibert"),
]

Z_ALPHA = 1.959963984540054   # 双侧 α=0.05
Z_BETA = 0.8416212335729143   # power=0.8


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0))


def load_run(name: str) -> dict | None:
    f = EXPS / name / "preds.npz"
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=False)
    if "question" not in d:
        return None
    return {
        "y": d["y_true"].astype(int),
        "p": d["pred"].astype(int),
        "q": d["question"],
        "prob": d["prob"],
    }


def cluster_groups(q: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(q, return_inverse=True)
    return [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]


def boot_ci_iid(y, p, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = macro_f1(y[idx], p[idx])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)),
            float(vals.std(ddof=1)))


def boot_ci_cluster(y, p, groups, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    k = len(groups)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, k, k)
        idx = np.concatenate([groups[j] for j in pick])
        vals[b] = macro_f1(y[idx], p[idx])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)),
            float(vals.std(ddof=1)))


def paired_ci(y, pa, pb, groups, mode: str, n_boot: int, seed: int):
    """同一重采样索引作用于两系统，返回 delta 的 CI / sd / 逐次值。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    k = len(groups)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        if mode == "iid":
            idx = rng.integers(0, n, n)
        else:
            pick = rng.integers(0, k, k)
            idx = np.concatenate([groups[j] for j in pick])
        vals[b] = macro_f1(y[idx], pb[idx]) - macro_f1(y[idx], pa[idx])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)),
            float(vals.std(ddof=1)), float(vals.mean()), vals)


def mde(se: float, n_units: float) -> float:
    """双侧 α=0.05 / power=0.8 下，给定每单位标准误可检测的最小效应。"""
    if se <= 0 or n_units <= 0:
        return float("nan")
    return (Z_ALPHA + Z_BETA) * se * math.sqrt(2.0 / n_units)


def discover() -> dict:
    """返回 (corpus, split_short, system) -> {seed: run_name}。"""
    out: dict = defaultdict(dict)
    pat = re.compile(r"^v4-(beetle|scientsbank)-(ua|uq|ud)-(.+)-s(\d)$")
    for d in EXPS.glob("v4-*"):
        m = pat.match(d.name)
        if not m or not (d / "preds.npz").exists():
            continue
        corpus, split, system, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        out[(corpus, split, system)][seed] = d.name
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        args.n_boot = min(args.n_boot, 200)

    found = discover()
    REPORTS.mkdir(exist_ok=True) if not REPORTS.exists() else None
    out: dict = {
        "n_boot": args.n_boot,
        "note": "离线审计，零训练；仅使用已落盘 preds.npz",
        "systems": {}, "pairs": {}, "coverage": {},
    }

    # ---- 1. 单系统：iid CI vs 聚类 CI ----
    rows = []
    for corpus, split, system in SETTINGS:
        seeds = found.get((corpus, split, system), {})
        if not seeds:
            continue
        s0 = min(seeds)
        r = load_run(seeds[s0])
        if r is None:
            continue
        groups = cluster_groups(r["q"])
        point = macro_f1(r["y"], r["p"])
        lo_i, hi_i, _ = boot_ci_iid(r["y"], r["p"], args.n_boot, s0)
        lo_c, hi_c, sd_c = boot_ci_cluster(r["y"], r["p"], groups, args.n_boot, s0)
        w_i, w_c = hi_i - lo_i, hi_c - lo_c
        deff = (w_c / w_i) ** 2 if w_i > 0 else float("nan")
        n, k = len(r["y"]), len(groups)
        rec = {
            "setting": f"{corpus}/{split}", "system": system, "seed": s0,
            "n_answers": n, "n_questions": k, "mean_cluster": round(n / k, 1),
            "point_f1": round(point, 4),
            "iid_ci": [round(lo_i, 4), round(hi_i, 4)], "iid_width": round(w_i, 4),
            "cluster_ci": [round(lo_c, 4), round(hi_c, 4)], "cluster_width": round(w_c, 4),
            "width_ratio": round(w_c / w_i, 3) if w_i > 0 else None,
            "design_effect": round(deff, 3) if deff == deff else None,
            "n_effective": round(n / deff, 1) if deff == deff and deff > 0 else None,
            "cluster_sd": round(sd_c, 4),
            "run_level_sd": None, "n_seeds": len(seeds),
        }
        # run 级噪声：同一设定 5 seeds 的 macro-F1 sd
        f1s = []
        for s in sorted(seeds):
            rr = load_run(seeds[s])
            if rr is not None:
                f1s.append(macro_f1(rr["y"], rr["p"]))
        if len(f1s) >= 2:
            rec["run_level_sd"] = round(float(np.std(f1s, ddof=1)), 4)
            rec["seed_f1"] = [round(x, 4) for x in f1s]
        out["systems"][f"{corpus}/{split}/{system}"] = rec
        rows.append(rec)

    # ---- 2. 配对比较：答案级 vs 题目聚类 ----
    pair_rows = []
    for corpus, split, a, b in PAIRS:
        sa, sb = found.get((corpus, split, a), {}), found.get((corpus, split, b), {})
        common = sorted(set(sa) & set(sb))
        if not common:
            continue
        per_seed = []
        for s in common:
            ra, rb = load_run(sa[s]), load_run(sb[s])
            if ra is None or rb is None:
                continue
            if not np.array_equal(ra["y"], rb["y"]):
                continue
            groups = cluster_groups(ra["q"])
            lo_i, hi_i, sd_i, mean_i, vals_i = paired_ci(
                ra["y"], ra["p"], rb["p"], groups, "iid", args.n_boot, 1000 + s)
            lo_c, hi_c, sd_c, mean_c, vals_c = paired_ci(
                ra["y"], ra["p"], rb["p"], groups, "cluster", args.n_boot, 2000 + s)
            per_seed.append({
                "seed": s,
                "point_delta": round(macro_f1(ra["y"], rb["p"]) - macro_f1(ra["y"], ra["p"]), 4),
                "iid_ci": [round(lo_i, 4), round(hi_i, 4)],
                "cluster_ci": [round(lo_c, 4), round(hi_c, 4)],
                "iid_sd": round(sd_i, 4), "cluster_sd": round(sd_c, 4),
                "iid_significant": bool(lo_i > 0 or hi_i < 0),
                "cluster_significant": bool(lo_c > 0 or hi_c < 0),
            })
        if not per_seed:
            continue
        # 跨 seed 的 t 型离散（run 级）+ 两种数据级 SD 的均值
        ds = np.array([x["point_delta"] for x in per_seed])
        sd_i_mean = float(np.mean([x["iid_sd"] for x in per_seed]))
        sd_c_mean = float(np.mean([x["cluster_sd"] for x in per_seed]))
        rec = {
            "setting": f"{corpus}/{split}", "comparison": f"{b} − {a}",
            "n_paired_seeds": len(per_seed),
            "mean_delta": round(float(ds.mean()), 4),
            "seed_level_sd": round(float(ds.std(ddof=1)), 4) if len(ds) > 1 else None,
            "iid_sd_mean": round(sd_i_mean, 4), "cluster_sd_mean": round(sd_c_mean, 4),
            "sd_ratio": round(sd_c_mean / sd_i_mean, 3) if sd_i_mean > 0 else None,
            "n_significant_iid": sum(x["iid_significant"] for x in per_seed),
            "n_significant_cluster": sum(x["cluster_significant"] for x in per_seed),
            "n_flips": sum(x["iid_significant"] and not x["cluster_significant"]
                           for x in per_seed),
            # MDE：把每个 seed 视作一个独立重复
            "mde_seed_only": round(mde(float(ds.std(ddof=1)) if len(ds) > 1 else sd_i_mean,
                                       len(ds)), 4),
            "mde_iid": round(mde(sd_i_mean, len(ds)), 4),
            "mde_cluster": round(mde(sd_c_mean, len(ds)), 4),
            "per_seed": per_seed,
        }
        out["pairs"][f"{corpus}/{split}/{b}-{a}"] = rec
        pair_rows.append(rec)

    # ---- 3. 汇总判据 ----
    sys_rows = [r for r in rows if r["width_ratio"]]
    out["summary"] = {
        "n_settings": len(rows), "n_pairs": len(pair_rows),
        "median_width_ratio": round(float(np.median([r["width_ratio"] for r in sys_rows])), 3)
        if sys_rows else None,
        "median_design_effect": round(float(np.median([r["design_effect"] for r in sys_rows])), 3)
        if sys_rows else None,
        "median_n_questions": float(np.median([r["n_questions"] for r in rows])) if rows else None,
        "median_sd_ratio": round(float(np.median([r["sd_ratio"] for r in pair_rows if r["sd_ratio"]])), 3)
        if pair_rows else None,
        "total_significant_iid": sum(r["n_significant_iid"] for r in pair_rows),
        "total_significant_cluster": sum(r["n_significant_cluster"] for r in pair_rows),
        "total_flips": sum(r["n_flips"] for r in pair_rows),
    }

    (REPORTS / "eval_design_pilot.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 4. Markdown ----
    L = ["# 评测设计可行性审计（离线、零训练）", "",
         f"bootstrap {args.n_boot} 次；数据源 `experiments/v4-*/preds.npz`；"
         "CI 为百分位 95% 区间。", "",
         "## 1. 单系统：答案级 CI 被低估多少", "",
         "| 设定 | 系统 | 答案数 | 题目数 | F1 | 答案级 CI 宽 | 题目聚类 CI 宽 | 宽度比 | DEFF | 有效样本量 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['setting']} | {r['system']} | {r['n_answers']} | {r['n_questions']} | "
                 f"{r['point_f1']:.4f} | {r['iid_width']:.4f} | {r['cluster_width']:.4f} | "
                 f"{r['width_ratio'] if r['width_ratio'] is not None else '--'} | "
                 f"{r['design_effect'] if r['design_effect'] is not None else '--'} | "
                 f"{r['n_effective'] if r['n_effective'] is not None else '--'} |")
    L += ["", "> DEFF = (聚类CI宽 / 答案级CI宽)²，即 Kish 设计效应的经验估计；"
          "有效样本量 = 答案数 / DEFF。", "",
          "## 2. 两类噪声的量级", "",
          "| 设定 | 系统 | seed 级 sd (5 runs) | 题目聚类 bootstrap sd | 题目数 |",
          "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['setting']} | {r['system']} | "
                 f"{r['run_level_sd'] if r['run_level_sd'] is not None else '--'} | "
                 f"{r['cluster_sd']:.4f} | {r['n_questions']} |")
    L += ["", "## 3. 配对比较：答案级显著 vs 题目聚类显著", "",
          "| 设定 | 比较 | 配对 seeds | 平均 ΔF1 | 答案级 CI 显著数 | 聚类 CI 显著数 | 翻转数 | SD 比 | MDE(seed) | MDE(聚类) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in pair_rows:
        L.append(f"| {r['setting']} | {r['comparison']} | {r['n_paired_seeds']} | "
                 f"{r['mean_delta']:+.4f} | {r['n_significant_iid']} | "
                 f"{r['n_significant_cluster']} | {r['n_flips']} | {r['sd_ratio']} | "
                 f"{r['mde_seed_only']:.4f} | {r['mde_cluster']:.4f} |")
    s = out["summary"]
    L += ["", "## 4. 汇总", "",
          f"- 设定数 {s['n_settings']}，配对组数 {s['n_pairs']}；"
          f"题目数中位数 **{s['median_n_questions']}**。",
          f"- CI 宽度比中位数 **{s['median_width_ratio']}×**，"
          f"设计效应中位数 **{s['median_design_effect']}**。",
          f"- 答案级配对 CI 判「显著」**{s['total_significant_iid']}** 次，"
          f"题目聚类 CI 只判 **{s['total_significant_cluster']}** 次，"
          f"**{s['total_flips']} 次翻转**。", "",
          "## 5. 限制（必须如实保留）", "",
          "- 普通 cluster bootstrap 在簇数很少时（Beetle/UQ 仅 8 题）自身会失真，"
          "正式方法需用 wild cluster bootstrap 或层次模型；本审计只用于量级判断。",
          "- 全部数字来自单一族模型（RoBERTa 系）与两个 SRA 语料，"
          "泛化到其它 NLP 基准需用公开 MNLI（同 premise 多 hypothesis）等外部验证。",
          "- 本脚本不改变任何既有实验结论，只度量「结论的不确定性被低估了多少」。", ""]
    (REPORTS / "eval_design_pilot.md").write_text("\n".join(L), encoding="utf-8")

    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
    print(f"\n-> {REPORTS / 'eval_design_pilot.md'}")
    print(f"-> {REPORTS / 'eval_design_pilot.json'}")


if __name__ == "__main__":
    main()
