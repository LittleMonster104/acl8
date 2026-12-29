#!/usr/bin/env python3
"""跨 5 seeds 复核 R1 的两个核心发现（零训练、仅用已落盘概率）。

复核对象
--------
F1 题目级语义偏移会让 dev 校准的 conformal 覆盖跌破名义目标；
F2 更强的 NLI 主干退化更严重，且系统性更过度自信（ECE 更高）。

纪律：v3 的 +4.3 假增益就是 2-seed MPS 噪声造出来的。这里必须
给出每个 seed 的数字、均值±sd、以及「方向在多少 seed 上一致」。

产出 reports/conformal_seeds.md / .json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

import conformal_baseline as cb  # noqa: E402

CORPORA = [("beetle", "ua"), ("beetle", "uq"),
           ("scientsbank", "uq"), ("scientsbank", "ud")]
SYSTEMS = ["base", "large-mnli"]
ALPHA = 0.10
TARGET = 0.90


def one(prob, y, dev_prob, dev_y, alpha=ALPHA):
    s_test = cb.score_all(prob, "lac", np.random.default_rng(0))
    s_cal = cb.score_all(dev_prob, "lac", np.random.default_rng(0))[
        np.arange(len(dev_y)), dev_y]
    q = cb.qhat(s_cal, alpha)
    sets = cb.predict_sets(s_test, q)
    return cb.evaluate(sets, y), cb.ece(prob, y)


def main():
    found = cb.discover()
    out = {"alpha": ALPHA, "target": TARGET, "per_seed": {}, "summary": {}}
    for corpus, split in CORPORA:
        for sysname in SYSTEMS:
            seeds = found.get((corpus, split, sysname), {})
            rows = []
            for s in sorted(seeds):
                d = cb.load(seeds[s])
                if d is None or d["dev_prob"] is None:
                    continue
                ev, cal = one(d["prob"], d["y"], d["dev_prob"], d["dev_y"])
                rows.append({"seed": s, "coverage": ev["coverage"],
                             "set_size": ev["mean_set_size"],
                             "singleton": ev["singleton_rate"],
                             "ece": cal["ece"], "accuracy": cal["accuracy"],
                             "mean_conf": cal["mean_conf"],
                             "overconf_gap": cal["maxprob_gap"]})
            if not rows:
                continue
            key = f"{corpus}/{split}/{sysname}"
            out["per_seed"][key] = rows
            agg = {}
            for m in ["coverage", "set_size", "singleton", "ece", "accuracy",
                      "mean_conf", "overconf_gap"]:
                v = np.array([r[m] for r in rows], dtype=float)
                agg[m] = {"mean": round(float(v.mean()), 4),
                          "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
                          "n": len(v)}
            agg["coverage_gap"] = round(TARGET - agg["coverage"]["mean"], 4)
            agg["n_seeds_below_target"] = sum(r["coverage"] < TARGET for r in rows)
            out["summary"][key] = agg

    # 配对：large-mnli − base（同 seed）在偏移设定上的覆盖差与 ECE 差
    paired = {}
    for corpus, split in CORPORA:
        a = out["per_seed"].get(f"{corpus}/{split}/base", [])
        b = out["per_seed"].get(f"{corpus}/{split}/large-mnli", [])
        da = {r["seed"]: r for r in a}
        db = {r["seed"]: r for r in b}
        common = sorted(set(da) & set(db))
        if not common:
            continue
        dcov = np.array([db[s]["coverage"] - da[s]["coverage"] for s in common])
        dece = np.array([db[s]["ece"] - da[s]["ece"] for s in common])
        paired[f"{corpus}/{split}"] = {
            "n_paired": len(common),
            "delta_coverage": round(float(dcov.mean()), 4),
            "delta_coverage_sd": round(float(dcov.std(ddof=1)), 4) if len(dcov) > 1 else None,
            "n_seeds_nli_worse": int((dcov < 0).sum()),
            "delta_ece": round(float(dece.mean()), 4),
            "n_seeds_nli_more_overconfident": int((dece > 0).sum()),
        }
    out["paired"] = paired
    (REPORTS / "conformal_seeds.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# R1 核心发现的跨 seed 复核（零训练）", "",
         f"dev 校准 → test，LAC，α={ALPHA}，目标覆盖 {TARGET}；"
         "每个 cell 给全部 seed 的逐值。", "",
         "| 设定 | 系统 | n seeds | 覆盖 均值±sd | 低于目标 seed 数 | ECE 均值±sd | 过度自信 gap | 单元素率 |",
         "|---|---|---|---|---|---|---|---|"]
    for key, a in out["summary"].items():
        L.append(f"| {key} | | {a['coverage']['n']} | "
                 f"{a['coverage']['mean']:.4f}±{a['coverage']['sd'] if a['coverage']['sd'] is not None else '--'} | "
                 f"{a['n_seeds_below_target']}/{a['coverage']['n']} | "
                 f"{a['ece']['mean']:.4f}±{a['ece']['sd'] if a['ece']['sd'] is not None else '--'} | "
                 f"{a['overconf_gap']['mean']:+.4f} | {a['singleton']['mean']:.3f} |")
    L += ["", "## 逐 seed 覆盖（检查是否有崩坏 seed）", "",
          "| 设定 | 系统 | seeds 的覆盖值 |", "|---|---|---|"]
    for key, rows in out["per_seed"].items():
        L.append(f"| {key} | | {[r['coverage'] for r in rows]} |")
    L += ["", "## 配对：NLI 主干 − base（同 seed）", "",
          "| 设定 | 配对 seeds | Δ覆盖 | NLI 更差的 seed 数 | ΔECE | NLI 更过度自信的 seed 数 |",
          "|---|---|---|---|---|---|"]
    for key, p in paired.items():
        L.append(f"| {key} | {p['n_paired']} | {p['delta_coverage']:+.4f} | "
                 f"{p['n_seeds_nli_worse']}/{p['n_paired']} | {p['delta_ece']:+.4f} | "
                 f"{p['n_seeds_nli_more_overconfident']}/{p['n_paired']} |")
    L += ["", "## 判定", ""]
    shifted = [k for k in out["summary"] if "/uq/" in k or "/ud/" in k]
    below = sum(1 for k in shifted if out["summary"][k]["coverage"]["mean"] < TARGET)
    L += [f"- 偏移设定 {len(shifted)} 个，覆盖均值低于目标的有 **{below}** 个。",
          "- 若 F1/F2 在多数 seed 上方向一致，则不是单 seed 噪声；"
          "否则必须降级为观察，不得写进 Abstract。", ""]
    (REPORTS / "conformal_seeds.md").write_text("\n".join(L), encoding="utf-8")

    print("=== 跨 seed 汇总 ===")
    for key, a in out["summary"].items():
        print(f"  {key:34s} cov={a['coverage']['mean']:.4f}±{a['coverage']['sd']} "
              f"below={a['n_seeds_below_target']}/{a['coverage']['n']} "
              f"ece={a['ece']['mean']:.4f}")
    print("=== 配对 (NLI − base) ===")
    for key, p in paired.items():
        print(f"  {key:24s} dcov={p['delta_coverage']:+.4f} "
              f"worse={p['n_seeds_nli_worse']}/{p['n_paired']} "
              f"dece={p['delta_ece']:+.4f} "
              f"more_overconf={p['n_seeds_nli_more_overconfident']}/{p['n_paired']}")
    print(f"\n-> {REPORTS / 'conformal_seeds.md'}")


if __name__ == "__main__":
    main()
