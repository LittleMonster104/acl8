#!/usr/bin/env python3
"""W2 换臂 A：Mondrian / class-conditional conformal，修复条件覆盖失效。

动机
----
`conformal_baseline.py` 发现：边际覆盖达标（0.90）时，`contradictory` 类的
条件覆盖只有 **0.804**、最差题目 0.50 —— 边际数字掩盖了子群失效。
UTAC（`utac_pilot.py`）试图修复题目级偏移，两臂均判 no_effect；
本脚本改做**有理论保证的条件覆盖**：Mondrian conformal 按类别分层各算 q̂，
给出 P(y ∈ C(x) | y=k) ≥ 1−α 的类条件保证。

臂
  standard          单一 q̂
  class_conditional 按校准集真实标签分 5 组各算 q̂（Mondrian，有保证）
  pred_conditional  按校准集预测标签分组（无保证，实用对照）
  random_groups     随机分 5 组（零信息对照，隔离「只要分组就行」）
  question_naive    按预测类别但只取 top-2 组（简化对照，可略）

判据（写死，不放宽）
  c1  con 类覆盖 ≥ standard + 0.02
  c2  最差类覆盖 ≥ standard + 0.02
  c3  平均集合大小增幅 < 30%
  c4  con/inc 平均覆盖优于 random_groups
  c5  多数 seed 方向一致（≥ n_seeds−1）

用法：python3 code/mondrian_pilot.py [--n-random 20] [--self-test]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
import conformal_baseline as cb  # noqa: E402

ALPHA = 0.10
SYSTEMS = ["base", "large-mnli"]
SETTINGS = [("beetle", "ua"), ("beetle", "uq"),
            ("scientsbank", "uq"), ("scientsbank", "ud")]
FOCUS = [1, 2]  # contradictory / incomplete


def q_by_group(s_cal: np.ndarray, groups: np.ndarray, alpha: float) -> np.ndarray:
    """返回长度 K 的 q 向量：每个候选类别用自己组的分位数。"""
    qs = np.empty(cb.K)
    for k in range(cb.K):
        sub = s_cal[groups == k]
        qs[k] = cb.qhat(sub, alpha) if len(sub) else float(s_cal.max())
    return qs


def sets_with_q(s_test: np.ndarray, qs: np.ndarray) -> np.ndarray:
    return s_test <= qs[None, :]


def class_cov(sets: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for k in range(cb.K):
        sel = y == k
        if sel.sum() >= 5:
            out[k] = round(float(sets[np.flatnonzero(sel), k].mean()), 4)
    return out


def one(d: dict, n_random: int, rng: np.random.Generator) -> dict:
    p, y = d["prob"], d["y"]
    pcal, ycal = d["dev_prob"], d["dev_y"]
    s_cal = cb.score_all(pcal, "lac", rng)[np.arange(len(ycal)), ycal]
    s_test = cb.score_all(p, "lac", rng)
    pred_cal = pcal.argmax(1)

    def pack(name, qs):
        sets = sets_with_q(s_test, qs)
        ev = cb.evaluate(sets, y)
        cc = class_cov(sets, y)
        return {"name": name, "coverage": ev["coverage"],
                "size": ev["mean_set_size"], "singleton": ev["singleton_rate"],
                "class_cov": cc,
                "min_class_cov": round(min(cc.values()), 4) if cc else None,
                "focus_cov": round(float(np.mean([cc[k] for k in FOCUS if k in cc])), 4)
                if any(k in cc for k in FOCUS) else None}

    q_std = cb.qhat(s_cal, ALPHA)
    out = {"standard": pack("standard", np.full(cb.K, q_std))}
    out["class_conditional"] = pack("class_conditional", q_by_group(s_cal, ycal, ALPHA))
    out["pred_conditional"] = pack("pred_conditional", q_by_group(s_cal, pred_cal, ALPHA))

    rnd = []
    for _ in range(n_random):
        g = rng.integers(0, cb.K, len(ycal))
        qs = q_by_group(s_cal, g, ALPHA)
        sets = sets_with_q(s_test, qs)
        cc = class_cov(sets, y)
        rnd.append({"size": cb.evaluate(sets, y)["mean_set_size"],
                    "focus_cov": float(np.mean([cc[k] for k in FOCUS if k in cc]))
                    if any(k in cc for k in FOCUS) else None,
                    "min_class_cov": min(cc.values()) if cc else None})
    out["random_groups"] = {
        "size": round(float(np.mean([r["size"] for r in rnd])), 4),
        "focus_cov": round(float(np.nanmean([r["focus_cov"] for r in rnd
                                             if r["focus_cov"] is not None])), 4),
        "min_class_cov": round(float(np.nanmean([r["min_class_cov"] for r in rnd
                                                 if r["min_class_cov"] is not None])), 4),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        args.n_random = 5
    rng = np.random.default_rng(20261109)
    found = cb.discover()
    out = {"alpha": ALPHA, "per_seed": {}, "summary": {}, "verdict": {}}

    for corpus, split in SETTINGS:
        for sysname in SYSTEMS:
            seeds = found.get((corpus, split, sysname), {})
            if not seeds:
                continue
            rows = []
            for s in sorted(seeds):
                d = cb.load(seeds[s])
                if d is None or d["dev_prob"] is None:
                    continue
                r = one(d, args.n_random, rng)
                r["seed"] = s
                rows.append(r)
            if not rows:
                continue
            key = f"{corpus}/{split}/{sysname}"
            out["per_seed"][key] = rows

            agg = {}
            for arm in ["standard", "class_conditional", "pred_conditional"]:
                agg[arm] = {
                    "coverage": round(float(np.mean([r[arm]["coverage"] for r in rows])), 4),
                    "size": round(float(np.mean([r[arm]["size"] for r in rows])), 4),
                    "con_cov": round(float(np.mean([r[arm]["class_cov"].get(1, float('nan'))
                                                    for r in rows])), 4),
                    "inc_cov": round(float(np.mean([r[arm]["class_cov"].get(2, float('nan'))
                                                    for r in rows])), 4),
                    "focus_cov": round(float(np.nanmean([r[arm]["focus_cov"] for r in rows])), 4),
                    "min_class_cov": round(float(np.nanmean([r[arm]["min_class_cov"]
                                                             for r in rows])), 4),
                }
            agg["random_groups"] = {
                "size": round(float(np.mean([r["random_groups"]["size"] for r in rows])), 4),
                "focus_cov": round(float(np.mean([r["random_groups"]["focus_cov"]
                                                  for r in rows])), 4),
            }
            agg["n_seeds"] = len(rows)
            agg["size_increase_pct"] = round(100 * (
                agg["class_conditional"]["size"] / agg["standard"]["size"] - 1), 2)
            agg["n_con_improved"] = sum(
                r["class_conditional"]["class_cov"].get(1, 1) >
                r["standard"]["class_cov"].get(1, 0) + 1e-9 for r in rows)
            out["summary"][key] = agg

    checks = {}
    s = out["summary"]
    checks["c1_con_gain"] = bool(s) and all(
        v["class_conditional"]["con_cov"] >= v["standard"]["con_cov"] + 0.02
        for v in s.values() if not np.isnan(v["standard"]["con_cov"]))
    checks["c2_min_gain"] = bool(s) and all(
        v["class_conditional"]["min_class_cov"] >= v["standard"]["min_class_cov"] + 0.02
        for v in s.values())
    checks["c3_size_ok"] = bool(s) and all(v["size_increase_pct"] < 30 for v in s.values())
    checks["c4_beats_random"] = bool(s) and all(
        abs(v["class_conditional"]["focus_cov"] - 0.90) <=
        abs(v["random_groups"]["focus_cov"] - 0.90) + 1e-9 for v in s.values())
    checks["c5_seed_consistent"] = bool(s) and all(
        v["n_con_improved"] >= max(2, v["n_seeds"] - 1) for v in s.values())
    passed = sum(bool(v) for k, v in checks.items() if k.startswith("c"))
    out["verdict"] = {
        "status": "effect" if passed == 5 else "no_effect",
        "passed": passed, "checks": checks,
        "note": ("Mondrian 类条件 CP 在所有设定上修复条件覆盖且击败零信息对照，"
                 "可作为方法节的有保证正面结果" if passed == 5 else
                 "未通过全部预设判据；不放宽，转 W2 换臂 B（无标签失效预警）"),
    }
    (REPORTS / "mondrian_pilot.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W2 换臂 A — Mondrian / 类条件 conformal", "",
         f"α={ALPHA}；随机分组 {args.n_random} 次；dev 校准→test；零训练。", "",
         f"**判定：`{out['verdict']['status']}`**（过 {passed}/5）— {out['verdict']['note']}", "",
         "| 设定 | seeds | 边际覆盖 std→Mondrian | con 覆盖 std→Mondrian | inc 覆盖 | 最差类 | 集合大小增幅 | 随机分组 focus | con 改善 seed |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, v in s.items():
        std, mc = v["standard"], v["class_conditional"]
        L.append(f"| {k} | {v['n_seeds']} | {std['coverage']:.4f}→{mc['coverage']:.4f} | "
                 f"{std['con_cov']:.4f}→{mc['con_cov']:.4f} | {mc['inc_cov']:.4f} | "
                 f"{mc['min_class_cov']:.4f} | {v['size_increase_pct']:+.1f}% | "
                 f"{v['random_groups']['focus_cov']:.4f} | "
                 f"{v['n_con_improved']}/{v['n_seeds']} |")
    L += ["", "## 判据", ""]
    for k, v in checks.items():
        L.append(f"- `{k}` = {v}")
    L += ["", "## 限制", "",
          "- 类条件 CP 是标准 Mondrian 方法，**本身不是新算法**；"
          "novelty 在于首次量化细粒度不可分标签对上的条件覆盖失效，"
          "以及题目级偏移下该保证是否仍成立。",
          "- 稀有类（label 3/4）校准样本少，分位数不稳定，会让集合变大；如实报告。",
          "- 类条件保证在 iid 下成立；题目级偏移下是否保持，本表直接给出实测。", ""]
    (REPORTS / "mondrian_pilot.md").write_text("\n".join(L), encoding="utf-8")

    print(json.dumps(out["verdict"], ensure_ascii=False, indent=2))
    print("\n=== con 类覆盖：standard → Mondrian ===")
    for k, v in s.items():
        print(f"  {k:34s} {v['standard']['con_cov']:.4f} → "
              f"{v['class_conditional']['con_cov']:.4f} | "
              f"min {v['standard']['min_class_cov']:.4f} → "
              f"{v['class_conditional']['min_class_cov']:.4f} | "
              f"sizeΔ {v['size_increase_pct']:+.1f}%")
    print(f"\n-> {REPORTS / 'mondrian_pilot.md'}")


if __name__ == "__main__":
    main()
