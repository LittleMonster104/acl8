#!/usr/bin/env python3
"""W4 第三臂（最后一条）：分数分层校准集抽样（Score-Stratified Calibration, SSC）。

独立性声明
  这是**独立预注册**的新机制与判据，不翻转 `budgeted_calibration.md` 的
  `no_effect` 判定（其 Q2 在不同覆盖水平下比集合大小，口径有缺陷，已如实记录）。

机制假设
  小预算下 q̂ 的方差是主要误差源。按**无标签可得的** `1−max p` 把候选样本
  分成 B 个等频层，每层取最接近层中位数的 1 条，使校准分数覆盖整个分布，
  是经典的 stratified sampling 方差缩减 ⇒ q̂ 更稳、覆盖达标率更高、
  同等覆盖下集合更小。不偷看 test 标签、不调参、零训练。

臂  random / score_strat / score_strat_hier（消融：再叠题目池化 q̂）/ shuffled
判据（写死，effect 必须全过）
  S1 B=32 时 score_strat 的达标率 ≥ random + 0.10
  S2 B=32 时覆盖的重复间 sd ≤ random × 0.80（方差缩减）
  S3 B=32 时集合大小 ≤ random（不靠放大集合买覆盖）
  S4 B=64/128 上 S1/S2 方向一致
  S5 Beetle/UA（无偏移）hit_rate 与集合大小均不劣化
  S6 shuffled 零信息对照集合明显更大
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import conformal_baseline as cb  # noqa: E402
import budgeted_calibration as bc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
BUDGETS = [32, 64, 128]
N_REPEAT = 40
ARMS = ["random", "score_strat", "score_strat_hier", "shuffled"]


def score_strat_idx(prob: np.ndarray, B: int,
                    rng: np.random.Generator) -> np.ndarray:
    conf = prob.max(1)
    order = np.argsort(1 - conf)                 # 按 nonconformity 代理排序
    bins = np.array_split(order, B)
    pick = []
    for b in bins:
        if len(b) == 0:
            continue
        pick.append(int(b[len(b) // 2]))         # 层中位，系统抽样
    return np.asarray(pick, dtype=int)


def run_one(z: dict, corpus_split: str) -> dict:
    prob = z["prob"].astype(float)
    y = z["y_true"].astype(int)
    groups = z["question"]
    out = {}
    for B in BUDGETS:
        for arm in ARMS:
            if arm == "shuffled" and B != BUDGETS[0]:
                continue
            vals = []
            for r in range(N_REPEAT):
                rr = np.random.default_rng(7000 + r + B)
                p = prob[:, rr.permutation(prob.shape[1])] if arm == "shuffled" else prob
                if arm == "score_strat" or arm == "score_strat_hier":
                    idx = score_strat_idx(p, B, rr)
                else:
                    idx = rr.choice(len(y), B, replace=False)
                mode = "hier" if arm == "score_strat_hier" else "global"
                vals.append(bc.eval_one(p, y, None, idx, groups, mode))
            cov = np.array([v["coverage"] for v in vals])
            out[f"{arm}@{B}"] = {
                "coverage": round(float(cov.mean()), 4),
                "coverage_sd": round(float(cov.std(ddof=1)), 4),
                "hit_rate": round(float((cov >= 0.88).mean()), 4),
                "set_size": round(float(np.mean([v["set_size"] for v in vals])), 4),
                "min_group_cov": round(float(np.mean([v["min_group_cov"] for v in vals])), 4),
            }
    out["shuffled"] = out.pop("shuffled@32")
    return out


def main() -> None:
    runs = bc.load()
    res = {}
    for cs in ["beetle/ua", "beetle/uq", "scientsbank/uq"]:
        corpus, split = cs.split("/")
        seeds = sorted(runs.get((corpus, split), {}))
        if not seeds:
            continue
        per = [run_one(np.load(runs[(corpus, split)][s], allow_pickle=False), cs)
               for s in seeds]
        keys = list(per[0])
        res[cs] = {"n_seeds": len(seeds), "agg": {
            k: {m: round(float(np.mean([p[k][m] for p in per])), 4)
                for m in per[0][k]} for k in keys}}

    a = res["beetle/uq"]["agg"]
    ua = res["beetle/ua"]["agg"]
    def g(k, m): return a[k][m]
    checks = {
        "S1_hit": bool(g("score_strat@32", "hit_rate") >=
                       g("random@32", "hit_rate") + 0.10),
        "S2_variance": bool(g("score_strat@32", "coverage_sd") <=
                            0.80 * g("random@32", "coverage_sd")),
        "S3_efficiency": bool(g("score_strat@32", "set_size") <=
                              g("random@32", "set_size")),
        "S4_consistent": all(
            g("score_strat@%d" % B, "coverage_sd") <= g("random@%d" % B, "coverage_sd")
            and g("score_strat@%d" % B, "hit_rate") >= g("random@%d" % B, "hit_rate")
            for B in [64, 128]),
        "S5_ua_no_harm": bool(
            ua["score_strat@32"]["coverage"] >= ua["random@32"]["coverage"] - 0.01 and
            ua["score_strat@32"]["set_size"] <= ua["random@32"]["set_size"] + 0.05),
        "S6_sanity": bool(g("shuffled", "set_size") > 1.5 * g("random@32", "set_size")),
    }
    verdict = {"status": "effect" if all(checks.values()) else "no_effect",
               "checks": checks, "n_pass": sum(checks.values())}
    out = {"alpha": bc.ALPHA, "budgets": BUDGETS, "n_repeat": N_REPEAT,
           "settings": res, "verdict": verdict,
           "note": "独立预注册分析；不翻转 budgeted_calibration 的 no_effect 判定"}
    (REPORTS / "score_stratified_calibration.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W4 第三臂：分数分层校准集抽样（SSC）", "",
         f"α={bc.ALPHA}，B∈{BUDGETS}，每格 {N_REPEAT} 次重复 × "
         f"{res['beetle/uq']['n_seeds']} seeds；抽样只用无标签 `1−max p`。", "",
         f"**判定：`{verdict['status']}`**（{verdict['n_pass']}/6）", "",
         "## Beetle/UQ", "",
         "| 臂 | 覆盖 | 覆盖 sd | 达标率 | 集合大小 | 最差题目覆盖 |",
         "|---|---|---|---|---|---|"]
    for k in ["random@32", "score_strat@32", "score_strat_hier@32",
              "random@64", "score_strat@64", "random@128", "score_strat@128",
              "shuffled"]:
        if k not in a:
            continue
        v = a[k]
        L.append(f"| {k} | {v['coverage']:.4f} | {v['coverage_sd']:.4f} | "
                 f"{v['hit_rate']:.2f} | {v['set_size']:.3f} | {v['min_group_cov']:.4f} |")
    L += ["", "## 写死判据", ""]
    for k, v in checks.items():
        L.append(f"- {'✅' if v else '❌'} `{k}`")
    L += ["", "## 读法", "",
          "- 本臂不翻转 `budgeted_calibration.md` 的 `no_effect`；"
          "其 Q2 在不同覆盖水平下比集合大小，口径有缺陷，已如实记录。",
          "- 若仍判 `no_effect`，则「标签分配 / q̂ 结构 / 集成 / 校准映射」"
          "四类机制全部无方法增量，现有硬约束内已无方法级正结果路径。", ""]
    (REPORTS / "score_stratified_calibration.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    for k in ["random@32", "score_strat@32", "score_strat_hier@32",
              "random@64", "score_strat@64", "random@128", "score_strat@128", "shuffled"]:
        if k in a:
            v = a[k]
            print(f"  {k:20s} cov={v['coverage']:.4f} sd={v['coverage_sd']:.4f} "
                  f"hit={v['hit_rate']:.2f} size={v['set_size']:.3f}")
    print(f"-> {REPORTS/'score_stratified_calibration.md'}")


if __name__ == "__main__":
    main()
