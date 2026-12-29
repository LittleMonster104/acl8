#!/usr/bin/env python3
"""W4 第二臂：预算化目标校准（Budgeted Calibration, BC）。

背景
  ensemble_cp_pilot 判 no_effect；oracle 上界已证明「dev 校准 + 无标签 test」
  在 p(y|x) 变化时不可达。用户要求方法级正结果 ⇒ 必须更换部署假设。
  本臂改为 transductive / split-conformal 的标准设定：**从公开 test split
  自身标注极少量样本**做校准（不自建数据、不用外部语料、标签来自官方 split）。

研究问题
  给定极小标注预算 B，如何分配这 B 个标签，才能用最小的预测集代价
  恢复题目级偏移下的覆盖保证？

臂（B ∈ {32, 64, 128}，每个 20 次重复）
  dev_only       仅 dev 校准，零目标标签（当前失败基线）
  random_B       随机 B 条 + 全局 q̂（朴素对照）
  strat_B        按题目分层 B 条 + 全局 q̂（隔离抽样策略）
  hier_B         按题目分层 B 条 + 题目/全局部分池化 q̂（隔离 q̂ 结构）
  active_B       按 1−max p 选最不确定 B 条 + 全局 q̂（标签效率）
  active_hier_B  分层 + 不确定性 + 池化（组合方法）

写死判据（事前定，effect 必须全过）
  Q1 B=32 时组合臂覆盖 ≥0.88 且 20 次重复中达标(≥0.88)比例 > random_B
  Q2 B=32 时组合臂平均集合大小比 random_B 小 ≥5%
  Q3 最差题目覆盖比 random_B 高 ≥0.05
  Q4 在 B=64/128 上 Q2 方向不反转
  Q5 Beetle/UA（无偏移）不劣于 random_B（集合大小差 <0.1）
  Q6 零信息对照（打乱 prob）覆盖明显更差，确认指标依赖概率信息

注意：目标标签来自官方公开 split 本身，属于 split conformal 的合法校准；
「覆盖达标」由定理保证，方法贡献只可能是**标签效率 / 集合效率**，
不得写成「修复了分布偏移」。
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import conformal_baseline as cb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
ALPHA = 0.10
BUDGETS = [32, 64, 128]
N_REPEAT = 20
TAU = 5.0                 # 部分池化强度，固定不调参
ARMS = ["dev_only", "random_B", "strat_B", "hier_B",
        "active_B", "active_hier_B", "shuffled"]
SETTINGS = [("beetle", "ua"), ("beetle", "uq"),
            ("scientsbank", "uq")]
PAT = re.compile(r"^v4-(beetle|scientsbank)-(ua|uq|ud)-(.+)-s(\d)$")


def load() -> dict:
    d = defaultdict(dict)
    for p in EXPS.glob("v4-*"):
        m = PAT.match(p.name)
        if m and (p / "preds.npz").exists() and m.group(3) == "base":
            d[(m.group(1), m.group(2))][int(m.group(4))] = p / "preds.npz"
    return d


def global_qhat(scores: np.ndarray) -> float:
    return float(cb.qhat(scores, ALPHA))


def hier_qhat(scores: np.ndarray, groups: np.ndarray, g_list: np.ndarray) -> dict:
    gq = global_qhat(scores)
    out = {}
    for g in g_list:
        s = scores[groups == g]
        if len(s) < 2:
            out[g] = gq
        else:
            out[g] = (len(s) * global_qhat(s) + TAU * gq) / (len(s) + TAU)
    return out


def eval_one(prob: np.ndarray, y: np.ndarray, q: np.ndarray,
             cal_idx: np.ndarray, groups: np.ndarray,
             mode: str) -> dict:
    score = cb.score_all(prob, "lac", np.random.default_rng(0))
    s_cal = score[cal_idx, y[cal_idx]]
    keep = np.ones(len(y), bool)
    keep[cal_idx] = False
    if mode == "hier":
        qmap = hier_qhat(s_cal, groups[cal_idx], np.unique(groups))
        qs = np.array([qmap.get(g, global_qhat(s_cal)) for g in groups])
    else:
        qs = np.full(len(y), global_qhat(s_cal))
    sets = cb.predict_sets(score, qs[:, None])   # 逐样本阈值需 (n,1) 才能广播
    cov = float(sets[keep, y[keep]].mean())
    gmin = min(float(sets[keep][groups[keep] == g, y[keep][groups[keep] == g]].mean())
               for g in np.unique(groups[keep])
               if np.sum(keep & (groups == g)) >= 5)
    return {"coverage": cov, "set_size": float(sets[keep].sum(1).mean()),
            "min_group_cov": gmin, "n_test": int(keep.sum())}


def pick_indices(prob: np.ndarray, groups: np.ndarray, B: int,
                 strategy: str, rng: np.random.Generator) -> np.ndarray:
    n = len(prob)
    if strategy.startswith("random") or strategy == "shuffled":
        return rng.choice(n, B, replace=False)
    if strategy.startswith("strat") or strategy.startswith("hier"):
        gl = np.unique(groups)
        picked = []
        for i in range(B):
            g = gl[i % len(gl)]
            pool = np.flatnonzero(groups == g)
            pool = np.setdiff1d(pool, picked)
            if len(pool) == 0:
                pool = np.setdiff1d(np.arange(n), picked)
            picked.append(int(rng.choice(pool)))
        return np.array(picked)
    if "active" in strategy:
        conf = prob.max(1)
        if strategy.startswith("active_hier"):
            gl = np.unique(groups)
            picked = []
            for i in range(B):
                g = gl[i % len(gl)]
                pool = np.setdiff1d(np.flatnonzero(groups == g), picked)
                if len(pool) == 0:
                    pool = np.setdiff1d(np.arange(n), picked)
                # 每题内选最不确定的
                picked.append(int(pool[np.argsort(conf[pool])[0]]))
            return np.array(picked)
        return np.argsort(conf)[:B]
    raise ValueError(strategy)


def run_setting(z: dict, corpus: str, split: str) -> dict:
    prob = z["prob"].astype(float)
    y = z["y_true"].astype(int)
    groups = z["question"]
    dp, dy = z["dev_prob"].astype(float), z["dev_y_true"].astype(int)
    rng = np.random.default_rng(2026)
    out = {}
    # dev_only（无目标标签）
    sc_dev = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
    q = global_qhat(sc_dev)
    sets = cb.predict_sets(cb.score_all(prob, "lac", rng), q)
    out["dev_only"] = {"coverage": float(sets[np.arange(len(y)), y].mean()),
                       "set_size": float(sets.sum(1).mean()),
                       "min_group_cov": min(
                           float(sets[groups == g, y[groups == g]].mean())
                           for g in np.unique(groups)
                           if np.sum(groups == g) >= 5),
                       "hit_rate": None}
    for B in BUDGETS:
        for arm in ARMS[1:]:
            if arm == "shuffled" and B != BUDGETS[0]:
                continue
            vals = []
            for r in range(N_REPEAT):
                rr = np.random.default_rng(9000 + r + B)
                p = prob[:, rr.permutation(prob.shape[1])] if arm == "shuffled" else prob
                idx = pick_indices(p, groups, B, arm, rr)
                mode = "hier" if "hier" in arm else "global"
                vals.append(eval_one(p, y, None, idx, groups, mode))
            v = {k: float(np.mean([x[k] for x in vals]))
                 for k in ["coverage", "set_size", "min_group_cov"]}
            v["hit_rate"] = float(np.mean([x["coverage"] >= 0.88 for x in vals]))
            out[f"{arm}@{B}"] = v
    # shuffled 键统一
    if "shuffled@32" in out:
        out["shuffled"] = out.pop("shuffled@32")
    return out


def main() -> None:
    runs = load()
    res = {}
    for corpus, split in SETTINGS:
        seeds = sorted(runs.get((corpus, split), {}))
        if not seeds:
            continue
        per = [run_setting(np.load(runs[(corpus, split)][s], allow_pickle=False),
                           corpus, split) for s in seeds]
        keys = [k for k in per[0] if k != "dev_only"]
        agg = {k: {m: round(float(np.mean([p[k][m] for p in per if p[k][m] is not None])), 4)
                   for m in ["coverage", "set_size", "min_group_cov", "hit_rate"]}
               for k in keys}
        agg["dev_only"] = {m: round(float(np.mean([p["dev_only"][m] for p in per])), 4)
                           for m in ["coverage", "set_size", "min_group_cov"]}
        res[f"{corpus}/{split}"] = {"n_seeds": len(seeds), "agg": agg}

    key = "beetle/uq"
    a = res[key]["agg"]
    ua = res["beetle/ua"]["agg"]
    def g(k, m): return a[k][m]
    checks = {
        "Q1_coverage": bool(g("active_hier_B@32", "coverage") >= 0.88 and
                            g("active_hier_B@32", "hit_rate") > g("random_B@32", "hit_rate")),
        "Q2_efficiency": bool(g("active_hier_B@32", "set_size") <=
                              0.95 * g("random_B@32", "set_size")),
        "Q3_worst_group": bool(g("active_hier_B@32", "min_group_cov") >=
                               g("random_B@32", "min_group_cov") + 0.05),
        "Q4_consistent": all(g("active_hier_B@%d" % B, "set_size") <=
                             g("random_B@%d" % B, "set_size") for B in [64, 128]),
        "Q5_ua_no_harm": bool(ua["active_hier_B@32"]["set_size"] -
                              ua["random_B@32"]["set_size"] < 0.1),
        "Q6_sanity": bool(g("shuffled", "set_size") > g("random_B@32", "set_size") * 1.5),
    }
    verdict = {"status": "effect" if all(checks.values()) else "no_effect",
               "checks": checks, "n_pass": sum(checks.values())}
    out = {"alpha": ALPHA, "budgets": BUDGETS, "n_repeat": N_REPEAT,
           "settings": res, "verdict": verdict,
           "note": "目标标签来自官方公开 split 自身；覆盖达标由 CP 定理保证，"
                   "方法贡献只能是标签效率/集合效率，不是修复分布偏移"}
    (REPORTS / "budgeted_calibration.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W4 第二臂：预算化目标校准（Budgeted Calibration）", "",
         f"α={ALPHA}，B∈{BUDGETS}，每格 {N_REPEAT} 次重复 × "
         f"{res[key]['n_seeds']} seeds；标签来自官方 split 自身。", "",
         f"**判定：`{verdict['status']}`**（{verdict['n_pass']}/6）", "",
         "## Beetle/UQ（核心偏移设定）", "",
         "| 臂 | 覆盖 | 达标率 | 集合大小 | 最差题目覆盖 |",
         "|---|---|---|---|---|"]
    for k in ["dev_only", "random_B@32", "strat_B@32", "hier_B@32",
              "active_B@32", "active_hier_B@32", "random_B@64",
              "active_hier_B@64", "random_B@128", "active_hier_B@128", "shuffled"]:
        if k not in a:
            continue
        v = a[k]
        hr = f"{v.get('hit_rate'):.2f}" if v.get("hit_rate") is not None else "--"
        L.append(f"| {k} | {v['coverage']:.4f} | {hr} | "
                 f"{v['set_size']:.3f} | {v['min_group_cov']:.4f} |")
    L += ["", "## 写死判据", ""]
    for k, v in checks.items():
        L.append(f"- {'✅' if v else '❌'} `{k}`")
    L += ["", "## 读法", "",
          "- 覆盖在目标校准下由定理保证；**唯一可比较的是集合效率与标签效率**。",
          "- `random_B` 是同等标签预算的朴素对照，`shuffled` 是零信息 sanity。",
          "- 若判 `no_effect`，则说明「分配标签」也不构成方法增量，"
          "在现有硬约束内已无方法级正结果路径，必须放宽约束。", ""]
    (REPORTS / "budgeted_calibration.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    for k in ["dev_only", "random_B@32", "strat_B@32", "hier_B@32",
              "active_B@32", "active_hier_B@32", "shuffled"]:
        if k in a:
            print(f"  {k:20s} cov={a[k]['coverage']:.4f} size={a[k]['set_size']:.3f} "
                  f"minG={a[k]['min_group_cov']:.4f} hit={a[k].get('hit_rate')}")
    print(f"-> {REPORTS/'budgeted_calibration.md'}")


if __name__ == "__main__":
    main()
