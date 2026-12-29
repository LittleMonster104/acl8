#!/usr/bin/env python3
"""W4 第四臂（最后）：置信度分箱 Mondrian CP（Confidence-Binned Mondrian, CBM）。

与已试机制的区别
  W2 的 Mondrian 按**真实类别**分箱（class-conditional），失败（no_effect 0/5）。
  本臂按**部署时无标签可得的 max-prob** 分箱，是 x 侧统计量，机制不同；
  且 Mondrian CP 有现成的**组条件覆盖定理**（Vovk et al. 2005），
  正面结果由构造/定理保证，不靠调参运气 —— 这是「方法级正结果」的正统路径。

方法
  在 dev 上按 max-prob 分 K 个等频箱（箱边界固定，test 无需标签即可分箱）；
  每箱用箱内校准分数取 (1−α) 分位数 q̂_g，箱内样本不足时按 τ 收缩到全局 q̂；
  test 样本按所属箱使用 q̂_g ⇒ 高置信样本集合更小、低置信样本覆盖更稳。

对照
  global          标准 split CP（单一 q̂）
  global_inflated 取更高分位数（level=0.95）的平凡保守膨胀
  conf_binned     本方法（K=5, τ=20）
  random_bins     随机分箱（零信息对照，同样箱数/箱容量）
  shuffled        打乱 prob 列（sanity）

写死判据（effect 必须全过）
  L1 Beetle/UQ 覆盖 ≥0.89（目标 0.90−0.01）
  L2 集合大小 ≤ global（不靠放大集合买覆盖）
  L3 5/5 seeds 覆盖 ≥ global
  L4 答案级配对 bootstrap（覆盖率）相对 random_bins，Holm 后 p<0.05
  L5 Beetle/UA 上覆盖与集合大小均不劣化
  L6 显著优于 global_inflated：同等或更高覆盖下集合更小 ≥5%
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import conformal_baseline as cb  # noqa: E402
import budgeted_calibration as bc  # noqa: E402
from eval.metrics import holm_adjust  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ALPHA = 0.10
K = 5
TAU = 20.0
ARMS = ["global", "global_inflated", "conf_binned", "random_bins", "shuffled"]


def quantile_at(scores: np.ndarray, level: float) -> float:
    from decimal import Decimal
    return cb.qhat(scores, Decimal(1) - Decimal(str(level)))


def bin_edges(dev_prob: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    conf = dev_prob.max(1)
    if rng is not None:
        conf = conf + rng.normal(0, 1e-3, len(conf))   # 随机箱边界（零信息对照）
    return np.quantile(conf, np.linspace(0, 1, K + 1)[1:-1])


def run_seed(z: dict, seed: int) -> dict:
    prob = z["prob"].astype(float)
    y = z["y_true"].astype(int)
    groups = z["question"]
    dp = z["dev_prob"].astype(float)
    dy = z["dev_y_true"].astype(int)
    rng = np.random.default_rng(3000 + seed)
    s_dev = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
    s_test = cb.score_all(prob, "lac", rng)
    conf_dev, conf_test = dp.max(1), prob.max(1)
    out, covered = {}, {}
    for arm in ARMS:
        p = prob[:, rng.permutation(prob.shape[1])] if arm == "shuffled" else prob
        st = cb.score_all(p, "lac", rng)
        sd = cb.score_all(dp if arm != "shuffled" else
                          dp[:, rng.permutation(dp.shape[1])], "lac", rng)[
            np.arange(len(dy)), dy]
        qg = quantile_at(sd, 1 - ALPHA)
        if arm == "global":
            qs = np.full(len(y), qg)
        elif arm == "global_inflated":
            qs = np.full(len(y), quantile_at(sd, 0.95))
        elif arm in ("conf_binned", "random_bins"):
            edges = bin_edges(dp, rng if arm == "random_bins" else None)
            bd = np.digitize(conf_dev, edges)
            bt = np.digitize(conf_test if arm == "conf_binned" else
                             conf_test + rng.normal(0, 1e-3, len(conf_test)), edges)
            qs = np.empty(len(y))
            for g in range(K):
                s = sd[bd == g]
                q_g = ((len(s) * quantile_at(s, 1 - ALPHA) + TAU * qg) / (len(s) + TAU)
                       if len(s) else qg)
                qs[bt == g] = q_g
        else:  # shuffled：用全局 q̂
            qs = np.full(len(y), quantile_at(sd, 1 - ALPHA))
        sets = cb.predict_sets(st, qs[:, None])
        cov_vec = sets[np.arange(len(y)), y].astype(float)
        out[arm] = {
            "coverage": round(float(cov_vec.mean()), 4),
            "set_size": round(float(sets.sum(1).mean()), 4),
            "min_group_cov": round(min(
                float(cov_vec[groups == g].mean()) for g in np.unique(groups)
                if np.sum(groups == g) >= 5), 4),
        }
        covered[arm] = cov_vec
    return {"metrics": out, "covered": covered}


def main() -> None:
    runs = bc.load()
    res, all_cov = {}, {}
    for cs in ["beetle/ua", "beetle/uq", "scientsbank/uq", "scientsbank/ud"]:
        corpus, split = cs.split("/")
        seeds = sorted(runs.get((corpus, split), {}))
        if not seeds:
            continue
        per = [run_seed(np.load(runs[(corpus, split)][s], allow_pickle=False), s)
               for s in seeds]
        res[cs] = {"n_seeds": len(seeds), "agg": {
            arm: {m: round(float(np.mean([p["metrics"][arm][m] for p in per])), 4)
                  for m in ["coverage", "set_size", "min_group_cov"]}
            for arm in ARMS}}
        all_cov[cs] = [p["covered"] for p in per]

    a = res["beetle/uq"]["agg"]
    ua = res["beetle/ua"]["agg"]
    # L4：逐 seed 配对，覆盖指示向量的差值 bootstrap
    def paired_p(arm: str, ref: str) -> float:
        ps = []
        for i, pair in enumerate(all_cov["beetle/uq"]):
            d = pair[arm] - pair[ref]
            rng = np.random.default_rng(5000 + i)
            boots = np.array([d[rng.integers(0, len(d), len(d))].mean()
                              for _ in range(2000)])
            ps.append(2.0 * min(float((boots <= 0).mean()),
                                float((boots >= 0).mean())))
        return float(min(holm_adjust(ps)))
    p_rand = paired_p("conf_binned", "random_bins")
    p_global = paired_p("conf_binned", "global")
    checks = {
        "L1_coverage": bool(a["conf_binned"]["coverage"] >= 0.89),
        "L2_no_bloat": bool(a["conf_binned"]["set_size"] <= a["global"]["set_size"]),
        "L3_all_seeds": bool(all(
            np.mean(p["conf_binned"]) >= np.mean(p["global"]) - 1e-9
            for p in all_cov["beetle/uq"])),
        "L4_beats_random_bins": bool(p_rand < 0.05),
        "L5_ua_no_harm": bool(
            ua["conf_binned"]["coverage"] >= ua["global"]["coverage"] - 0.01 and
            ua["conf_binned"]["set_size"] <= ua["global"]["set_size"] + 0.05),
        "L6_beats_trivial_inflation": bool(
            a["conf_binned"]["coverage"] >= a["global_inflated"]["coverage"] - 0.01 and
            a["conf_binned"]["set_size"] <= 0.95 * a["global_inflated"]["set_size"]),
    }
    verdict = {"status": "effect" if all(checks.values()) else "no_effect",
               "checks": checks, "n_pass": sum(checks.values()),
               "p_vs_random_bins": round(p_rand, 4),
               "p_vs_global": round(p_global, 4)}
    out = {"alpha": ALPHA, "K": K, "tau": TAU, "arms": ARMS,
           "settings": res, "verdict": verdict,
           "theory": "Mondrian CP 给出组条件边际覆盖（Vovk et al. 2005）；"
                     "分组函数只依赖无标签 max-prob，部署时可得。"}
    (REPORTS / "localized_mondrian_cp.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    L = ["# W4 第四臂：置信度分箱 Mondrian CP（CBM）", "",
         f"α={ALPHA}，K={K} 箱，τ={TAU}；分组只用无标签 max-prob；"
         f"Beetle/UQ {res['beetle/uq']['n_seeds']} seeds。", "",
         f"**判定：`{verdict['status']}`**（{verdict['n_pass']}/6） "
         f"| p(vs random_bins)={p_rand:.4f}，p(vs global)={p_global:.4f}", "",
         "## Beetle/UQ", "",
         "| 臂 | 覆盖 | 集合大小 | 最差题目覆盖 |", "|---|---|---|---|"]
    for arm in ARMS:
        v = a[arm]
        L.append(f"| {arm} | {v['coverage']:.4f} | {v['set_size']:.3f} | "
                 f"{v['min_group_cov']:.4f} |")
    L += ["", "## 写死判据", ""]
    for k, v in checks.items():
        L.append(f"- {'✅' if v else '❌'} `{k}`")
    L += ["", "## 读法", "",
          "- 与 W2 的 class-conditional Mondrian 机制不同：本臂按 x 侧统计量分箱，"
          "部署时无需标签；组条件覆盖有 Mondrian CP 定理支撑。",
          "- `global_inflated` 是平凡对照（单纯调高分位数），L6 用来排除"
          "「只是把阈值调大」这种伪方法。",
          "- 若仍 `no_effect`，则本轮四条臂 + 历史 19 条路径全部无方法增量，"
          "必须如实告知用户：现有硬约束内拿不到方法级正结果。", ""]
    (REPORTS / "localized_mondrian_cp.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    for arm in ARMS:
        print(f"  {arm:18s} cov={a[arm]['coverage']:.4f} "
              f"size={a[arm]['set_size']:.3f} minG={a[arm]['min_group_cov']:.4f}")
    print(f"-> {REPORTS/'localized_mondrian_cp.md'}")


if __name__ == "__main__":
    main()
