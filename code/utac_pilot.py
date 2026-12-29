#!/usr/bin/env python3
"""UTAC pilot：用无标签测试批次恢复题目级偏移下的 conformal 覆盖。

动机
----
`conformal_baseline.py` / `conformal_seeds.py` 实测：拿 dev 校准后上线到未见题目，
覆盖从 0.90 掉到 0.828（NLI 主干，5/5 seeds 失守）。目标是**只用无标签测试批次**
检测并修复，不更新模型权重、不看目标标签。

方法
----
代理统计量 t(x) = 1 − max_y p_y(x)，**无需标签**即可在测试批次上计算。
估计校准批次与测试批次的密度比 w(t)（直方图 + 平滑），对校准分数
s_i = 1 − p_{y_i} 做 weighted conformal 分位数（协变量偏移下的 weighted CP 思路）。

对照臂（隔离「是不是只要动了权重就行」）
  standard       等权标准 CP
  utac           上述密度比加权
  random_weight  20 次随机权重（零信息对照）
  oracle_weight  用测试集真实标签算真实分数密度比（上界，绝不进结论）
  naive_test_t   直接用测试批次 t 的分位数当阈值（不用校准标签）
  inflate        按无标签漂移量简单膨胀 q_hat（最简修复，备选臂）

判据（写死，不允许事后放宽）
  1. UTAC 覆盖比 standard 更接近 0.90；
  2. UTAC 覆盖优于 random_weight 均值；
  3. |UTAC 覆盖 − 0.90| ≤ 0.01；
  4. 集合大小相对 standard 增幅 < 20%；
  5. 上述在多数 seed 上方向一致。
  只有 1–5 全过才扩量；否则报告 no_effect 并换修复臂。

用法：python3 code/utac_pilot.py --n-random 20 [--self-test]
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
TARGET = 0.90
BINS = 10
SYSTEMS = ["base", "large-mnli"]
SETTINGS = [("beetle", "ua"), ("beetle", "uq"),
            ("scientsbank", "uq"), ("scientsbank", "ud")]


def proxy_t(prob: np.ndarray) -> np.ndarray:
    return 1.0 - prob.max(1)


def density_ratio(t_cal: np.ndarray, t_test: np.ndarray, bins: int = BINS,
                  eps: float = 0.5) -> np.ndarray:
    """返回每个校准样本的权重 w_i = p_test(t_i) / p_cal(t_i)（直方图平滑比）。"""
    lo = min(t_cal.min(), t_test.min()) - 1e-9
    hi = max(t_cal.max(), t_test.max()) + 1e-9
    edges = np.linspace(lo, hi, bins + 1)
    c, _ = np.histogram(t_cal, bins=edges)
    e, _ = np.histogram(t_test, bins=edges)
    pc = (c + eps) / (c.sum() + eps * bins)
    pe = (e + eps) / (e.sum() + eps * bins)
    r = pe / pc
    idx = np.clip(np.digitize(t_cal, edges) - 1, 0, bins - 1)
    w = r[idx]
    return np.clip(w / w.mean(), 0.05, 20.0)


def density_ratio_from_soft_scores(s_cal: np.ndarray, s_soft: np.ndarray,
                                   w_soft: np.ndarray, bins: int = BINS,
                                   eps: float = 0.5) -> np.ndarray:
    """v2：用模型自身的软预测估计测试批次的 score 分布，全程无标签。

    oracle 上界显示「知道真实 score 分布」足以恢复覆盖，但 v1 的代理
    t = 1 − max p 只用了每个样本的一个数。这里改用全部 K 个候选分数
    {1 − p_i(y)} 并以 p_i(y) 加权，得到对边缘 score 分布的软估计。
    """
    lo = min(s_cal.min(), s_soft.min()) - 1e-9
    hi = max(s_cal.max(), s_soft.max()) + 1e-9
    edges = np.linspace(lo, hi, bins + 1)
    c, _ = np.histogram(s_cal, bins=edges)
    e, _ = np.histogram(s_soft, bins=edges, weights=w_soft)
    scale = e.sum() / max(c.sum(), 1)
    pc = (c + eps) / (c.sum() + eps * bins)
    pe = (e + eps * scale) / (e.sum() + eps * scale * bins)
    r = pe / pc
    idx = np.clip(np.digitize(s_cal, edges) - 1, 0, bins - 1)
    w = r[idx]
    return np.clip(w / w.mean(), 0.05, 20.0)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, level: float) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w) / w.sum()
    return float(v[min(np.searchsorted(cw, level), len(v) - 1)])


def coverage_of(prob, y, qhat_val):
    sets = cb.predict_sets(cb.score_all(prob, "lac", np.random.default_rng(0)), qhat_val)
    ev = cb.evaluate(sets, y)
    return ev["coverage"], ev["mean_set_size"], ev["singleton_rate"]


def one_run(d: dict, n_random: int, rng: np.random.Generator) -> dict:
    p, y = d["prob"], d["y"]
    pcal, ycal = d["dev_prob"], d["dev_y"]
    s_cal = cb.score_all(pcal, "lac", rng)[np.arange(len(ycal)), ycal]
    t_cal, t_test = proxy_t(pcal), proxy_t(p)
    s_test = cb.score_all(p, "lac", rng)

    # standard
    qs = cb.qhat(s_cal, ALPHA)
    cov, size, single = coverage_of(p, y, qs)

    # utac v1：只用 1 − max p 作无标签代理
    w = density_ratio(t_cal, t_test)
    q_v1 = weighted_quantile(s_cal, w, 1 - ALPHA)
    cov_v1, size_v1, _ = coverage_of(p, y, q_v1)

    # utac v2：用全部 K 个候选分数 + 软概率权重估计 score 分布
    s_soft = (1.0 - p).ravel()
    w_soft = p.ravel()
    w2 = density_ratio_from_soft_scores(s_cal, s_soft, w_soft)
    q_utac = weighted_quantile(s_cal, w2, 1 - ALPHA)
    cov_u, size_u, single_u = coverage_of(p, y, q_utac)

    # random weights（零信息）
    covs_r, sizes_r = [], []
    for _ in range(n_random):
        wr = rng.dirichlet(np.ones(len(w)) * 0.5) * len(w)
        qr = weighted_quantile(s_cal, wr, 1 - ALPHA)
        c, sz, _ = coverage_of(p, y, qr)
        covs_r.append(c)
        sizes_r.append(sz)

    # oracle weight：用测试真实 score 与校准 score 的密度比（上界）
    s_true = s_test[np.arange(len(y)), y]
    w_oracle = density_ratio(s_cal, s_true)
    q_or = weighted_quantile(s_cal, w_oracle, 1 - ALPHA)
    cov_or, size_or, _ = coverage_of(p, y, q_or)

    # naive：直接用测试 t 分位数当 q
    q_naive = float(np.quantile(t_test, 1 - ALPHA, method="higher"))
    cov_nv, size_nv, _ = coverage_of(p, y, q_naive)

    # inflate：按无标签漂移量膨胀 q_hat
    drift = abs(float(t_test.mean() - t_cal.mean()))
    q_inf = qs * (1.0 + 5.0 * drift)
    cov_inf, size_inf, _ = coverage_of(p, y, q_inf)

    return {
        "standard": {"q": round(qs, 4), "coverage": cov, "size": size, "singleton": single},
        "utac_v1": {"q": round(q_v1, 4), "coverage": cov_v1, "size": size_v1},
        "utac": {"q": round(q_utac, 4), "coverage": cov_u, "size": size_u, "singleton": single_u},
        "random_weight": {"coverage_mean": round(float(np.mean(covs_r)), 4),
                          "coverage_sd": round(float(np.std(covs_r, ddof=1)), 4),
                          "size_mean": round(float(np.mean(sizes_r)), 4)},
        "oracle_weight": {"coverage": cov_or, "size": size_or},
        "naive_test_t": {"coverage": cov_nv, "size": size_nv},
        "inflate": {"q": round(q_inf, 4), "coverage": cov_inf, "size": size_inf,
                    "drift": round(drift, 4)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        args.n_random = 5
    rng = np.random.default_rng(20261109)
    found = cb.discover()
    out = {"alpha": ALPHA, "target": TARGET, "n_random": args.n_random,
           "per_seed": {}, "summary": {}, "verdict": {}}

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
                r = one_run(d, args.n_random, rng)
                r["seed"] = s
                rows.append(r)
            if not rows:
                continue
            key = f"{corpus}/{split}/{sysname}"
            out["per_seed"][key] = rows
            agg = {}
            for arm in ["standard", "utac_v1", "utac", "oracle_weight", "naive_test_t", "inflate"]:
                c = np.array([r[arm]["coverage"] for r in rows])
                sz = np.array([r[arm]["size"] for r in rows])
                agg[arm] = {"coverage_mean": round(float(c.mean()), 4),
                            "coverage_sd": round(float(c.std(ddof=1)), 4) if len(c) > 1 else None,
                            "size_mean": round(float(sz.mean()), 4)}
            cr = np.array([r["random_weight"]["coverage_mean"] for r in rows])
            agg["random_weight"] = {"coverage_mean": round(float(cr.mean()), 4)}
            agg["n_seeds"] = len(rows)
            agg["n_utac_closer"] = sum(
                abs(r["utac"]["coverage"] - TARGET) < abs(r["standard"]["coverage"] - TARGET)
                for r in rows)
            agg["n_utac_beats_random"] = sum(
                abs(r["utac"]["coverage"] - TARGET) < abs(r["random_weight"]["coverage_mean"] - TARGET)
                for r in rows)
            agg["size_increase_pct"] = round(
                100 * (agg["utac"]["size_mean"] / agg["standard"]["size_mean"] - 1), 2)
            out["summary"][key] = agg

    # 判定：只在有偏移、且 standard 确实失守的设定上评
    shifted = {k: v for k, v in out["summary"].items()
               if ("/uq/" in k or "/ud/" in k)
               and v["standard"]["coverage_mean"] < TARGET - 0.005}
    checks = {
        "n_eval_settings": len(shifted),
        "c1_closer_to_target": all(abs(v["utac"]["coverage_mean"] - TARGET)
                                   < abs(v["standard"]["coverage_mean"] - TARGET)
                                   for v in shifted.values()) if shifted else False,
        "c2_beats_random": all(abs(v["utac"]["coverage_mean"] - TARGET)
                               <= abs(v["random_weight"]["coverage_mean"] - TARGET)
                               for v in shifted.values()) if shifted else False,
        "c3_within_0.01": all(abs(v["utac"]["coverage_mean"] - TARGET) <= 0.01
                              for v in shifted.values()) if shifted else False,
        "c4_size_ok": all(v["size_increase_pct"] < 20 for v in shifted.values()) if shifted else False,
        "c5_seed_consistent": all(v["n_utac_closer"] >= max(2, v["n_seeds"] - 1)
                                  for v in shifted.values()) if shifted else False,
    }
    checks["passed"] = sum(checks[k] for k in checks if k.startswith("c"))
    out["verdict"] = {
        "status": "effect" if checks["passed"] == 5 else "no_effect",
        "checks": checks,
        "note": ("UTAC 在所有失守设定上恢复覆盖且击败零信息对照，可扩量写方法节"
                 if checks["passed"] == 5 else
                 "UTAC 未通过全部预设门槛；不得放宽判据，需换修复臂"
                 "（分组校准 / 保守弃权 / 条件覆盖约束）"),
    }
    (REPORTS / "utac_pilot.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# UTAC pilot — 无标签测试批次自适应 conformal", "",
         f"α={ALPHA}，目标覆盖 {TARGET}；随机权重 {args.n_random} 次；LAC；零训练。", "",
         f"**判定：`{out['verdict']['status']}`** — {out['verdict']['note']}", "",
         "## 1. 各臂覆盖与集合大小（跨 seed 均值）", "",
         "| 设定 | seeds | standard | UTAC | random | oracle 上界 | naive | inflate | UTAC 更接近目标 | 集合增幅 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in out["summary"].items():
        L.append(f"| {k} | {v['n_seeds']} | {v['standard']['coverage_mean']:.4f} | "
                 f"{v['utac']['coverage_mean']:.4f} | {v['random_weight']['coverage_mean']:.4f} | "
                 f"{v['oracle_weight']['coverage_mean']:.4f} | "
                 f"{v['naive_test_t']['coverage_mean']:.4f} | "
                 f"{v['inflate']['coverage_mean']:.4f} | "
                 f"{v['n_utac_closer']}/{v['n_seeds']} | {v['size_increase_pct']:+.1f}% |")
    L += ["", "## 2. 判据（写死，不放宽）", ""]
    for k, v in checks.items():
        L.append(f"- `{k}` = {v}")
    L += ["", "## 3. 限制", "",
          "- `oracle_weight` 用测试集真实标签，仅作上界诊断，不进任何论文结论。",
          "- weighted CP 的覆盖保证依赖协变量偏移假设；若语义偏移同时改变 p(y|x)，"
          "该假设本身失效，no_effect 是有效结论而非实现失败。",
          "- 校准集只有 287–462 条，直方图密度比估计噪声较大。", ""]
    (REPORTS / "utac_pilot.md").write_text("\n".join(L), encoding="utf-8")

    print(json.dumps(out["verdict"], ensure_ascii=False, indent=2))
    print("\n=== 各设定 α=0.10 覆盖 ===")
    for k, v in out["summary"].items():
        print(f"  {k:34s} std={v['standard']['coverage_mean']:.4f} "
              f"utac={v['utac']['coverage_mean']:.4f} rand={v['random_weight']['coverage_mean']:.4f} "
              f"oracle={v['oracle_weight']['coverage_mean']:.4f} "
              f"closer={v['n_utac_closer']}/{v['n_seeds']} sizeΔ={v['size_increase_pct']:+.1f}%")
    print(f"\n-> {REPORTS / 'utac_pilot.md'}")


if __name__ == "__main__":
    main()
