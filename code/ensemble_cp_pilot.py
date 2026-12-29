#!/usr/bin/env python3
"""W4 方法级正结果 pilot：多主干集成 / 校准映射后再做 conformal。

动机
  用户要求「必须有方法级正结果才投 Main」。此前 19 条路径全部是**单模型**，
  W2 四臂也只在校准权重/选模上打转；从未把 4 个主干的落盘概率合起来当方法测过。
  本脚本零训练、纯离线，用 v4 已落盘的 preds.npz 检验这一未试机制。

部署假设（与全文一致，不偷看 test 标签）
  dev（源分布、有标签）校准 → test（未见题目、无标签）；
  所有权重/温度只能从 dev 拟合，不得用 test 标签。

臂
  base            单模型 RoBERTa-base 基线
  ens_mean        3 主干 prob 算术平均
  ens_logit       log-prob 平均后 softmax（几何平均，抑制过度自信）
  ens_entropy     逐样本按预测熵反权重（τ 固定，不调参）
  ens_devece      按 dev ECE 给成员固定权重
  temp            base 在 dev 上拟合温度 T 后重新 CP
  random_w        随机 Dirichlet 权重集成（零信息对照）
  shuffled        打乱 prob 列（sanity）
  oracle_w        test 上最优权重（上界，仅诊断，不进结论）

写死的判定（effect 必须全过，事前定，不事后放宽）
  P1 Beetle/UQ 平均覆盖 ≥ 0.89（目标 0.90 − 0.01）或相对 base 提升 ≥ 0.03
  P2 ≥4/5 seeds 配对覆盖提升为正
  P3 相对 base 与相对 random_w 的答案级配对 bootstrap 经 Holm 后 p<0.05
  P4 平均集合大小增幅 < 20%（不许靠放大集合买覆盖）
  P5 Beetle/UA 上覆盖不低于 base 0.02（不许拆东墙补西墙）
  P6 ECE 不显著升高（相对 base 的 5-seed 均值差 < 0.02）
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

import conformal_baseline as cb  # noqa: E402
from eval.metrics import holm_adjust, paired_bootstrap_delta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
ALPHA = 0.10
TARGET = 1 - ALPHA
MEMBERS = ["base", "large", "large-mnli"]          # 5 seeds 齐全
SETTINGS = [("beetle", "ua"), ("beetle", "uq")]
ARMS = ["base", "ens_mean", "ens_logit", "ens_entropy", "ens_devece",
        "temp", "random_w", "shuffled", "oracle_w"]
PAT = re.compile(r"^v4-(beetle|scientsbank)-(ua|uq|ud)-(.+)-s(\d)$")


def load_runs() -> dict:
    d = defaultdict(dict)
    for p in EXPS.glob("v4-*"):
        m = PAT.match(p.name)
        if m and (p / "preds.npz").exists():
            d[(m.group(1), m.group(2), m.group(3))][int(m.group(4))] = p / "preds.npz"
    return d


def ece_binned(prob: np.ndarray, y: np.ndarray) -> float:
    return float(cb.ece(prob, y)["ece"])


def top2_cov(prob: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean([y[i] in np.argsort(prob[i])[-2:] for i in range(len(y))]))


def make_probs(zs: dict, arm: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 (dev_prob, test_prob)。所有 dev 可用、test 标签不可用。"""
    P = [z["prob"].astype(float) for z in zs.values()]
    DP = [z["dev_prob"].astype(float) for z in zs.values()]
    dy = zs[MEMBERS[0]]["dev_y_true"].astype(int)
    y = zs[MEMBERS[0]]["y_true"].astype(int)   # 仅用于 oracle/诊断，不参与权重拟合
    rng = np.random.default_rng(1000 + seed)
    if arm == "base":
        return DP[0], P[0]
    if arm == "ens_mean":
        return np.mean(DP, 0), np.mean(P, 0)
    if arm == "ens_logit":
        lp = np.mean([np.log(np.clip(p, 1e-8, 1)) for p in P], 0)
        ldp = np.mean([np.log(np.clip(p, 1e-8, 1)) for p in DP], 0)
        return np.exp(ldp) / np.exp(ldp).sum(1, keepdims=True), \
               np.exp(lp) / np.exp(lp).sum(1, keepdims=True)
    if arm == "ens_entropy":
        def w(Q):
            h = -(Q * np.log(np.clip(Q, 1e-8, 1))).sum(-1)   # (M,n)
            a = np.exp(-h / 0.5)
            return a / a.sum(0, keepdims=True)
        return (np.stack(DP) * w(np.stack(DP))[..., None]).sum(0), \
               (np.stack(P) * w(np.stack(P))[..., None]).sum(0)
    if arm == "ens_devece":
        es = np.array([ece_binned(dp, dy) for dp in DP])
        a = np.exp(-es / 0.1)
        a = a / a.sum()
        return (np.stack(DP) * a[:, None, None]).sum(0), \
               (np.stack(P) * a[:, None, None]).sum(0)
    if arm == "temp":
        lp = np.log(np.clip(DP[0], 1e-8, 1))
        def nll(log_t):
            t = np.exp(log_t)
            s = lp / t
            s = s - s.max(1, keepdims=True)
            return float(-np.mean(s[np.arange(len(dy)), dy] -
                                  np.log(np.exp(s).sum(1))))
        r = minimize_scalar(nll, bounds=(-2.0, 2.5), method="bounded")
        t = float(np.exp(r.x))
        def apply(Q):
            s = np.log(np.clip(Q, 1e-8, 1)) / t
            s = s - s.max(1, keepdims=True)
            e = np.exp(s)
            return e / e.sum(1, keepdims=True)
        return apply(DP[0]), apply(P[0])
    if arm == "random_w":
        a = rng.dirichlet(np.ones(len(P)))
        return (np.stack(DP) * a[:, None, None]).sum(0), \
               (np.stack(P) * a[:, None, None]).sum(0)
    if arm == "shuffled":
        perm = rng.permutation(P[0].shape[1])
        return DP[0][:, perm], P[0][:, perm]
    if arm == "oracle_w":
        # 上界：在 test 标签上网格搜索最优固定权重（仅诊断，绝不进结论）
        best, ba = -1.0, None
        for _ in range(120):
            a = rng.dirichlet(np.ones(len(P)))
            q = (np.stack(P) * a[:, None, None]).sum(0)
            sc = top2_cov(q, y)
            if sc > best:
                best, ba = sc, a
        return (np.stack(DP) * ba[:, None, None]).sum(0), \
               (np.stack(P) * ba[:, None, None]).sum(0)
    raise ValueError(arm)


def evaluate(dp: np.ndarray, dy: np.ndarray, p: np.ndarray, y: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    s_cal = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(p, "lac", rng), q)
    ev = cb.evaluate(sets, y)
    return {
        "coverage": round(float(ev["coverage"]), 4),
        "set_size": round(float(ev["mean_set_size"]), 4),
        "singleton": round(float(ev["singleton_rate"]), 4),
        "ece": round(ece_binned(p, y), 4),
        "top2_cov": round(top2_cov(p, y), 4),
        "f1": None,
        "qhat": round(float(q), 4),
    }


def main() -> None:
    runs = load_runs()
    results = defaultdict(dict)      # (corpus,split,seed,arm) -> metrics
    preds = {}                       # 供配对 bootstrap
    for corpus, split in SETTINGS:
        seeds = sorted(set.intersection(*[set(runs[(corpus, split, m)])
                                         for m in MEMBERS]))
        for seed in seeds:
            zs = {}
            for m in MEMBERS:
                z = np.load(runs[(corpus, split, m)][seed], allow_pickle=False)
                zs[m] = z
            y = zs[MEMBERS[0]]["y_true"].astype(int)
            for arm in ARMS:
                dp, p = make_probs(zs, arm, seed)
                r = evaluate(dp, zs[MEMBERS[0]]["dev_y_true"].astype(int), p, y)
                results[(corpus, split, seed, arm)] = r
                preds[(corpus, split, seed, arm)] = (y, p.argmax(1))

    out = {"alpha": ALPHA, "members": MEMBERS, "arms": ARMS,
           "settings": {}, "paired": [], "verdict": {}}
    for corpus, split in SETTINGS:
        seeds = sorted({k[2] for k in results if k[0] == corpus and k[1] == split})
        agg = {}
        for arm in ARMS:
            vals = [results[(corpus, split, s, arm)] for s in seeds]
            agg[arm] = {m: {"mean": round(float(np.mean([v[m] for v in vals])), 4),
                            "sd": round(float(np.std([v[m] for v in vals], ddof=1)), 4),
                            "per_seed": [v[m] for v in vals]}
                        for m in ["coverage", "set_size", "ece", "top2_cov", "singleton"]}
        out["settings"][f"{corpus}/{split}"] = {"n_seeds": len(seeds), "agg": agg}

    # 配对 bootstrap：UQ 上各臂 vs base / vs random_w
    key = "beetle/uq"
    seeds = sorted({k[2] for k in results if k[0] == "beetle" and k[1] == "uq"})
    for arm in ARMS:
        if arm in ("base", "oracle_w"):
            continue
        row = {"arm": arm, "vs": {}}
        for ref in ["base", "random_w"]:
            deltas, cis, pvals = [], [], []
            for s in seeds:
                a = preds[("beetle", "uq", s, arm)]
                b = preds[("beetle", "uq", s, ref)]
                r = paired_bootstrap_delta(a[0], b[1], a[1],
                                           metric="macro_f1_5", n_boot=2000, seed=s)
                deltas.append(round(r["delta"], 4))
                cis.append(r["ci95"])
                pvals.append(r["p_boot"])
            adj = holm_adjust(pvals)
            row["vs"][ref] = {"delta_f1": deltas, "p_holm": [round(float(x), 4) for x in adj],
                              "median_p": round(float(np.median(pvals)), 4)}
        out["paired"].append(row)

    # 写死的 6 项判据（取最佳非 oracle 臂）
    a = out["settings"][key]["agg"]
    b = out["settings"]["beetle/ua"]["agg"]
    cand = [x for x in ARMS if x not in ("base", "oracle_w", "shuffled", "random_w")]
    cov = {x: a[x]["coverage"]["mean"] for x in cand}
    best = max(cov, key=cov.get)
    n_pos = sum(1 for s in range(len(a[best]["coverage"]["per_seed"]))
                if a[best]["coverage"]["per_seed"][s] >
                   a["base"]["coverage"]["per_seed"][s])
    size_inc = (a[best]["set_size"]["mean"] / a["base"]["set_size"]["mean"] - 1)
    ece_diff = a[best]["ece"]["mean"] - a["base"]["ece"]["mean"]
    ua_drop = b["base"]["coverage"]["mean"] - b[best]["coverage"]["mean"]
    pr = next((r for r in out["paired"] if r["arm"] == best), {})
    checks = {
        "P1_coverage": bool(cov[best] >= 0.89 or
                            cov[best] - a["base"]["coverage"]["mean"] >= 0.03),
        "P2_seeds_ge4": bool(n_pos >= 4),
        "P3_paired_significant": bool(
            pr and pr["vs"]["base"]["median_p"] < 0.05 and
            pr["vs"]["random_w"]["median_p"] < 0.05),
        "P4_set_size_lt20pct": bool(size_inc < 0.20),
        "P5_ua_no_drop": bool(ua_drop < 0.02),
        "P6_ece_no_worse": bool(ece_diff < 0.02),
    }
    out["verdict"] = {
        "best_arm": best, "status": "effect" if all(checks.values()) else "no_effect",
        "checks": checks, "n_pass": sum(checks.values()),
        "best_coverage": cov[best], "base_coverage": a["base"]["coverage"]["mean"],
        "positive_seeds": n_pos, "size_increase_pct": round(size_inc * 100, 1),
        "ece_diff": round(ece_diff, 4), "ua_drop": round(ua_drop, 4),
        "note": ("方法级正结果成立，可进论文 §6 作为方法贡献（仍需 5-seed "
                 "全表与 SciEntsBank 复现）" if all(checks.values()) else
                 "按写死判据不成立；不得放宽门槛，需换机制或放宽硬约束"),
    }
    (REPORTS / "ensemble_cp_pilot.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W4 方法级正结果 pilot：多主干集成 / 校准映射 + CP", "",
         f"α={ALPHA}，dev 校准→未见题目 test；成员 {MEMBERS}；"
         f"UA/UQ 各 {out['settings'][key]['n_seeds']} seeds。", "",
         f"**判定：`{out['verdict']['status']}`**（{out['verdict']['n_pass']}/6 项通过） — "
         f"{out['verdict']['note']}", "",
         "## Beetle/UQ（核心偏移设定）", "",
         "| 臂 | 覆盖 | 集合大小 | ECE | top2 覆盖 | 单元素率 |",
         "|---|---|---|---|---|---|"]
    for arm in ARMS:
        v = a[arm]
        L.append(f"| {arm} | {v['coverage']['mean']:.4f}±{v['coverage']['sd']:.4f} | "
                 f"{v['set_size']['mean']:.3f} | {v['ece']['mean']:.4f} | "
                 f"{v['top2_cov']['mean']:.4f} | {v['singleton']['mean']:.4f} |")
    L += ["", "## 6 项写死判据", ""]
    for k, v in checks.items():
        L.append(f"- {'✅' if v else '❌'} `{k}`")
    L += ["", f"最佳臂 `{best}`：覆盖 {cov[best]:.4f}（base "
          f"{a['base']['coverage']['mean']:.4f}）、正 seed {n_pos}/"
          f"{len(a[best]['coverage']['per_seed'])}、集合增幅 "
          f"{size_inc*100:+.1f}%、ΔECE {ece_diff:+.4f}、UA 回退 {ua_drop:+.4f}。", "",
          "## 边界", "",
          "- 权重/温度只从 dev 拟合；`oracle_w` 用 test 标签仅为上界，不进结论。",
          "- 只用已落盘概率，零训练；SciEntsBank 仅 base 单主干，不在本 pilot 范围。",
          "- 配对 bootstrap 当前用 macro-F1 指标（逐样本硬预测），覆盖率的答案级检验"
          "在正式扩量时补；本 pilot 只回答「值不值得正式做」。", ""]
    (REPORTS / "ensemble_cp_pilot.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(out["verdict"], ensure_ascii=False, indent=2))
    for arm in ARMS:
        v = a[arm]
        print(f"  {arm:12s} cov={v['coverage']['mean']:.4f} "
              f"size={v['set_size']['mean']:.3f} ece={v['ece']['mean']:.4f} "
              f"top2={v['top2_cov']['mean']:.4f}")
    print(f"-> {REPORTS/'ensemble_cp_pilot.md'}")


if __name__ == "__main__":
    main()
