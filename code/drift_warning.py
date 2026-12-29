#!/usr/bin/env python3
"""W2 换臂 B：能否只用无标签测试批次预警 conformal 覆盖失效？

动机
----
UTAC（修复覆盖）与 Mondrian（条件覆盖）都未过预设门槛；oracle 上界显示
「无标签自适应存在不可达上界」。既然修不了，退一步问一个更 ACL 的问题：
**部署前能否在完全没有目标标签的情况下，提前判断这套模型/校准是否会失守？**

无标签特征（只吃 test/dev 的 softmax 概率，绝不读 test 标签）
  conf_gap      dev 与 test 平均 max-prob 之差
  entropy_gap   预测熵之差
  ks_conf       max-prob 分布的 KS 统计量
  em_shift      EM 估计的测试类别先验与 dev 先验的 L1 距离（置信度坍缩信号）
  js_pred       预测类别分布的 Jensen–Shannon 距离
  collapse      预测为非 dominant 类的质量占比变化

目标（仅评估时用标签）
  coverage      dev 校准 LAC α=0.10 在 test 上的实际覆盖
  deficit       max(0, 0.90 − coverage)

判据（写死）
  signal  ⇔ 至少一个特征与 deficit 的 Spearman |ρ| ≥ 0.60 且 p < 0.05，
            且在 leave-one-setting-out 下符号一致。
  否则 no_signal，停止在 W2 继续试方法，主线回落为诊断型论文。

产出 reports/drift_warning.md / .json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = ROOT / "data" / "public" / "sra"
import conformal_baseline as cb  # noqa: E402
import label_shift_pilot as lsp  # noqa: E402

ALPHA = 0.10
TARGET = 0.90
EPS = 1e-9
SETTINGS = [("beetle", "ua"), ("beetle", "uq"),
            ("scientsbank", "uq"), ("scientsbank", "ud")]
SYSTEMS = ["base", "large-mnli"]


def js(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, EPS, None); q = np.clip(q, EPS, None)
    p /= p.sum(); q /= q.sum()
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def label_dist(pred: np.ndarray, k: int = cb.K) -> np.ndarray:
    out = np.zeros(k)
    for i in range(k):
        out[i] = (pred == i).mean()
    return out


def source_prior(corpus: str) -> np.ndarray:
    tr = pd.read_parquet(DATA / corpus / "train.parquet")
    v = np.zeros(cb.K)
    for k, n in tr["label"].value_counts().sort_index().items():
        v[int(k)] = n
    return np.clip(v / v.sum(), EPS, None)


def features(p: np.ndarray, pdev: np.ndarray, pi_s: np.ndarray) -> dict:
    mx, mxdev = p.max(1), pdev.max(1)
    ent = -np.sum(p * np.log(np.clip(p, EPS, None)), axis=1)
    entdev = -np.sum(pdev * np.log(np.clip(pdev, EPS, None)), axis=1)
    _, pi_em = lsp.em_prior(p, pi_s)
    pi_dev = pdev.mean(0)
    pred, preddev = p.argmax(1), pdev.argmax(1)
    return {
        "conf_gap": float(mxdev.mean() - mx.mean()),
        "entropy_gap": float(ent.mean() - entdev.mean()),
        "ks_conf": float(ks_2samp(mx, mxdev).statistic),
        "em_shift": float(np.abs(pi_em - pi_dev).sum()),
        "js_pred": js(label_dist(pred), label_dist(preddev)),
        "collapse": float(np.mean(1 - mx)),
    }


def coverage_of(p, y, pdev, ydev) -> float:
    s_cal = cb.score_all(pdev, "lac", np.random.default_rng(0))[
        np.arange(len(ydev)), ydev]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(p, "lac", np.random.default_rng(0)), q)
    return cb.evaluate(sets, y)["coverage"]


def main() -> None:
    found = cb.discover()
    rows = []
    for corpus, split in SETTINGS:
        pi_s = source_prior(corpus)
        for sysname in SYSTEMS:
            seeds = found.get((corpus, split, sysname), {})
            for s in sorted(seeds):
                d = cb.load(seeds[s])
                if d is None or d["dev_prob"] is None:
                    continue
                f = features(d["prob"], d["dev_prob"], pi_s)
                cov = coverage_of(d["prob"], d["y"], d["dev_prob"], d["dev_y"])
                rows.append({"setting": f"{corpus}/{split}", "system": sysname,
                             "seed": s, "coverage": cov,
                             "deficit": max(0.0, TARGET - cov),
                             "fails": bool(cov < TARGET - 0.005), **f})
    keys = ["conf_gap", "entropy_gap", "ks_conf", "em_shift", "js_pred", "collapse"]
    out = {"alpha": ALPHA, "n_runs": len(rows), "features": keys,
           "rows": rows, "corr": {}, "loo": {}, "verdict": {}}

    y = np.array([r["deficit"] for r in rows])
    for k in keys:
        x = np.array([r[k] for r in rows])
        rho, pv = spearmanr(x, y)
        out["corr"][k] = {"rho": round(float(rho), 4), "p": round(float(pv), 6),
                          "abs_rho": round(abs(float(rho)), 4)}
        # leave-one-setting-out：每次留出一个设定，看剩余样本上相关符号
        signs = []
        for st in sorted({r["setting"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["setting"] != st]
            if len(idx) < 6:
                continue
            rr, _ = spearmanr(x[idx], y[idx])
            signs.append(1 if rr > 0 else -1)
        base_sign = 1 if rho > 0 else -1
        out["loo"][k] = {"consistent": int(sum(s == base_sign for s in signs)),
                         "n_folds": len(signs)}

    best = max(keys, key=lambda k: out["corr"][k]["abs_rho"])
    ok = (out["corr"][best]["abs_rho"] >= 0.60
          and out["corr"][best]["p"] < 0.05
          and out["loo"][best]["n_folds"] > 0
          and out["loo"][best]["consistent"] == out["loo"][best]["n_folds"])
    out["verdict"] = {
        "status": "signal" if ok else "no_signal",
        "best_feature": best, "best": out["corr"][best], "loo": out["loo"][best],
        "note": ("存在无需标签即可预测的覆盖失效信号，可把「部署前可靠性预警」"
                 "作为方法贡献" if ok else
                 "无标签特征不足以稳定预警；W2 三臂（UTAC / Mondrian / 预警）"
                 "均无方法级正结果，建议主线定位为诊断型论文并重估 Main 命中率"),
    }
    (REPORTS / "drift_warning.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W2 换臂 B — 无标签覆盖失效预警", "",
         f"α={ALPHA}；{len(rows)} 个 run；特征只吃 softmax 概率，不读测试标签。", "",
         f"**判定：`{out['verdict']['status']}`** — {out['verdict']['note']}", "",
         "| 无标签特征 | Spearman ρ (vs 覆盖缺口) | p | LOO 符号一致 |",
         "|---|---|---|---|"]
    for k in keys:
        c, l = out["corr"][k], out["loo"][k]
        L.append(f"| {k} | {c['rho']:+.4f} | {c['p']:.4f} | "
                 f"{l['consistent']}/{l['n_folds']} |")
    L += ["", "## 逐设定覆盖与失守情况", "",
          "| 设定 | 系统 | seeds | 平均覆盖 | 失守数 | 平均 em_shift | 平均 ks_conf |",
          "|---|---|---|---|---|---|---|"]
    for st in sorted({r["setting"] for r in rows}):
        for sy in SYSTEMS:
            sub = [r for r in rows if r["setting"] == st and r["system"] == sy]
            if not sub:
                continue
            L.append(f"| {st} | {sy} | {len(sub)} | "
                     f"{np.mean([r['coverage'] for r in sub]):.4f} | "
                     f"{sum(r['fails'] for r in sub)} | "
                     f"{np.mean([r['em_shift'] for r in sub]):.4f} | "
                     f"{np.mean([r['ks_conf'] for r in sub]):.4f} |")
    L += ["", "## 限制", "",
          "- 样本量小且设定间不独立，相关只作方向性判据，不做预测性能宣称。",
          "- `em_shift` 的 EM 估计在严重校准失效时本身会坍缩，这既是信号也是噪声源。",
          "- 判据写死为 |ρ|≥0.60 ∧ p<0.05 ∧ LOO 全一致，未事后放宽。", ""]
    (REPORTS / "drift_warning.md").write_text("\n".join(L), encoding="utf-8")

    print(json.dumps(out["verdict"], ensure_ascii=False, indent=2))
    print("\n=== 相关性 ===")
    for k in keys:
        print(f"  {k:14s} rho={out['corr'][k]['rho']:+.4f} p={out['corr'][k]['p']:.4f} "
              f"loo={out['loo'][k]['consistent']}/{out['loo'][k]['n_folds']}")
    print(f"\n-> {REPORTS / 'drift_warning.md'}")


if __name__ == "__main__":
    main()
