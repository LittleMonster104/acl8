#!/usr/bin/env python3
"""Conformal prediction 基线：细粒度语义判断的覆盖率、集合效率与题目级偏移失效。

新主线 R1 的第一批实证（零训练、仅用已落盘 softmax 概率）
------------------------------------------------------------
研究问题：模型说「我不确定」时，它真的不确定吗？在未见题目/未见域上，
标准置信度与 conformal 覆盖保证会不会一起失效？

本脚本产出：
  1. 两种 nonconformity score（LAC / APS）× α 网格的边际覆盖与集合效率；
  2. **条件覆盖**：按真实类别（尤其 incomplete / contradictory）、按题目分组；
  3. **偏移诊断**：在 UA（见过的题目）校准，在 UQ / UD 上测试，量化覆盖跌落；
  4. **校准诊断**：ECE、max-prob/熵 与实际错误率的关系（置信度坍缩）；
  5. **弃权的实用增益**：只对单元素预测集自动判定，其余交人工；
     与「naive max-prob 阈值弃权」对照，检验 CP 是否在同等自动覆盖率下更准。
  6. 零信息对照：打乱 prob 与标签的对应关系（shuffle），验证指标不是恒等式。

所有数字来自 experiments/v4-*/preds.npz，不训练、不构建数据、不调商业 API。

用法：
  python3 code/conformal_baseline.py --n-splits 20
  python3 code/conformal_baseline.py --n-splits 3 --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import re
from fractions import Fraction
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
K = 5
ALPHAS = [0.05, 0.10, 0.15, 0.20]
SCORES = ["lac", "aps"]
SYSTEMS = ["base", "large-mnli"]
SETTINGS = [
    ("beetle", "ua"), ("beetle", "uq"),
    ("scientsbank", "ua"), ("scientsbank", "uq"), ("scientsbank", "ud"),
]


# ---------------------------------------------------------------- scores
def score_all(prob: np.ndarray, method: str, rng: np.random.Generator) -> np.ndarray:
    """返回 (n, K)：把每个候选 y 当作真值时的 nonconformity score。"""
    if method == "lac":
        return 1.0 - prob
    if method == "aps":
        order = np.argsort(-prob, axis=1)
        sorted_p = np.take_along_axis(prob, order, axis=1)
        u = rng.random((len(prob), 1))
        cum = np.cumsum(sorted_p, axis=1) - u * sorted_p
        out = np.empty_like(prob)
        np.put_along_axis(out, order, cum, axis=1)
        return out
    raise ValueError(method)


def qhat(scores_cal: np.ndarray, alpha: float) -> float:
    """标准 split conformal 的 (1−α) 分位数（有限样本校正）。"""
    scores = np.asarray(scores_cal, dtype=float)
    if scores.ndim != 1 or np.isnan(scores).any() or not 0 < alpha < 1:
        raise ValueError("Expected a score vector without NaNs and 0 < alpha < 1")
    n = len(scores)
    # Decimal input avoids rounding an integer rank up by one.
    k = math.ceil((n + 1) * (1 - Fraction(str(alpha))))
    if k > n:
        return math.inf
    return float(np.partition(scores, k - 1)[k - 1])


def predict_sets(score_mat: np.ndarray, q: float) -> np.ndarray:
    return score_mat <= q


# ---------------------------------------------------------------- metrics
def evaluate(sets: np.ndarray, y: np.ndarray, q: np.ndarray | None = None) -> dict:
    covered = sets[np.arange(len(y)), y]
    sizes = sets.sum(1)
    return {
        "coverage": round(float(covered.mean()), 4),
        "mean_set_size": round(float(sizes.mean()), 4),
        "singleton_rate": round(float((sizes == 1).mean()), 4),
        "empty_rate": round(float((sizes == 0).mean()), 4),
        "inc_con_both_rate": round(
            float(np.mean(sets[:, 1] & sets[:, 2] & np.isin(y, [1, 2]))), 4),
        # 自动判定（单元素集合）的准确率与覆盖率
        "auto_accuracy": round(float(np.mean(y[sizes == 1] == sets[sizes == 1].argmax(1))), 4)
        if (sizes == 1).any() else None,
        "auto_coverage": round(float((sizes == 1).mean()), 4),
    }


def class_conditional(sets: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for k in range(K):
        sel = y == k
        if sel.sum() >= 5:
            out[str(k)] = {"n": int(sel.sum()),
                           "coverage": round(float(sets[np.flatnonzero(sel), k].mean()), 4)}
    return out


def group_conditional(sets: np.ndarray, y: np.ndarray, q: np.ndarray) -> dict:
    covs, sizes = [], []
    for g in np.unique(q):
        idx = np.flatnonzero(q == g)
        covs.append(float(sets[idx, y[idx]].mean()))
        sizes.append(float(sets[idx].sum(1).mean()))
    return {
        "n_groups": len(covs),
        "min_group_coverage": round(float(np.min(covs)), 4),
        "p10_group_coverage": round(float(np.percentile(covs, 10)), 4),
        "group_coverage_sd": round(float(np.std(covs, ddof=1)), 4) if len(covs) > 1 else None,
        "max_group_set_size": round(float(np.max(sizes)), 4),
    }


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    conf = prob.max(1)
    pred = prob.argmax(1)
    corr = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    err, cnt = 0.0, 0
    rows = []
    for i in range(bins):
        sel = (conf > edges[i]) & (conf <= edges[i + 1])
        if sel.sum() == 0:
            continue
        acc, c = float(corr[sel].mean()), float(conf[sel].mean())
        err += sel.sum() * abs(acc - c)
        rows.append({"bin": i, "n": int(sel.sum()), "conf": round(c, 4), "acc": round(acc, 4)})
    return {"ece": round(err / len(y), 4), "mean_conf": round(float(conf.mean()), 4),
            "accuracy": round(float(corr.mean()), 4),
            "maxprob_gap": round(float(conf.mean() - corr.mean()), 4), "bins": rows}


def naive_abstain(prob: np.ndarray, y: np.ndarray, target_auto: float) -> dict:
    """用 max-prob 阈值达到指定自动覆盖率，报自动部分准确率。"""
    conf = prob.max(1)
    pred = prob.argmax(1)
    tau = np.quantile(conf, 1 - target_auto)
    sel = conf >= tau
    if not sel.any():
        return {"auto_coverage": 0.0, "auto_accuracy": None}
    return {"auto_coverage": round(float(sel.mean()), 4),
            "auto_accuracy": round(float((pred[sel] == y[sel]).mean()), 4),
            "threshold": round(float(tau), 4)}


# ---------------------------------------------------------------- data
def discover() -> dict:
    out: dict = defaultdict(dict)
    pat = re.compile(r"^v4-(beetle|scientsbank)-(ua|uq|ud)-(.+)-s(\d)$")
    for d in EXPS.glob("v4-*"):
        m = pat.match(d.name)
        if m and (d / "preds.npz").exists():
            out[(m.group(1), m.group(2), m.group(3))][int(m.group(4))] = d.name
    return out


def load(name: str) -> dict | None:
    p = EXPS / name / "preds.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=False)
    if "question" not in d:
        return None
    return {"prob": d["prob"].astype(float), "y": d["y_true"].astype(int),
            "q": d["question"],
            "dev_prob": d["dev_prob"].astype(float) if "dev_prob" in d else None,
            "dev_y": d["dev_y_true"].astype(int) if "dev_y_true" in d else None}


def run_split(prob, y, q, method, alpha, seed, n_splits, calib_from=None):
    """calib_from=None → test 内随机切分（iid）；否则外部校准集 (prob,y)。"""
    rng = np.random.default_rng(seed)
    recs = []
    for r in range(n_splits):
        s_mat = score_all(prob, method, rng)
        if calib_from is None:
            idx = rng.permutation(len(y))
            n_cal = len(y) // 2
            cal, ev = idx[:n_cal], idx[n_cal:]
            s_cal = s_mat[cal, y[cal]]
            s_ev, y_ev, q_ev = s_mat[ev], y[ev], q[ev]
        else:
            p_cal, y_cal = calib_from
            s_cal = score_all(p_cal, method, rng)[np.arange(len(y_cal)), y_cal]
            s_ev, y_ev, q_ev = s_mat, y, q
        qh = qhat(s_cal, alpha)
        sets = predict_sets(s_ev, qh)
        rec = evaluate(sets, y_ev)
        rec["qhat"] = round(qh, 4)
        recs.append(rec)
    keys = ["coverage", "mean_set_size", "singleton_rate", "inc_con_both_rate",
            "auto_accuracy", "auto_coverage"]
    agg = {}
    for k in keys:
        v = [r[k] for r in recs if r.get(k) is not None]
        agg[k] = round(float(np.mean(v)), 4) if v else None
        if len(v) > 1:
            agg[k + "_sd"] = round(float(np.std(v, ddof=1)), 4)
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-splits", type=int, default=20)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        args.n_splits = min(args.n_splits, 3)

    found = discover()
    out: dict = {"n_splits": args.n_splits, "alphas": ALPHAS, "settings": {},
                 "shift": {}, "shift_dev": {}, "calibration": {}, "abstention": {},
                 "sanity": {}}

    # ---- A. iid split conformal：边际覆盖、条件覆盖、效率 ----
    for corpus, split in SETTINGS:
        for sysname in SYSTEMS:
            seeds = found.get((corpus, split, sysname), {})
            if not seeds:
                continue
            s0 = min(seeds)
            d = load(seeds[s0])
            if d is None:
                continue
            prob, y, q = d["prob"], d["y"], d["q"]
            rec = {"n": len(y), "n_questions": int(len(np.unique(q))),
                   "seed": s0, "n_seeds_available": len(seeds), "scores": {}}
            for method in SCORES:
                rec["scores"][method] = {}
                for alpha in ALPHAS:
                    agg = run_split(prob, y, q, method, alpha, 10_000 + s0,
                                    args.n_splits, calib_from=None)
                    # 单次切分给条件覆盖（代表性）
                    rng = np.random.default_rng(20_000 + s0)
                    sm = score_all(prob, method, rng)
                    idx = rng.permutation(len(y))
                    n_cal = len(y) // 2
                    cal, ev = idx[:n_cal], idx[n_cal:]
                    qh = qhat(sm[cal, y[cal]], alpha)
                    sets = predict_sets(sm[ev], qh)
                    agg["class_conditional"] = class_conditional(sets, y[ev])
                    agg["group_conditional"] = group_conditional(sets, y[ev], q[ev])
                    rec["scores"][method][str(alpha)] = agg
            out["settings"][f"{corpus}/{split}/{sysname}"] = rec

            # 校准诊断（每设定一次）
            cal = ece(prob, y)
            cal["system"] = sysname
            out["calibration"][f"{corpus}/{split}/{sysname}"] = cal

            # 弃权实用增益（α=0.10, LAC）：CP vs naive 阈值
            rng = np.random.default_rng(30_000 + s0)
            sm = score_all(prob, "lac", rng)
            idx = rng.permutation(len(y))
            n_cal = len(y) // 2
            ca, ev = idx[:n_cal], idx[n_cal:]
            qh = qhat(sm[ca, y[ca]], 0.10)
            sets = predict_sets(sm[ev], qh)
            sizes = sets.sum(1)
            auto = sizes == 1
            cp_acc = float(np.mean(y[ev][auto] == sets[auto].argmax(1))) if auto.any() else None
            cp_cov = float(auto.mean())
            naive = naive_abstain(prob[ev], y[ev], cp_cov) if cp_cov > 0 else {}
            out["abstention"][f"{corpus}/{split}/{sysname}"] = {
                "full_accuracy": round(float((prob[ev].argmax(1) == y[ev]).mean()), 4),
                "cp_auto_coverage": round(cp_cov, 4),
                "cp_auto_accuracy": round(cp_acc, 4) if cp_acc is not None else None,
                "naive_matched_coverage": naive,
                "gain_over_full": round(cp_acc - float((prob[ev].argmax(1) == y[ev]).mean()), 4)
                if cp_acc is not None else None,
            }

    # ---- B. 偏移诊断：UA 校准 → UQ / UD 测试（同系统、同 seed） ----
    for corpus, sysname in [("beetle", "base"), ("beetle", "large-mnli"),
                            ("scientsbank", "base")]:
        ua = found.get((corpus, "ua", sysname), {})
        if not ua:
            continue
        s0 = min(ua)
        src = load(ua[s0])
        if src is None:
            continue
        for tgt_split in (["uq"] if corpus == "beetle" else ["uq", "ud"]):
            tgt = found.get((corpus, tgt_split, sysname), {})
            if s0 not in tgt:
                tgt_seeds = tgt.get(min(tgt), None) if tgt else None
                if tgt_seeds is None:
                    continue
            else:
                tgt_seeds = tgt[s0]
            d = load(tgt_seeds)
            if d is None:
                continue
            rec = {}
            for method in SCORES:
                rec[method] = {}
                for alpha in ALPHAS:
                    agg = run_split(d["prob"], d["y"], d["q"], method, alpha,
                                    40_000 + s0, args.n_splits,
                                    calib_from=(src["prob"], src["y"]))
                    rec[method][str(alpha)] = agg
            out["shift"][f"{corpus}/ua→{tgt_split}/{sysname}"] = {
                "n_calib": len(src["y"]), "n_test": len(d["y"]),
                "calib_on": ua[s0], "test_on": tgt_seeds, "scores": rec,
            }

    # ---- C. dev 校准 → test：真实部署场景，覆盖全部 5 个设定 ----
    # dev 来自公开 train 分布；UQ/UD 的题目与 train 零重叠（SciEntsBank），
    # 因此这里量化的是「拿训练集校准后上线到新题/新域」的覆盖退化。
    for corpus, split in SETTINGS:
        for sysname in SYSTEMS:
            seeds = found.get((corpus, split, sysname), {})
            if not seeds:
                continue
            s0 = min(seeds)
            d = load(seeds[s0])
            if d is None or d["dev_prob"] is None:
                continue
            rec = {"n_calib": int(len(d["dev_y"])), "n_test": int(len(d["y"])),
                   "calib_on": seeds[s0] + " (dev)", "scores": {}}
            for method in SCORES:
                rec["scores"][method] = {}
                for alpha in ALPHAS:
                    rec["scores"][method][str(alpha)] = run_split(
                        d["prob"], d["y"], d["q"], method, alpha,
                        50_000 + s0, args.n_splits,
                        calib_from=(d["dev_prob"], d["dev_y"]))
            out["shift_dev"][f"{corpus}/{split}/{sysname}"] = rec

    # ---- D. 零信息 sanity：打乱 prob 与样本的对应关系 ----
    # CP 覆盖率对任意 prob 都成立（这是定理而非信息），所以 sanity 检验的是
    # 校准指标与弃权准确率是否真的依赖 prob 的信息量。
    for corpus, split in [("beetle", "ua"), ("beetle", "uq")]:
        seeds = found.get((corpus, split, "base"), {})
        if not seeds:
            continue
        d = load(seeds[min(seeds)])
        if d is None:
            continue
        rng = np.random.default_rng(999)
        sh = d["prob"][rng.permutation(len(d["y"]))]
        c0, c1 = ece(d["prob"], d["y"]), ece(sh, d["y"])
        n0 = naive_abstain(d["prob"], d["y"], 0.5)
        n1 = naive_abstain(sh, d["y"], 0.5)
        out["sanity"][f"{corpus}/{split}"] = {
            "ece_orig": c0["ece"], "ece_shuffled": c1["ece"],
            "acc_orig": c0["accuracy"], "acc_shuffled": c1["accuracy"],
            "abstain_acc_orig": n0["auto_accuracy"],
            "abstain_acc_shuffled": n1["auto_accuracy"],
        }

    (REPORTS / "conformal_baseline.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Markdown ----
    L = ["# Conformal 基线：覆盖率、条件覆盖与题目级偏移", "",
         f"split conformal，{args.n_splits} 次随机切分；LAC / APS 两种 score；"
         "数据 `experiments/v4-*/preds.npz`，零训练。", "",
         "## 1. iid 设定（test 内校准，覆盖应 ≈ 1−α）", "",
         "| 设定 | 系统 | n | 题目数 | score | α | 覆盖 | 平均集合大小 | 单元素率 | inc&con 同集率 | 自动准确率 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, rec in out["settings"].items():
        for m in SCORES:
            for a in ALPHAS:
                s = rec["scores"][m][str(a)]
                L.append(f"| {key} | | {rec['n']} | {rec['n_questions']} | {m} | {a} | "
                         f"{s['coverage']} | {s['mean_set_size']} | {s['singleton_rate']} | "
                         f"{s['inc_con_both_rate']} | "
                         f"{s['auto_accuracy'] if s['auto_accuracy'] is not None else '--'} |")
    L += ["", "## 2. 校准诊断（置信度是否可信）", "",
          "| 设定 | 系统 | 准确率 | 平均 max-prob | 差距 | ECE |",
          "|---|---|---|---|---|---|"]
    for key, c in out["calibration"].items():
        L.append(f"| {key} | | {c['accuracy']} | {c['mean_conf']} | "
                 f"{c['maxprob_gap']:+.4f} | {c['ece']} |")
    L += ["", "> 差距 > 0 = 模型过度自信；ECE 越大校准越差。", "",
          "## 3. 题目级偏移：UA 校准 → UQ/UD 测试", "",
          "| 迁移 | score | α | 覆盖 | 目标 | 平均集合大小 | 单元素率 |",
          "|---|---|---|---|---|---|---|"]
    for key, rec in out["shift"].items():
        for m in SCORES:
            for a in ALPHAS:
                s = rec["scores"][m][str(a)]
                L.append(f"| {key} | {m} | {a} | {s['coverage']} | {1-a:.2f} | "
                         f"{s['mean_set_size']} | {s['singleton_rate']} |")
    L += ["", "> 覆盖显著低于目标 = exchangeability 破裂，边际保证在未见题目上失效。", "",
          "## 4. 弃权的实用增益（α=0.10, LAC）", "",
          "| 设定 | 系统 | 全量准确率 | CP 自动覆盖 | CP 自动准确率 | 增益 | naive 同覆盖准确率 |",
          "|---|---|---|---|---|---|---|"]
    for key, r in out["abstention"].items():
        nv = r.get("naive_matched_coverage", {}).get("auto_accuracy", "--")
        L.append(f"| {key} | | {r['full_accuracy']} | {r['cp_auto_coverage']} | "
                 f"{r['cp_auto_accuracy']} | {r['gain_over_full']} | {nv} |")
    L += ["", "## 5. 条件覆盖（α=0.10, LAC；单次代表性切分）", "",
          "| 设定 | 系统 | con(1) 覆盖 | inc(2) 覆盖 | 最差题目覆盖 | 题目覆盖 sd | 题目数 |",
          "|---|---|---|---|---|---|---|"]
    for key, rec in out["settings"].items():
        s = rec["scores"]["lac"]["0.1"]
        cc, gc = s["class_conditional"], s["group_conditional"]
        L.append(f"| {key} | | {cc.get('1', {}).get('coverage', '--')} | "
                 f"{cc.get('2', {}).get('coverage', '--')} | "
                 f"{gc['min_group_coverage']} | {gc['group_coverage_sd']} | "
                 f"{gc['n_groups']} |")
    L += ["", "> 边际覆盖达标但某些类别/题目显著低于目标 = 保证在子群上不成立。", "",
          "## 6. dev 校准 → test（真实部署；题目级偏移最严重）", "",
          "| 设定 | 系统 | dev n | test n | score | α | 覆盖 | 目标 | 平均集合大小 | 单元素率 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key, rec in out["shift_dev"].items():
        for m in SCORES:
            for a in ALPHAS:
                s = rec["scores"][m][str(a)]
                L.append(f"| {key} | | {rec['n_calib']} | {rec['n_test']} | {m} | {a} | "
                         f"{s['coverage']} | {1-a:.2f} | {s['mean_set_size']} | "
                         f"{s['singleton_rate']} |")
    L += ["", "> SciEntsBank UQ/UD 的题目与 train **零重叠**，是 exchangeability 破得最彻底的场景。", "",
          "## 7. 零信息 sanity（打乱 prob 与样本的对应）", "",
          "| 设定 | ECE 原始 | ECE 打乱 | 准确率 原始 | 准确率 打乱 | 阈值弃权准确率 原始 | 打乱 |",
          "|---|---|---|---|---|---|---|"]
    for key, s in out["sanity"].items():
        L.append(f"| {key} | {s['ece_orig']} | {s['ece_shuffled']} | "
                 f"{s['acc_orig']} | {s['acc_shuffled']} | "
                 f"{s['abstain_acc_orig']} | {s['abstain_acc_shuffled']} |")
    L += ["", "> CP 的边际覆盖对任意 prob 都成立（定理），故不用覆盖率做 sanity；"
          "这里验证校准与弃权准确率确实依赖 prob 的信息量。", "",
          "## 8. 限制", "",
          "- 本轮只用已落盘概率，CP 是后处理包装器；未做题目级分层/重加权修复。",
          "- 少题目设定（Beetle/UQ 仅 8 题）的 group-conditional 覆盖本身波动大。",
          "- dev 校准下 LAC 无随机性，多次切分结果相同；APS 因随机化有波动。",
          "- 尚无 7B 生成式主干结果（下载/推理另线进行）。", ""]
    (REPORTS / "conformal_baseline.md").write_text("\n".join(L), encoding="utf-8")

    # 摘要
    print("=== iid 覆盖（α=0.10, LAC）===")
    for key, rec in out["settings"].items():
        s = rec["scores"]["lac"]["0.1"]
        print(f"  {key:32s} cov={s['coverage']:.4f} size={s['mean_set_size']:.3f} "
              f"singleton={s['singleton_rate']:.3f} inc&con={s['inc_con_both_rate']:.3f}")
    print("=== 偏移（UA→*, α=0.10, LAC）===")
    for key, rec in out["shift"].items():
        s = rec["scores"]["lac"]["0.1"]
        print(f"  {key:40s} cov={s['coverage']:.4f} (target 0.90)")
    print("=== ECE ===")
    for key, c in out["calibration"].items():
        print(f"  {key:32s} acc={c['accuracy']:.4f} conf={c['mean_conf']:.4f} "
              f"gap={c['maxprob_gap']:+.4f} ece={c['ece']:.4f}")
    print(f"\n-> {REPORTS / 'conformal_baseline.md'}")
    print(f"-> {REPORTS / 'conformal_baseline.json'}")


if __name__ == "__main__":
    main()
