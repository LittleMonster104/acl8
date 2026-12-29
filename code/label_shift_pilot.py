#!/usr/bin/env python3
"""离线 pilot：测试时无标签自适应能否恢复跨题目/跨域的性能（零训练）。

新研究问题的可行性判据
------------------------
前 15 条路径全部在「训练时」改动（损失 / 主干 / 输入 / 范式），
没有任何一条碰过「部署时、无目标域标签」的适配。公开 SRA 基准自带
官方定义的偏移轴：UA（见过的题目）→ UQ（未见题目）→ UD（未见域），
且 SciEntsBank UQ 的 F1 只有 0.35。本脚本检验其中可由
**类别先验偏移（label shift）** 解释与恢复的部分。

只用已落盘的 preds.npz（含 5 类 softmax 概率）与 train.parquet 的标签分布，
不训练、不产生任何新标注、不构建数据集。

方法：Saerens–Latinne–Decaestecker EM 先验校正
    p_t(y|x) ∝ p_s(y|x) · π_t(y) / π_s(y)
    π_t ← mean_x p_t(y|x)   （迭代至收敛）
π_s 来自公开 train 标签频率，π_t 由**无标签测试批次**估计。

对照臂（隔离"是不是只要动了 logits 就有增益"）：
  none          原始 argmax
  em            EM 无标签估计先验
  oracle_prior  用测试集真实标签频率（上界，仅作诊断，不可用）
  random_prior  20 次 Dirichlet 随机先验（零信息对照）
  temp          dev 集温度缩放（隔离"校准问题"而非"先验问题"）

产出 reports/label_shift_pilot.md / .json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
DATA = ROOT / "data" / "public" / "sra"
REPORTS = ROOT / "reports"
LABELS = 5
EPS = 1e-6

SETTINGS = [
    ("beetle", "test_ua"), ("beetle", "test_uq"),
    ("scientsbank", "test_ua"), ("scientsbank", "test_uq"),
    ("scientsbank", "test_ud"),
]


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_score(y, p, labels=list(range(LABELS)), average="macro", zero_division=0))


def swap_rate(y: np.ndarray, p: np.ndarray) -> float:
    """inc(2)/con(1) 真实样本中被互换（1↔2）的比例。"""
    sel = np.isin(y, [1, 2])
    if sel.sum() == 0:
        return float("nan")
    return float(np.mean(p[sel] != y[sel]))


def em_prior(prob: np.ndarray, pi_s: np.ndarray, iters: int = 200, tol: float = 1e-9):
    pi = pi_s.copy()
    for _ in range(iters):
        post = prob * (pi / pi_s)[None, :]
        post /= np.clip(post.sum(1, keepdims=True), EPS, None)
        new = post.mean(0)
        if np.max(np.abs(new - pi)) < tol:
            pi = new
            break
        pi = new
    post = prob * (pi / pi_s)[None, :]
    post /= np.clip(post.sum(1, keepdims=True), EPS, None)
    return post, pi


def adjusted(prob: np.ndarray, pi_s: np.ndarray, pi_t: np.ndarray) -> np.ndarray:
    post = prob * (pi_t / pi_s)[None, :]
    return post / np.clip(post.sum(1, keepdims=True), EPS, None)


def temperature(prob: np.ndarray, t: float) -> np.ndarray:
    logp = np.log(np.clip(prob, EPS, None)) / t
    e = np.exp(logp - logp.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def best_temp(dev_prob: np.ndarray, dev_y: np.ndarray) -> float:
    grid = np.linspace(0.5, 3.0, 51)
    nll = []
    for t in grid:
        p = temperature(dev_prob, t)
        nll.append(-np.log(np.clip(p[np.arange(len(dev_y)), dev_y], EPS, None)).mean())
    return float(grid[int(np.argmin(nll))])


def discover() -> dict:
    out: dict = defaultdict(dict)
    pat = re.compile(r"^v4-(beetle|scientsbank)-(ua|uq|ud)-base-s(\d)$")
    for d in EXPS.glob("v4-*"):
        m = pat.match(d.name)
        if m and (d / "preds.npz").exists():
            out[(m.group(1), m.group(2))][int(m.group(3))] = d.name
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        args.n_random = 5

    found = discover()
    rng = np.random.default_rng(20261109)
    out: dict = {"note": "零训练离线 pilot；仅用已落盘 softmax 概率与公开 train 标签频率",
                 "settings": {}}
    rows = []

    for corpus, split in SETTINGS:
        short = split.replace("test_", "")
        seeds = found.get((corpus, short), {})
        if not seeds:
            continue
        tr = pd.read_parquet(DATA / corpus / "train.parquet")
        pi_s = np.zeros(LABELS)
        vc = tr["label"].value_counts().sort_index()
        for k, v in vc.items():
            pi_s[int(k)] = v
        pi_s = np.clip(pi_s / pi_s.sum(), EPS, None)
        pi_s /= pi_s.sum()

        per_seed = []
        for s in sorted(seeds):
            d = np.load(EXPS / seeds[s] / "preds.npz", allow_pickle=False)
            y, prob = d["y_true"].astype(int), d["prob"].astype(float)
            if "dev_prob" not in d:
                continue
            dev_prob, dev_y = d["dev_prob"].astype(float), d["dev_y_true"].astype(int)
            pi_true = np.zeros(LABELS)
            for k in range(LABELS):
                pi_true[k] = max((y == k).sum(), 0)
            pi_true = np.clip(pi_true / pi_true.sum(), EPS, None)
            pi_true /= pi_true.sum()

            def report(name, post):
                pred = post.argmax(1)
                return {"arm": name, "f1": round(macro_f1(y, pred), 4),
                        "swap": round(swap_rate(y, pred), 4)}

            arms = [report("none", prob)]
            post_em, pi_em = em_prior(prob, pi_s)
            arms.append(report("em", post_em))
            arms.append(report("oracle_prior", adjusted(prob, pi_s, pi_true)))
            t = best_temp(dev_prob, dev_y)
            arms.append(report("temp", temperature(prob, t)))
            rnd_f1 = []
            for _ in range(args.n_random):
                rp = rng.dirichlet(np.ones(LABELS) * 0.5)
                rnd_f1.append(macro_f1(y, adjusted(prob, pi_s, rp).argmax(1)))
            arms.append({"arm": "random_prior", "f1": round(float(np.mean(rnd_f1)), 4),
                         "swap": None, "random_sd": round(float(np.std(rnd_f1, ddof=1)), 4)})
            per_seed.append({
                "seed": s, "arms": arms,
                "pi_source": [round(x, 3) for x in pi_s],
                "pi_em": [round(x, 3) for x in pi_em],
                "pi_true": [round(x, 3) for x in pi_true],
                "best_temp": round(t, 2),
            })

        if not per_seed:
            continue
        byarm = defaultdict(list)
        for ps in per_seed:
            for a in ps["arms"]:
                byarm[a["arm"]].append(a["f1"])
        summary = {k: {"mean": round(float(np.mean(v)), 4),
                       "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None,
                       "n": len(v)} for k, v in byarm.items()}
        em = summary["em"]["mean"]
        none = summary["none"]["mean"]
        rnd = summary["random_prior"]["mean"]
        rec = {
            "corpus": corpus, "split": split, "n_answers": None,
            "n_seeds": len(per_seed), "summary": summary,
            "delta_em_vs_none": round(em - none, 4),
            "delta_em_vs_random": round(em - rnd, 4),
            "delta_oracle_vs_none": round(summary["oracle_prior"]["mean"] - none, 4),
            "per_seed": per_seed,
        }
        # n_answers
        d = np.load(EXPS / seeds[min(seeds)] / "preds.npz", allow_pickle=False)
        rec["n_answers"] = int(len(d["y_true"]))
        out["settings"][f"{corpus}/{split}"] = rec
        rows.append(rec)

    # 判据：EM 必须在未见题目/未见域上稳定优于 none 与 random_prior
    shifted = [r for r in rows if r["split"] in ("test_uq", "test_ud")]
    seen = [r for r in rows if r["split"] == "test_ua"]
    out["verdict"] = {
        "n_shifted_settings": len(shifted),
        "n_em_beats_none": sum(r["delta_em_vs_none"] > 0 for r in shifted),
        "n_em_beats_random": sum(r["delta_em_vs_random"] > 0 for r in shifted),
        "mean_delta_shifted": round(float(np.mean([r["delta_em_vs_none"] for r in shifted])), 4)
        if shifted else None,
        "mean_delta_seen": round(float(np.mean([r["delta_em_vs_none"] for r in seen])), 4)
        if seen else None,
    }

    (REPORTS / "label_shift_pilot.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# 测试时无标签自适应：可行性 pilot（零训练）", "",
         "方法：Saerens–Latinne–Decaestecker EM 类别先验校正；"
         "π_s 来自公开 train 标签频率，π_t 由**无标签测试批次**估计。", "",
         "对照：`none` 原始 argmax / `em` 无标签 EM / `oracle_prior` 测试集真实先验（上界，不可用）/ "
         "`temp` dev 温度缩放 / `random_prior` Dirichlet 随机先验（零信息）。", "",
         "| 设定 | seeds | 答案数 | none F1 | EM F1 | EM−none | EM−random | oracle−none | temp F1 | random F1 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["summary"]
        L.append(f"| {r['corpus']}/{r['split']} | {r['n_seeds']} | {r['n_answers']} | "
                 f"{s['none']['mean']:.4f} | {s['em']['mean']:.4f} | "
                 f"{r['delta_em_vs_none']:+.4f} | {r['delta_em_vs_random']:+.4f} | "
                 f"{r['delta_oracle_vs_none']:+.4f} | {s['temp']['mean']:.4f} | "
                 f"{s['random_prior']['mean']:.4f} |")
    v = out["verdict"]
    L += ["", "## 汇总", "",
          f"- 未见题目/未见域设定 {v['n_shifted_settings']} 个：EM 优于 none 的有 "
          f"**{v['n_em_beats_none']}** 个，优于零信息随机先验的有 **{v['n_em_beats_random']}** 个。",
          f"- 偏移设定平均 ΔF1 = **{v['mean_delta_shifted']:+.4f}**；"
          f"已见题目设定平均 ΔF1 = **{v['mean_delta_seen']:+.4f}**（应接近 0，否则是伤害而非适配）。", "",
          "## 限制", "",
          "- 本 pilot 只检验 label shift 这一个机制；若 EM 无增益，"
          "不代表测试时自适应整体无效（还可做熵最小化 / 伪标签 / 特征对齐），"
          "但说明最简单的先验解释不成立。",
          "- `oracle_prior` 用了测试标签，只作上界诊断，绝不进入任何论文结论。",
          "- 全部数字来自已落盘的 5 类 softmax 概率，无重训练。", ""]
    (REPORTS / "label_shift_pilot.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(out["verdict"], ensure_ascii=False, indent=2))
    for r in rows:
        s = r["summary"]
        print(f"{r['corpus']}/{r['split']}: none={s['none']['mean']:.4f} "
              f"em={s['em']['mean']:.4f} rand={s['random_prior']['mean']:.4f} "
              f"oracle={s['oracle_prior']['mean']:.4f}")
    print(f"\n-> {REPORTS / 'label_shift_pilot.md'}")


if __name__ == "__main__":
    main()
