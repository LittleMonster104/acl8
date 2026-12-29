#!/usr/bin/env python3
"""W3 外部验证：把「题目级偏移 → 覆盖失效」推广到 MNLI（公开数据、本地模型）。

为什么能作为外部验证
--------------------
MNLI 官方 train 里每个 premise 平均带 3 条 hypothesis（entail / neutral /
contradiction），与 SRA「同一道题下几十条学生答案」是同构的分组结构；
neutral / contradiction 也是另一对经典难分标签。按 premise 划分
seen（校准）→ unseen（测试），即可复刻 UA→UQ 的偏移轴，
且不新建数据集、不下载新模型、只用公开的 mnli_train.parquet。

注意标签顺序
------------
GLUE MNLI parquet: 0=entailment, 1=neutral, 2=contradiction
本地 roberta-large-mnli id2label: 0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT
⇒ 取模型输出后按 [2,1,0] 重排回 parquet 顺序。

产出 reports/mnli_external.md / .json
用法：python3 code/mnli_external.py --n-premise 2000 --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
TMP = ROOT / ".tmp"
if not TMP.is_dir():
    TMP.mkdir(parents=True)
os.environ["TMPDIR"] = str(TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)
sys.path.insert(0, str(ROOT / "code"))

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = ROOT / "data" / "public" / "nli" / "mnli_train.parquet"
MODEL = ROOT / "models" / "roberta-large-mnli"
ORDER = [2, 1, 0]          # 模型输出 → parquet 标签顺序
K = 3
ALPHA = 0.10


def mf1(y, p):
    return float(f1_score(y, p, labels=list(range(K)), average="macro", zero_division=0))


from conformal_baseline import qhat


def conformal(prob, y, q):
    sets = (1.0 - prob) <= q
    return {"coverage": round(float(sets[np.arange(len(y)), y].mean()), 4),
            "set_size": round(float(sets.sum(1).mean()), 4),
            "singleton": round(float((sets.sum(1) == 1).mean()), 4)}


def class_cov(prob, y, q):
    sets = (1.0 - prob) <= q
    return {str(k): round(float(sets[y == k, k].mean()), 4)
            for k in range(K) if (y == k).sum() >= 5}


def ece(prob, y, bins=10):
    conf, pred = prob.max(1), prob.argmax(1)
    corr = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for i in range(bins):
        sel = (conf > edges[i]) & (conf <= edges[i + 1])
        if sel.sum():
            err += sel.sum() * abs(corr[sel].mean() - conf[sel].mean())
    return {"ece": round(err / len(y), 4), "accuracy": round(float(corr.mean()), 4),
            "mean_conf": round(float(conf.mean()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-premise", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    args = ap.parse_args()

    t0 = time.time()
    d = pd.read_parquet(DATA)
    premises = d["premise"].drop_duplicates().head(args.n_premise).tolist()
    sub = d[d["premise"].isin(premises)].reset_index(drop=True)
    print(f"[mnli] {len(sub)} rows / {len(premises)} premises", flush=True)

    tok = AutoTokenizer.from_pretrained(str(MODEL))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL)).to(args.device).eval()
    probs = []
    for i in range(0, len(sub), args.bs):
        ch = sub.iloc[i:i + args.bs]
        enc = tok(list(ch["premise"].astype(str)), list(ch["hypothesis"].astype(str)),
                  return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len).to(args.device)
        with torch.no_grad():
            lg = model(**enc).logits.float()
        p = torch.softmax(lg, dim=-1).cpu().numpy()[:, ORDER]
        probs.append(p)
        if (i // args.bs) % 40 == 0:
            print(f"  {min(i+args.bs,len(sub))}/{len(sub)}", flush=True)
    P = np.concatenate(probs, axis=0).astype(np.float32)
    Y = sub["label"].to_numpy().astype(np.int64)
    Q = sub["premise"].to_numpy().astype(str)
    print(f"[mnli] forward done {time.time()-t0:.1f}s | prob sum ok "
          f"{np.allclose(P.sum(1),1,atol=1e-3)}", flush=True)

    rng = np.random.default_rng(20261109)
    perm = rng.permutation(premises)
    n_cal = int(len(perm) * 0.6)
    p_cal, p_test = set(perm[:n_cal]), set(perm[n_cal:])
    cal_mask = np.array([q in p_cal for q in Q])
    tst_mask = ~cal_mask

    out: dict = {"n_rows": int(len(sub)), "n_premise": len(premises),
                 "n_cal_premise": n_cal, "n_test_premise": len(perm) - n_cal,
                 "n_cal_rows": int(cal_mask.sum()), "n_test_rows": int(tst_mask.sum()),
                 "alpha": ALPHA, "model": "roberta-large-mnli", "device": args.device,
                 "note": "GLUE MNLI public train；按 premise 整组划分，零自建数据"}

    Pc, Yc = P[cal_mask], Y[cal_mask]
    Pt, Yt, Qt = P[tst_mask], Y[tst_mask], Q[tst_mask]

    # 1. iid：校准集内部切分（应达 0.90）
    iid = []
    for r in range(20):
        idx = rng.permutation(len(Yc))
        a, b = idx[:len(Yc)//2], idx[len(Yc)//2:]
        q = qhat((1.0 - Pc[a])[np.arange(len(a)), Yc[a]], ALPHA)
        iid.append(conformal(Pc[b], Yc[b], q)["coverage"])
    out["iid"] = {"coverage_mean": round(float(np.mean(iid)), 4),
                  "coverage_sd": round(float(np.std(iid, ddof=1)), 4),
                  "n_splits": len(iid), "target": 1 - ALPHA}

    # 2. 题目级偏移：P_cal 校准 → P_test
    q = qhat((1.0 - Pc)[np.arange(len(Yc)), Yc], ALPHA)
    out["shift"] = conformal(Pt, Yt, q)
    out["shift"]["class_cov"] = class_cov(Pt, Yt, q)
    out["shift"]["ece"] = ece(Pt, Yt)
    out["shift"]["f1"] = round(mf1(Yt, Pt.argmax(1)), 4)
    out["iid"]["class_cov"] = class_cov(Pc, Yc, qhat((1.0-Pc)[np.arange(len(Yc)), Yc], ALPHA))

    # 3. 聚类设计效应：答案级 vs premise 级 bootstrap（macro-F1）
    def boot(groups, n_boot=1000):
        vals = []
        for _ in range(n_boot):
            if groups is None:
                idx = rng.integers(0, len(Yt), len(Yt))
            else:
                pick = rng.integers(0, len(groups), len(groups))
                idx = np.concatenate([groups[j] for j in pick])
            vals.append(mf1(Yt[idx], Pt[idx].argmax(1)))
        return float(np.std(vals, ddof=1)), (float(np.percentile(vals, 2.5)),
                                             float(np.percentile(vals, 97.5)))
    grp = [np.flatnonzero(Qt == g) for g in np.unique(Qt)]
    sd_iid, ci_iid = boot(None)
    sd_cl, ci_cl = boot(grp)
    out["design"] = {"iid_sd": round(sd_iid, 4), "cluster_sd": round(sd_cl, 4),
                     "width_ratio": round((ci_cl[1]-ci_cl[0])/(ci_iid[1]-ci_iid[0]), 3),
                     "design_effect": round(((ci_cl[1]-ci_cl[0])/(ci_iid[1]-ci_iid[0]))**2, 3),
                     "n_groups": len(grp), "mean_group": round(len(Yt)/len(grp), 2),
                     "point_f1": round(mf1(Yt, Pt.argmax(1)), 4)}

    # 4. group-conditional coverage（按 premise）
    sets = (1.0 - Pt) <= q
    gc = [float(sets[idx, Yt[idx]].mean()) for idx in grp]
    out["group_coverage"] = {"min": round(float(np.min(gc)), 4),
                             "p10": round(float(np.percentile(gc, 10)), 4),
                             "sd": round(float(np.std(gc, ddof=1)), 4),
                             "n_groups": len(gc)}
    (REPORTS / "mnli_external.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W3 外部验证 — MNLI 上的题目级偏移与覆盖失效", "",
         f"数据：公开 `mnli_train.parquet` 前 {len(premises)} 个 premise（{len(sub)} 条）；"
         "模型：本地 `roberta-large-mnli`；按 premise **整组**划分校准/测试。", "",
         f"α={ALPHA}，目标覆盖 {1-ALPHA:.2f}。", "",
         "| 指标 | 值 | 读法 |", "|---|---|---|",
         f"| iid 校准覆盖（20 次切分） | {out['iid']['coverage_mean']:.4f}±{out['iid']['coverage_sd']:.4f} | 应≈0.90 |",
         f"| **premise 偏移后覆盖** | **{out['shift']['coverage']:.4f}** | 低于目标即 exchangeability 破裂 |",
         f"| 偏移后平均集合大小 | {out['shift']['set_size']:.4f} | |",
         f"| 偏移后 ECE | {out['shift']['ece']['ece']:.4f} | 过度自信程度 |",
         f"| 偏移后 macro-F1 | {out['shift']['f1']:.4f} | |",
         f"| 答案级 bootstrap sd | {out['design']['iid_sd']:.4f} | |",
         f"| **premise 聚类 bootstrap sd** | **{out['design']['cluster_sd']:.4f}** | |",
         f"| CI 宽度比 / 设计效应 | {out['design']['width_ratio']} / {out['design']['design_effect']} | 聚类导致的信息量折损 |",
         f"| 最差 premise 覆盖 | {out['group_coverage']['min']:.4f} | 边际数字掩盖子群 |",
         "", "## 类条件覆盖（neutral=1 / contradiction=2 为难分对）", "",
         "| 设定 | entailment | neutral | contradiction |", "|---|---|---|---|"]
    for name, cc in [("iid", out["iid"]["class_cov"]), ("shift", out["shift"]["class_cov"])]:
        L.append(f"| {name} | {cc.get('0','--')} | {cc.get('1','--')} | {cc.get('2','--')} |")
    L += ["", "## 限制", "",
          "- `roberta-large-mnli` 在 MNLI train 上微调过，因此 seen/unseen premise 对模型"
          "并非严格「未训练」；本验证测的是 **score 分布随 premise 分组漂移**导致的"
          "conformal 保证失效，不是模型泛化能力。",
          "- 只取前 2,000 个 premise，属公开数据的固定子集，未做任何新标注。",
          "- 若覆盖未退化，这是有效的负结果：说明该现象需要更强的语义偏移"
          "（SRA 的 unseen question / unseen domain），不能泛化到 MNLI 的 premise 级划分。", ""]
    (REPORTS / "mnli_external.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["iid", "shift", "design", "group_coverage"]},
                     ensure_ascii=False, indent=2), flush=True)
    print(f"TOTAL {time.time()-t0:.1f}s -> {REPORTS/'mnli_external.md'}", flush=True)


if __name__ == "__main__":
    main()
