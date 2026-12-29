#!/usr/bin/env python3
"""D-layer external validation: MNLI's official matched -> mismatched domain shift.

Why this is a genuine shift (unlike the earlier premise-group check)
--------------------------------------------------------------------
GLUE/MNLI train contains five genres.  The official ``validation_mismatched``
split is drawn from genres absent from train, so a backbone fine-tuned on MNLI
train has never seen those genres.  Calibrating on ``validation_matched`` and
testing on ``validation_mismatched`` is therefore the NLI analogue of the SAG
unseen-domain axis, using only published splits and a local model.

Design (criteria fixed before running, not adjusted afterwards)
-------------------------------------------------------------
  iid      : 20 random 50/50 splits inside validation_matched   -> should hit 0.90
  shift    : calibrate on 10% (and 50%) of matched, test on ALL mismatched
  reverse  : calibrate on 10% of mismatched, test on ALL matched
  premise  : negative control, group-disjoint split inside matched (old design)
  Every condition reports coverage WITH set size, singleton rate and ECE.

Verdict rule (pre-registered):
  degraded = shift_mean < 0.90 - 2*iid_sd AND shift_mean < iid_mean - 0.01
Anything else is reported as no marginal degradation, without reinterpretation.

Outputs: reports/mnli_genre_shift.{json,md}, experiments/mnli_genre/probs.npz
Usage:   python3 code/mnli_genre_shift.py --device mps
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
EXPS = ROOT / "experiments" / "mnli_genre"
TMP = ROOT / ".tmp"
for d in (EXPS, TMP):
    if not d.is_dir():
        d.mkdir(parents=True)
os.environ["TMPDIR"] = str(TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = ROOT / "data" / "public" / "nli"
MODEL = ROOT / "models" / "roberta-large-mnli"
ORDER = [2, 1, 0]  # model [con, neu, ent] -> parquet [ent, neu, con]
K, ALPHA, BINS = 3, 0.10, 10
SEED = 20261111


from conformal_baseline import qhat


def summarise(prob: np.ndarray, y: np.ndarray, q: float) -> dict:
    sets = (1.0 - prob) <= q
    sizes = sets.sum(1)
    conf, pred = prob.max(1), prob.argmax(1)
    corr = (pred == y).astype(float)
    edges = np.linspace(0, 1, BINS + 1)
    ece = 0.0
    for i in range(BINS):
        sel = (conf > edges[i]) & (conf <= edges[i + 1])
        if sel.sum():
            ece += sel.sum() * abs(corr[sel].mean() - conf[sel].mean())
    return {
        "coverage": round(float(sets[np.arange(len(y)), y].mean()), 4),
        "set_size": round(float(sizes.mean()), 4),
        "singleton": round(float((sizes == 1).mean()), 4),
        "full_set": round(float((sizes == K).mean()), 4),
        "ece": round(float(ece / len(y)), 4),
        "accuracy": round(float(corr.mean()), 4),
        "mean_conf": round(float(conf.mean()), 4),
        "macro_f1": round(float(f1_score(y, pred, labels=list(range(K)),
                                          average="macro", zero_division=0)), 4),
        "class_cov": {str(k): round(float(sets[y == k, k].mean()), 4)
                      for k in range(K) if (y == k).sum() >= 5},
    }


def mean_sd(rows: list[dict], key: str) -> tuple[float, float]:
    v = np.array([r[key] for r in rows], dtype=float)
    return round(float(v.mean()), 4), round(float(v.std(ddof=1)), 4)


def embed(df: pd.DataFrame, tok, model, device: str, bs: int, max_len: int) -> np.ndarray:
    out = []
    for i in range(0, len(df), bs):
        ch = df.iloc[i:i + bs]
        enc = tok(list(ch["premise"].astype(str)), list(ch["hypothesis"].astype(str)),
                  return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(device)
        with torch.no_grad():
            lg = model(**enc).logits.float()
        out.append(torch.softmax(lg, dim=-1).cpu().numpy()[:, ORDER])
        if (i // bs) % 40 == 0:
            print(f"  {min(i + bs, len(df))}/{len(df)}", flush=True)
    return np.concatenate(out, axis=0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=128)
    args = ap.parse_args()
    t0 = time.time()

    dm = pd.read_parquet(DATA / "mnli_validation_matched.parquet")
    dx = pd.read_parquet(DATA / "mnli_validation_mismatched.parquet")
    print(f"[data] matched={len(dm)} mismatched={len(dx)}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(MODEL))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL)).to(args.device).eval()
    Pm = embed(dm, tok, model, args.device, args.bs, args.max_len)
    Px = embed(dx, tok, model, args.device, args.bs, args.max_len)
    Ym = dm["label"].to_numpy().astype(np.int64)
    Yx = dx["label"].to_numpy().astype(np.int64)
    Qm = dm["premise"].to_numpy().astype(str)
    np.savez(EXPS / "probs.npz", Pm=Pm, Ym=Ym, Qm=Qm, Px=Px, Yx=Yx)
    print(f"[forward] done {time.time()-t0:.1f}s | prob sums ok "
          f"{np.allclose(Pm.sum(1),1,atol=1e-3) and np.allclose(Px.sum(1),1,atol=1e-3)}",
          flush=True)

    rng = np.random.default_rng(SEED)
    nm = len(Ym)
    out: dict = {
        "data": {"matched": int(len(dm)), "mismatched": int(len(dx)),
                 "source": "GLUE/nyu-mll glue mnli validation_matched / validation_mismatched",
                 "note": "official splits; mismatched genres are absent from MNLI train"},
        "model": "roberta-large-mnli (local, fine-tuned on MNLI train)",
        "alpha": ALPHA, "target": 1 - ALPHA, "seed": SEED, "device": args.device,
    }

    # 1. iid control inside matched
    iid = []
    for _ in range(20):
        idx = rng.permutation(nm)
        a, b = idx[:nm // 2], idx[nm // 2:]
        q = qhat((1.0 - Pm[a])[np.arange(len(a)), Ym[a]], ALPHA)
        iid.append(summarise(Pm[b], Ym[b], q))
    m, sd = mean_sd(iid, "coverage")
    out["iid"] = {"coverage_mean": m, "coverage_sd": sd, "n_splits": 20,
                  "full": iid[-1]}

    # 2. official domain shift, two calibration fractions
    out["shift"] = {}
    for frac in (0.10, 0.50):
        rows = []
        for _ in range(20):
            idx = rng.permutation(nm)
            a = idx[:int(nm * frac)]
            q = qhat((1.0 - Pm[a])[np.arange(len(a)), Ym[a]], ALPHA)
            rows.append(summarise(Px, Yx, q))
        c, s = mean_sd(rows, "coverage")
        out["shift"][f"cal_{int(frac*100)}"] = {
            "coverage_mean": c, "coverage_sd": s, "n_splits": 20,
            "n_cal": int(nm * frac), "full": rows[-1]}

    # 3. reverse control
    nx = len(Yx)
    rev = []
    for _ in range(20):
        idx = rng.permutation(nx)
        a = idx[:int(nx * 0.10)]
        q = qhat((1.0 - Px[a])[np.arange(len(a)), Yx[a]], ALPHA)
        rev.append(summarise(Pm, Ym, q))
    c, s = mean_sd(rev, "coverage")
    out["reverse"] = {"coverage_mean": c, "coverage_sd": s, "n_splits": 20,
                      "full": rev[-1]}

    # 4. negative control: premise-group split inside matched (old W3 design)
    premises = np.unique(Qm)
    perm = rng.permutation(premises)
    cal_g = set(perm[:int(len(perm) * 0.6)])
    cal_mask = np.array([g in cal_g for g in Qm])
    q = qhat((1.0 - Pm[cal_mask])[np.arange(cal_mask.sum()), Ym[cal_mask]], ALPHA)
    out["premise_control"] = summarise(Pm[~cal_mask], Ym[~cal_mask], q)
    out["premise_control"]["n_cal_premise"] = int(len(cal_g))
    out["premise_control"]["n_test_premise"] = int(len(premises) - len(cal_g))

    # 5. cluster bootstrap design effect on mismatched (premise clusters)
    def boot_sd(groups, n_boot=1000):
        vals = []
        for _ in range(n_boot):
            if groups is None:
                idx = rng.integers(0, len(Yx), len(Yx))
            else:
                pick = rng.integers(0, len(groups), len(groups))
                idx = np.concatenate([groups[j] for j in pick])
            vals.append(f1_score(Yx[idx], Px[idx].argmax(1),
                                 labels=list(range(K)), average="macro",
                                 zero_division=0))
        return float(np.std(vals, ddof=1)), (float(np.percentile(vals, 2.5)),
                                             float(np.percentile(vals, 97.5)))
    Qx = dx["premise"].to_numpy().astype(str)
    grp = [np.flatnonzero(Qx == g) for g in np.unique(Qx)]
    sd_i, ci_i = boot_sd(None)
    sd_c, ci_c = boot_sd(grp)
    wi, wc = ci_i[1] - ci_i[0], ci_c[1] - ci_c[0]
    out["design"] = {"iid_sd": round(sd_i, 4), "cluster_sd": round(sd_c, 4),
                     "width_ratio": round(wc / wi, 3),
                     "design_effect": round((wc / wi) ** 2, 3),
                     "n_groups": len(grp),
                     "mean_group": round(len(Yx) / len(grp), 2)}

    # pre-registered verdict
    sm = out["shift"]["cal_10"]["coverage_mean"]
    degraded = bool(sm < 0.90 - 2 * sd and sm < m - 0.01)
    out["verdict"] = {
        "marginal_coverage_degrades": degraded,
        "rule": "shift_mean < 0.90 - 2*iid_sd AND shift_mean < iid_mean - 0.01",
        "shift_minus_iid": round(sm - m, 4),
        "iid_sd": sd,
        "note": "fixed before running; no post-hoc reinterpretation",
    }
    (REPORTS / "mnli_genre_shift.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    def row(name, d):
        return (f"| {name} | {d['coverage']:.4f} | {d['set_size']:.4f} | "
                f"{d['singleton']:.4f} | {d['ece']:.4f} | {d['macro_f1']:.4f} |")

    L = ["# D 层外部验证：MNLI 官方 matched → mismatched 域偏移", "",
         "数据：GLUE `nyu-mll/glue` 的官方 `validation_matched` "
         f"({len(dm)} 条) 与 `validation_mismatched` ({len(dx)} 条)，均为公开 split；"
         "mismatched 的 genre 不在 MNLI train 的 5 个 genre 中。",
         f"模型：本地 `roberta-large-mnli`（在 MNLI train 上微调）。α={ALPHA}，"
         f"目标覆盖 {1-ALPHA:.2f}，seed={SEED}，设备 {args.device}。", "",
         "## 主结果（覆盖始终与集合效率、ECE 成对报告）", "",
         "| 设定 | 覆盖 | 平均 \\|C\\| | 单元素率 | ECE | macro-F1 |",
         "|---|---|---|---|---|---|",
         row("iid（matched 内部 20 次切分，最后一次）", iid[-1]),
         row("matched 10% 校准 → mismatched", out["shift"]["cal_10"]["full"]),
         row("matched 50% 校准 → mismatched", out["shift"]["cal_50"]["full"]),
         row("反向：mismatched 10% 校准 → matched", rev[-1]),
         row("负对照：matched 内按 premise 整组划分", out["premise_control"]),
         "", "## 多次校准抽样的均值 ± sd", "",
         "| 设定 | 覆盖均值 | 覆盖 sd | 重复次数 |", "|---|---|---|---|",
         f"| iid | {m:.4f} | {sd:.4f} | 20 |",
         f"| matched 10% → mismatched | {out['shift']['cal_10']['coverage_mean']:.4f} "
         f"| {out['shift']['cal_10']['coverage_sd']:.4f} | 20 |",
         f"| matched 50% → mismatched | {out['shift']['cal_50']['coverage_mean']:.4f} "
         f"| {out['shift']['cal_50']['coverage_sd']:.4f} | 20 |",
         f"| 反向 | {out['reverse']['coverage_mean']:.4f} | {out['reverse']['coverage_sd']:.4f} | 20 |",
         "", "## 类条件覆盖（1=neutral）", "",
         "| 设定 | entailment | neutral | contradiction |", "|---|---|---|---|"]
    for name, d in [("iid", iid[-1]), ("shift 10%", out["shift"]["cal_10"]["full"]),
                    ("premise 负对照", out["premise_control"])]:
        cc = d["class_cov"]
        L.append(f"| {name} | {cc.get('0','n/a')} | {cc.get('1','n/a')} | {cc.get('2','n/a')} |")
    L += ["", "## 题目（premise）聚类设计效应", "",
          f"macro-F1 的 premise 聚类 bootstrap CI 宽度比 {out['design']['width_ratio']}，"
          f"设计效应 {out['design']['design_effect']}（{out['design']['n_groups']} 个 premise，"
          f"平均每组 {out['design']['mean_group']} 条）。", "",
          "## 预先写死的判定", "",
          f"规则：`{out['verdict']['rule']}`。",
          f"`shift − iid = {out['verdict']['shift_minus_iid']:+.4f}`，"
          f"iid sd = {sd:.4f}，判定 **{'覆盖退化' if degraded else '未复现边际退化'}**。", "",
          "## 边界（不得越界）", "",
          "- 该模型在 MNLI train 上微调过，只未见过 mismatched 的 genre；本检验测的是"
          "官方定义的**未见域**上的 conformal 保证，不是模型泛化能力。",
          "- 单个已微调模型，无多 seed 训练；区间来自校准集随机重抽样，不是 seed 方差。",
          "- 使用公开 split，未新建标注、未自建数据集、未调用外部 API 或 GPU。",
          "- 若判定为未复现，须原样写进 Limitations，不得 reinterpret 为支持主结论。", ""]
    (REPORTS / "mnli_genre_shift.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "iid": out["iid"]["coverage_mean"],
                      "shift10": sm, "shift50": out["shift"]["cal_50"]["coverage_mean"],
                      "reverse": out["reverse"]["coverage_mean"],
                      "premise": out["premise_control"]["coverage"]},
                     ensure_ascii=False, indent=2), flush=True)
    print(f"TOTAL {time.time()-t0:.1f}s -> {REPORTS/'mnli_genre_shift.md'}", flush=True)


if __name__ == "__main__":
    main()
