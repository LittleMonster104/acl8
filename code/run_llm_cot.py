r"""第 15 条：自回归 LLM 的「要素覆盖推理」——与前 14 条机制不同的新范式。

前 14 条全是**编码器判别式**：RoBERTa 系 [CLS] 一次前向出 5 个 logit，
改动都落在喂什么 / 什么损失 / 什么权重。本方法换成**自回归生成式推理**：
让模型先列出参考答案的必需要素，逐条判断 COVERED / MISSING / CONTRADICTED，
再据此给标签。这直接对应 incomplete（漏要素）与 contradictory（说反了）的定义，
而不是让分类头隐式学边界。

只在 inc/con 二分类子问题上做 pilot（Beetle/UA，111+112=223 条），
因为这是全稿核心；同时给出 fine-tuned RoBERTa 在同一子集上**强制二选一**的水平作为门槛。

三个变体（隔离机制，不是调提示词）：
  direct    不给推理步骤，直接输出 B/C
  cot       三步要素覆盖推理（目标方法）
  cot_noref 同样三步但**不给参考答案**，隔离"参考要素信息"是否真被用到

预设判定门槛（写死，禁止事后放宽）：
  1. 各变体解析失败率 < 10%
  2. cot − direct 的配对 bootstrap 95% CI 下界 > 0
  3. cot − cot_noref 的配对 bootstrap 95% CI 下界 > 0
  4. cot 的 macro-F1 不低于 RoBERTa 同子集水平
  四条全过才 worth_scaling；否则 no_signal 并按纪律停止 B 路线。

全程本机、仅用公开数据、不产生新标注。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".tmp"
if not TMP.is_dir():
    TMP.mkdir(parents=True)
os.environ.setdefault("TMPDIR", str(TMP))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
tempfile.tempdir = str(TMP)
sys.path.insert(0, str(ROOT / "code"))

from cgap.data import load  # noqa: E402

REPORTS = ROOT / "reports"
EXPS = ROOT / "experiments"
MODEL = ROOT / "models" / "Qwen__Qwen2.5-1.5B-Instruct"
LAB2BIN = {1: "B", 2: "C"}          # B=contradictory, C=incomplete

SYS = "You are a science teacher grading a short student answer. Follow the instructions exactly."

DIRECT = """Decide between two categories:
B = contradictory: the student asserts something incompatible with the reference answer.
C = incomplete: the student is on topic and not wrong, but omits required information.

Question: {q}
Reference answer: {r}
Student answer: {a}

Output exactly one letter, B or C, and nothing else."""

COT = """Question: {q}
Reference answer: {r}
Student answer: {a}

Step 1. List the key facts the reference answer states, as short phrases.
Step 2. For each fact write COVERED (student states it), MISSING (student omits it),
        or CONTRADICTED (student asserts the opposite).
Step 3. Decide:
        B = contradictory if ANY fact is CONTRADICTED.
        C = incomplete if facts are only MISSING and none is CONTRADICTED.
Finish with exactly one line: VERDICT: B   or   VERDICT: C"""

COT_NOREF = """Question: {q}
Student answer: {a}

Step 1. List the key facts a complete answer to this question should state, as short phrases.
Step 2. For each fact write COVERED (student states it), MISSING (student omits it),
        or CONTRADICTED (student asserts the opposite).
Step 3. Decide:
        B = contradictory if ANY fact is CONTRADICTED.
        C = incomplete if facts are only MISSING and none is CONTRADICTED.
Finish with exactly one line: VERDICT: B   or   VERDICT: C"""

TEMPLATES = {"direct": DIRECT, "cot": COT, "cot_noref": COT_NOREF}
MAX_NEW = {"direct": 8, "cot": 200, "cot_noref": 200}


def f1_binary(y: np.ndarray, p: np.ndarray) -> float:
    out = []
    for c in (1, 2):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        d = 2 * tp + fp + fn
        out.append(2 * tp / d if d else 0.0)
    return float(np.mean(out))


def paired_ci(y, pa, pb, n_boot: int, seed: int = 0) -> dict:
    """同一重采样索引作用于两个变体，估计 f1(pb) − f1(pa) 的 95% CI。"""
    keep = (pa >= 0) & (pb >= 0)
    y, pa, pb = y[keep], pa[keep], pb[keep]
    n = len(y)
    if n < 10:
        return {"n_paired": n, "ci95": [float("nan"), float("nan")], "delta": None}
    rng = np.random.default_rng(seed)
    d = f1_binary(y, pb) - f1_binary(y, pa)
    vals = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[k] = f1_binary(y[idx], pb[idx]) - f1_binary(y[idx], pa[idx])
    ci = np.percentile(vals, [2.5, 97.5])
    p = 2.0 * min(float((vals <= 0).mean()), float((vals >= 0).mean()))
    return {"n_paired": n, "delta": round(float(d), 4),
            "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "p_boot": round(min(1.0, p), 4)}


def roberta_reference(y: np.ndarray) -> dict:
    """v4 的 RoBERTa-base 在同一 inc/con 子集上强制二选一的 5-seed 水平。"""
    vals, preds = [], {}
    for s in range(5):
        p = EXPS / f"v4-beetle-ua-base-s{s}" / "preds.npz"
        if not p.exists():
            continue
        d = np.load(p)
        yt, prob = d["y_true"], d["prob"]
        m = np.isin(yt, [1, 2])
        binary = np.where(prob[m, 1] >= prob[m, 2], 1, 2)
        vals.append(f1_binary(yt[m], binary))
        if s == 0:
            preds["y"] = yt[m]
    return {"n_seeds": len(vals), "mean": round(float(np.mean(vals)), 4) if vals else None,
            "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
            "per_seed": [round(v, 4) for v in vals]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="direct,cot,cot_noref")
    ap.add_argument("--corpus", default="beetle")
    ap.add_argument("--split", default="test_ua")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    df = load(args.corpus, args.split)
    df = df[df["label"].isin([1, 2])].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    y = df["label"].to_numpy().astype(int)
    print(f"[llm-cot] {args.corpus}/{args.split} inc/con subset n={len(y)} "
          f"dist={np.bincount(y, minlength=3)[1:].tolist()}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(MODEL))
    tok.padding_side = "left"                 # decoder-only 批量生成必须
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if args.device == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=dtype).to(args.device).eval()
    print(f"[llm-cot] Qwen2.5-1.5B-Instruct on {args.device}", flush=True)

    results, raw_samples = {}, {}
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        out = EXPS / f"llmcot-{variant}-{args.split}"
        mfile = out / "metrics.json"
        if mfile.exists() and not args.force:
            results[variant] = json.loads(mfile.read_text(encoding="utf-8"))
            print(f"[skip] {variant}", flush=True)
            continue
        tpl, max_new = TEMPLATES[variant], MAX_NEW[variant]
        preds, raws = [], []
        t0 = time.time()
        for i in range(0, len(df), args.bs):
            batch = df.iloc[i:i + args.bs]
            texts = [tok.apply_chat_template(
                [{"role": "system", "content": SYS},
                 {"role": "user", "content": tpl.format(
                     q=r["question"], r=r["reference"], a=r["answer"])}],
                tokenize=False, add_generation_prompt=True) for _, r in batch.iterrows()]
            enc = tok(texts, return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(args.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                   skip_special_tokens=True)
            for g in dec:
                raws.append(g)
                if variant == "direct":
                    m = re.search(r"[BC]", g.upper())
                    lab = 1 if (m and m.group(0) == "B") else (2 if m else -1)
                else:
                    m = re.search(r"VERDICT\s*:\s*([BC])", g.upper())
                    if not m:
                        hits = re.findall(r"\b([BC])\b", g.upper())
                        m = None
                        lab = (1 if hits[-1] == "B" else 2) if hits else -1
                    else:
                        lab = 1 if m.group(1) == "B" else 2
                preds.append(lab)
            if (i // args.bs) % 10 == 0:
                print(f"  {variant} {min(i + args.bs, len(df))}/{len(df)} "
                      f"{time.time() - t0:.0f}s", flush=True)
        p = np.asarray(preds, dtype=int)
        ok = p >= 0
        rec = {
            "variant": variant, "n": int(len(df)), "n_parsed": int(ok.sum()),
            "parse_fail_rate": round(float((~ok).mean()), 4),
            "macro_f1_inc_con": round(f1_binary(y[ok], p[ok]), 4) if ok.any() else None,
            "accuracy_inc_con": round(float((p[ok] == y[ok]).mean()), 4) if ok.any() else None,
            "seconds": round(time.time() - t0, 1),
            "max_new_tokens": max_new, "template": tpl,
        }
        if not out.is_dir():
            out.mkdir(parents=True)
        np.savez_compressed(out / "preds.npz", y_true=y, pred=p)
        mfile.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        results[variant] = rec
        raw_samples[variant] = raws[:3]
        print(f"[done] {variant}: f1={rec['macro_f1_inc_con']} "
              f"fail={rec['parse_fail_rate']} {rec['seconds']}s", flush=True)

    # 配对比较（只用两边都解析成功的样本）
    def preds_of(v):
        p = EXPS / f"llmcot-{v}-{args.split}" / "preds.npz"
        return np.load(p)["pred"] if p.exists() else None
    pd_direct, pd_cot = preds_of("direct"), preds_of("cot")
    pd_noref = preds_of("cot_noref")
    pairs = {}
    if pd_cot is not None:
        if pd_direct is not None:
            pairs["cot_minus_direct"] = paired_ci(y, pd_direct, pd_cot, args.n_boot, 1)
        if pd_noref is not None:
            pairs["cot_minus_cot_noref"] = paired_ci(y, pd_noref, pd_cot, args.n_boot, 2)

    ref = roberta_reference(y)
    checks = {
        "parse_fail_below_10pct": all(
            results.get(v, {}).get("parse_fail_rate", 1.0) < 0.10
            for v in ("direct", "cot", "cot_noref") if v in results),
        "cot_beats_direct_ci": bool(
            pairs.get("cot_minus_direct", {}).get("ci95", [float("nan")])[0] > 0),
        "cot_beats_noref_ci": bool(
            pairs.get("cot_minus_cot_noref", {}).get("ci95", [float("nan")])[0] > 0),
        "cot_not_below_roberta": bool(
            results.get("cot", {}).get("macro_f1_inc_con") is not None
            and ref["mean"] is not None
            and results["cot"]["macro_f1_inc_con"] >= ref["mean"]),
    }
    verdict = "worth_scaling" if all(checks.values()) else "no_signal"

    report = {
        "verdict": verdict, "checks": checks, "results": results,
        "pairs": pairs, "roberta_reference": ref,
        "raw_generation_samples": raw_samples,
        "note": ("自回归要素覆盖推理在 inc/con 子问题上同时跑赢直接判与无参考对照，"
                 "且不低于 fine-tuned RoBERTa；值得扩到 5-way / UQ / 多 seed。" if verdict == "worth_scaling"
                 else "生成式范式也未通过预设门槛。按纪律 B 路线到此为止："
                      "15 条带对照的路径覆盖监督侧/知识侧/信息侧/模型范式，均无效。"),
    }
    (REPORTS / "llm_cot_verdict.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 第 15 条 — 自回归 LLM 要素覆盖推理 pilot", "",
             f"**判定：`{verdict}`** — {report['note']}", "",
             f"Beetle/UA 的 inc/con 子集 n={len(y)}（con={int((y==1).sum())}, "
             f"inc={int((y==2).sum())}）；Qwen2.5-1.5B-Instruct，本机 {args.device}。", "",
             "| 变体 | 解析失败率 | inc/con macro-F1 | acc |", "|---|---|---|---|"]
    for v, r in results.items():
        lines.append(f"| {v} | {r['parse_fail_rate']:.3f} | {r['macro_f1_inc_con']} "
                     f"| {r['accuracy_inc_con']} |")
    lines += ["", f"**RoBERTa-base 同子集强制二选一**（5 seeds）："
              f"{ref['mean']}±{ref['sd']}（{ref['per_seed']}）", "",
              "## 配对差", ""]
    for k, p in pairs.items():
        lines.append(f"- `{k}`: Δ={p['delta']}, 95% CI {p['ci95']}, "
                     f"n={p['n_paired']}, p={p['p_boot']}")
    lines += ["", "## 预设门槛（4 项全过才扩量）", ""]
    for k, v in checks.items():
        lines.append(f"- `{k}`: {v}")
    lines += ["", "## 原始生成样例（审计用）", ""]
    for v, raws in raw_samples.items():
        for j, g in enumerate(raws):
            lines.append(f"- **{v} #{j}**: `{g[:220].replace(chr(10), ' / ')}`")
    lines += ["", "> 解析失败单独统计，不折算成某一类；配对检验只用两边都解析成功的样本。", ""]
    (REPORTS / "llm_cot_pilot.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6]), flush=True)
    print(f"-> {REPORTS / 'llm_cot_pilot.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
