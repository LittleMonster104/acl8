#!/usr/bin/env python3
"""为生成式 LLM 产出与 RoBERTa 对齐的 5 类逐样本概率（单次前向，无自回归）。

用途
----
W3 规模维度：把 7B / 1.5B / RoBERTa-base 放到同一条
「dev 校准 → 未见题目」的 conformal 覆盖曲线上，检验
「benchmark 上更强 → 部署后更不可靠」是否在 LLM 规模成立。

做法
----
不生成文本。把 prompt 送到 decoder-only 模型后，取**最后一个输入位置**的
logits，只取 A/B/C/D/E 五个字母对应的 token，做 softmax 得到 5 类概率。
对每个字母同时考虑 "A" 与 " A" 两种 BPE 编码（取 logsumexp），
避免 tokenizer 前导空格造成的系统性偏差。

输出与 `code/conformal_baseline.py::load()` 完全兼容的 npz：
  y_true / pred / prob / question / dev_y_true / dev_pred / dev_prob
dev（校准集）从**公开 train 划分**中固定 seed 抽样，与 test 用同一 prompt。

用法
  python3 code/llm_probs.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --corpus beetle --split test_ua --limit 16 --bs 4
  python3 code/llm_probs.py --model Qwen/Qwen2.5-7B-Instruct \
      --corpus beetle --split test_uq --bs 8 --n-calib 300
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

WORK = pathlib.Path(__file__).resolve().parents[1]
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir(parents=True)
os.environ["TMPDIR"] = str(TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)
sys.path.insert(0, str(WORK / "code"))

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.metrics import evaluate  # noqa: E402

LETTERS = ["A", "B", "C", "D", "E"]
CATS = """A. correct        — contains all required information, nothing wrong
B. contradictory  — states something that contradicts the reference answer
C. incomplete     — on topic and not wrong, but missing required information
D. irrelevant     — does not address the question (but is science-related)
E. non_domain     — not a science answer at all"""
SYS = """You are an experienced science teacher grading short constructed responses.
You always answer with a single capital letter and nothing else."""


def build_prompt(q: str, r: str, a: str) -> str:
    return "\n".join([
        SYS, "", "Categories:", CATS, "", "Now classify this one.",
        f"Question: {q}",
        f"Reference answer: {r}",
        f"Student answer: {a}",
        "Category:",
    ])


def letter_token_ids(tok) -> list[list[int]]:
    out = []
    for L in LETTERS:
        ids = []
        for variant in (L, " " + L, L + "."):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        out.append(ids)
        print(f"  letter {L}: variants {ids}", flush=True)
    if any(not x for x in out):
        raise RuntimeError("某个字母找不到单 token 编码，需检查 tokenizer")
    return out


def probs_for(model, tok, rows, ids, dev, bs, max_len=1024) -> np.ndarray:
    outs = []
    for i in range(0, len(rows), bs):
        chunk = rows.iloc[i:i + bs]
        texts = []
        for _, r in chunk.iterrows():
            p = build_prompt(str(r["question"]), str(r["reference"]), str(r["answer"]))
            texts.append(tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True))
        enc = tok(texts, return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(dev)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        scores = torch.stack([
            torch.logsumexp(logits[:, ids[k]], dim=-1) for k in range(5)
        ], dim=-1)
        outs.append(torch.softmax(scores, dim=-1).cpu().numpy())
        if (i // bs) % 20 == 0:
            print(f"  {min(i + bs, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(outs, axis=0).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--corpus", default="beetle")
    ap.add_argument("--split", default="test_ua")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-calib", type=int, default=300)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--lora", default="", help="W5 手写 LoRA 适配器 .pt 路径（或含 adapter.pt 的目录）")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from cgap.data import load
    path = WORK / "models" / args.model.replace("/", "__")
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"模型缺失 {path}")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(path))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids = letter_token_ids(tok)
    dtype = torch.float16 if args.device == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, low_cpu_mem_usage=True).to(args.device).eval()
    ad = None
    if args.lora:
        from lora_common import LoRAAdapter
        lp = WORK / args.lora if not pathlib.Path(args.lora).is_absolute() else pathlib.Path(args.lora)
        if lp.is_dir():
            lp = lp / "adapter.pt"
        ad = LoRAAdapter.load(model, lp, args.device)
        print(f"[llm_probs] LoRA loaded: {lp} | injected={len(ad.specs)}", flush=True)
    print(f"[llm_probs] {args.model} on {args.device}, loaded {time.time()-t0:.1f}s", flush=True)

    test = load(args.corpus, args.split)
    if args.limit:
        test = test.head(args.limit)
    train = load(args.corpus, "train")
    rng = np.random.default_rng(20261109)
    cal = train.iloc[rng.choice(len(train), min(args.n_calib, len(train)), replace=False)]
    print(f"[llm_probs] test={len(test)} calib={len(cal)}", flush=True)

    p_test = probs_for(model, tok, test, ids, args.device, args.bs)
    p_cal = probs_for(model, tok, cal, ids, args.device, args.bs)
    y_test = test["label"].to_numpy().astype(np.int64)
    y_cal = cal["label"].to_numpy().astype(np.int64)

    short = args.model.split("/")[-1]
    tag = args.tag
    if args.lora and not tag:
        raw = WORK / args.lora if not pathlib.Path(args.lora).is_absolute() else pathlib.Path(args.lora)
        tag = (raw.name if raw.is_dir() else raw.parent.name) or "lora"
    name = f"llmprob-{short}-{args.corpus}-{args.split}" + (f"-{tag}" if tag else "")
    out = WORK / "experiments" / name
    if not out.is_dir():
        out.mkdir(parents=True)
    np.savez(out / "preds.npz",
             y_true=y_test, pred=p_test.argmax(1).astype(np.int64), prob=p_test,
             question=test["question"].to_numpy().astype(str),
             dev_y_true=y_cal, dev_pred=p_cal.argmax(1).astype(np.int64), dev_prob=p_cal)
    m = evaluate(y_test, p_test.argmax(1))
    rec = {"name": name, "model": args.model, "corpus": args.corpus, "split": args.split,
           "n": len(test), "n_calib": len(cal), "device": args.device,
           "macro_f1_5": m.get("macro_f1_5"), "seconds": round(time.time() - t0, 1),
           "prob_sum_ok": bool(np.allclose(p_test.sum(1), 1, atol=1e-3)),
           "mean_maxprob": round(float(p_test.max(1).mean()), 4),
           "lora": args.lora or None, "tag": tag}
    (out / "metrics.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)
    print(f"-> {out / 'preds.npz'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
