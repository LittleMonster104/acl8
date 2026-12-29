#!/usr/bin/env python3
"""Zero-shot Qwen probabilities for the pre-specified Mohler CV folds.

Uses the exact same per-fold question-disjoint calibration rows as the encoder.
One deterministic forward pass per row; no training, API or new annotations.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import v5_mohler_cv as cv

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".tmp"
TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(TMP))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)
LETTERS = ["A", "B", "C", "D", "E"]
SYS = ("You are grading short constructed responses on an ordinal scale.\n"
       "You always answer with a single capital letter and nothing else.")
CATS = """A. score 0: no credit or entirely incorrect
B. score 1: minimal relevant content
C. score 2: a partial answer
D. score 3: mostly correct but incomplete
E. score 4 or 5: essentially complete and correct"""
MODELS = {"1.5B": "Qwen2.5-1.5B-Instruct", "7B": "Qwen2.5-7B-Instruct"}


def prompt(q: str, ref: str, ans: str) -> str:
    return "\n".join([SYS, "", "Categories:", CATS, "", "Now grade this one.",
                      f"Question: {q}", f"Reference answer: {ref}",
                      f"Student answer: {ans}", "Score band:"])


def token_ids(tok) -> list[list[int]]:
    out = []
    for letter in LETTERS:
        ids = []
        for variant in (letter, " " + letter, letter + "."):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        out.append(ids)
    assert all(out)
    return out


def forward(model, tok, ids, rows, device, bs) -> np.ndarray:
    outs = []
    for i in range(0, len(rows), bs):
        chunk = rows.iloc[i:i + bs]
        texts = [tok.apply_chat_template(
            [{"role": "user", "content": prompt(str(r.question), str(r.reference),
                                                str(r.answer))}],
            tokenize=False, add_generation_prompt=True)
            for r in chunk.itertuples(index=False)]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=1024).to(device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        scores = torch.stack([torch.logsumexp(logits[:, ids[k]], dim=-1)
                              for k in range(5)], dim=-1)
        outs.append(torch.softmax(scores, dim=-1).cpu().numpy())
        if (i // bs) % 20 == 0:
            print(f"  {min(i + bs, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(outs).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    data = cv.load_data()
    splits = cv.folds(data)
    short = MODELS[args.model]
    path = ROOT / "models" / f"Qwen__{short}"
    tok = AutoTokenizer.from_pretrained(str(path))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids = token_ids(tok)
    dtype = torch.float16 if args.device == "mps" else torch.float32
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, low_cpu_mem_usage=True).to(args.device).eval()
    print(f"[Mohler LLM] loaded {short} in {time.time()-t0:.1f}s", flush=True)
    for split in splits:
        out = cv.OUT / f"llm_{args.model}_fold{split['fold']}"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "preds.npz").exists():
            print(f"skip {out}", flush=True)
            continue
        dev_prob = forward(model, tok, ids, split["dev"], args.device, args.bs)
        test_prob = forward(model, tok, ids, split["test"], args.device, args.bs)
        np.savez_compressed(out / "preds.npz",
                            y_true=split["test"]["label"].to_numpy(),
                            pred=test_prob.argmax(1), prob=test_prob,
                            id=split["test"]["id"].to_numpy(),
                            question=split["test"]["question"].to_numpy(),
                            dev_y_true=split["dev"]["label"].to_numpy(),
                            dev_pred=dev_prob.argmax(1), dev_prob=dev_prob,
                            dev_id=split["dev"]["id"].to_numpy(),
                            dev_question=split["dev"]["question"].to_numpy())
        meta = {"model": short, "fold": split["fold"], "n_test": len(split["test"]),
                "n_dev": len(split["dev"]), "device": args.device,
                "seconds_so_far": round(time.time()-t0, 1)}
        (out / "metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[Mohler LLM] {meta}", flush=True)
    print("[Mohler LLM] complete", flush=True)


if __name__ == "__main__":
    main()
