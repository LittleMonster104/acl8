#!/usr/bin/env python3
"""Three pre-specified prompt variants for the SAG reversal sensitivity check.

Runs Beetle/UQ and SciEntsBank/UD for both local Qwen models. Calibration rows
are the same fixed 300 public train answers as the original LLM experiments.
Every prompt, model and setting is retained. No training, API or new annotation.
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

from cgap.data import load
from llm_probs import CATS, letter_token_ids

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".tmp"
TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(TMP))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)
MODELS = {"1.5B": "Qwen2.5-1.5B-Instruct", "7B": "Qwen2.5-7B-Instruct"}
SETTINGS = [("beetle", "test_uq"), ("scientsbank", "test_ud")]
N_CALIB = 300
SEED = 20261109
N_STYLES = 3


def prompt(style: int, q: str, ref: str, ans: str) -> str:
    if style == 0:
        return "\n".join([
            "You are an experienced science teacher grading short constructed responses.",
            "You always answer with a single capital letter and nothing else.",
            "", "Categories:", CATS, "", "Now classify this one.",
            f"Question: {q}", f"Reference answer: {ref}",
            f"Student answer: {ans}", "Category:"])
    if style == 1:
        return "\n".join([
            "Grade the student answer against the reference answer.",
            "Respond with one capital letter only.", "",
            "A = correct; B = contradictory; C = incomplete; D = irrelevant; "
            "E = non_domain.", "", f"Question: {q}", f"Reference: {ref}",
            f"Student: {ans}", "Letter:"])
    return "\n".join([
        "Short-answer grading task. Output exactly one category letter.", "",
        CATS, "", "Question:", q, "Reference answer:", ref,
        "Student answer:", ans, "Which category applies?"])


def forward(model, tok, ids, rows, style, device, bs) -> np.ndarray:
    outs = []
    for i in range(0, len(rows), bs):
        chunk = rows.iloc[i:i + bs]
        texts = [tok.apply_chat_template(
            [{"role": "user", "content": prompt(style, str(r.question),
                                                str(r.reference), str(r.answer))}],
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
            print(f"  style={style} {min(i + bs, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(outs).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    protocol = {"models": list(MODELS), "settings": SETTINGS,
                "prompt_styles": N_STYLES, "n_calib": N_CALIB, "seed": SEED,
                "rule": "For every prompt, report whether LLM coverage exceeds the encoder seed mean and budg is below it; no prompt is selected post hoc."}
    (ROOT / "reports" / "prompt_robustness_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    short = MODELS[args.model]
    path = ROOT / "models" / f"Qwen__{short}"
    tok = AutoTokenizer.from_pretrained(str(path))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids = letter_token_ids(tok)
    dtype = torch.float16 if args.device == "mps" else torch.float32
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, low_cpu_mem_usage=True).to(args.device).eval()
    print(f"[prompt] loaded {short} in {time.time()-t0:.1f}s", flush=True)
    for corpus, split_name in SETTINGS:
        test = load(corpus, split_name)
        train = load(corpus, "train")
        rng = np.random.default_rng(SEED)
        dev = train.iloc[rng.choice(len(train), min(N_CALIB, len(train)), replace=False)]
        for style in range(N_STYLES):
            out = ROOT / "experiments" / f"prompt-{short}-{corpus}-{split_name}-p{style}"
            out.mkdir(parents=True, exist_ok=True)
            if (out / "preds.npz").exists():
                print(f"skip {out}", flush=True)
                continue
            dev_prob = forward(model, tok, ids, dev, style, args.device, args.bs)
            test_prob = forward(model, tok, ids, test, style, args.device, args.bs)
            np.savez_compressed(out / "preds.npz",
                                y_true=test["label"].to_numpy(),
                                pred=test_prob.argmax(1), prob=test_prob,
                                question=test["question"].to_numpy(),
                                dev_y_true=dev["label"].to_numpy(),
                                dev_pred=dev_prob.argmax(1), dev_prob=dev_prob)
            meta = {"model": short, "corpus": corpus, "split": split_name,
                    "style": style, "n_test": len(test), "n_dev": len(dev),
                    "seconds_so_far": round(time.time()-t0, 1)}
            (out / "metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"[prompt] {meta}", flush=True)
    print("[prompt] complete", flush=True)


if __name__ == "__main__":
    main()
