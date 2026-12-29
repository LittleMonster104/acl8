#!/usr/bin/env python3
r"""Experiment B (review M3): does the coverage-efficiency reversal appear on a
second task with zero-shot LLMs?

Design fixed before running
---------------------------
Data: public MNLI validation_matched (9,815) and validation_mismatched
(9,832) parquet files already present in data/public/nli. Fixed random
subsamples of 2,000 rows each (seed 20261112) are used to bound local compute;
the first 200 matched rows form the question-disjoint dev calibration set and
all 2,000 mismatched rows form the shift test set. The same row indices are
applied to the saved roberta-large-mnli probabilities in
experiments/mnli_genre/probs.npz, so the encoder and the LLMs are compared on
exactly the same examples.

Protocol: zero-shot Qwen2.5-1.5B/7B-Instruct, first-token letter softmax over
A/B/C for entailment/neutral/contradiction, left padding, one forward pass per
row, identical to code/llm_probs.py. Split conformal LAC at alpha=0.10 with
dev calibration; cov_B sweeps a max-probability threshold with mean |C| <= 2
(K=3), the same diagnostic as the main paper. No training, no API, no new
annotations.

Pre-registered verdict
----------------------
reversal_replicates = at least one LLM has marginal coverage strictly above
the roberta-large-mnli baseline AND cov_B strictly below it. A null result is
reported as a null result and the SAG-only scope of the ranking claim stays.

Output: reports/mnli_llm_covb.{json,md} and
experiments/mnli_llm-Qwen*/preds.npz.

Usage:
  python3 code/mnli_llm_covb.py --model 1.5B --limit 8   # smoke test
  python3 code/mnli_llm_covb.py --model 1.5B
  python3 code/mnli_llm_covb.py --model 7B
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
TMP = WORK / ".tmp"
TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)
sys.path.insert(0, str(WORK / "code"))

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

import conformal_baseline as cb
from reversal_stats import budget_mask

DATA = WORK / "data" / "public" / "nli"
REPORTS = WORK / "reports"
EXPS = WORK / "experiments"
ENC_PROBS = EXPS / "mnli_genre" / "probs.npz"
MODELS = {"1.5B": "Qwen2.5-1.5B-Instruct", "7B": "Qwen2.5-7B-Instruct"}
K, ALPHA, BUDGET = 3, 0.10, 2.0
SEED = 20261112
N_MATCHED, N_MISMATCHED, N_DEV = 2000, 2000, 200
LETTERS = ["A", "B", "C"]
DESCRIPTIONS = [
    "entailment    — the hypothesis is definitely true given the premise",
    "neutral       — the hypothesis may or may not be true given the premise",
    "contradiction — the hypothesis is definitely false given the premise",
]
SYS = ("You are a careful reader deciding the logical relationship between a "
       "premise and a hypothesis.\n"
       "You always answer with a single capital letter and nothing else.")
CATS = "\n".join(f"{LETTERS[i]}. {DESCRIPTIONS[i]}" for i in range(K))


def build_prompt(premise: str, hypothesis: str) -> str:
    return "\n".join([SYS, "", "Categories:", CATS, "", "Now classify this one.",
                      f"Premise: {premise}", f"Hypothesis: {hypothesis}",
                      "Category:"])


def letter_token_ids(tok) -> list[list[int]]:
    out = []
    for L in LETTERS:
        ids = []
        for variant in (L, " " + L, L + "."):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        if not ids:
            raise RuntimeError(f"no single-token encoding for {L}")
        out.append(ids)
    return out


def forward_probs(model, tok, ids, rows, device, bs, max_len=1024) -> np.ndarray:
    outs = []
    for i in range(0, len(rows), bs):
        chunk = rows.iloc[i:i + bs]
        texts = [tok.apply_chat_template(
            [{"role": "user", "content": build_prompt(
                str(r["premise"]), str(r["hypothesis"]))}],
            tokenize=False, add_generation_prompt=True)
            for _, r in chunk.iterrows()]
        enc = tok(texts, return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        scores = torch.stack(
            [torch.logsumexp(logits[:, ids[k]], dim=-1) for k in range(K)],
            dim=-1)
        outs.append(torch.softmax(scores, dim=-1).cpu().numpy())
        if (i // bs) % 25 == 0:
            print(f"  {min(i + bs, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(outs, axis=0).astype(np.float32)


def metrics(prob, y, dev_prob, dev_y) -> dict:
    rng = np.random.default_rng(0)
    s_cal = cb.score_all(dev_prob, "lac", rng)[np.arange(len(dev_y)), dev_y]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(prob, "lac", rng), q)
    sizes = sets.sum(1)
    cov_b, _, _ = budget_mask(prob, y, BUDGET)
    pred = prob.argmax(1)
    return {
        "coverage": round(float(sets[np.arange(len(y)), y].mean()), 4),
        "set_size": round(float(sizes.mean()), 4),
        "singleton": round(float((sizes == 1).mean()), 4),
        "all_class": round(float((sizes == K).mean()), 4),
        "ece": round(float(cb.ece(prob, y)["ece"]), 4),
        "accuracy": round(float((pred == y).mean()), 4),
        "macro_f1": round(float(f1_score(y, pred, labels=list(range(K)),
                                         average="macro", zero_division=0)), 4),
        "mean_maxprob": round(float(prob.max(1).mean()), 4),
        "cov_b": round(float(cov_b), 4),
        "qhat": round(float(q), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="1.5B")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke-test row cap")
    args = ap.parse_args()

    matched = pd.read_parquet(DATA / "mnli_validation_matched.parquet")
    mismatched = pd.read_parquet(DATA / "mnli_validation_mismatched.parquet")
    z = np.load(ENC_PROBS, allow_pickle=True)
    Pm, Ym, Px, Yx = (np.asarray(z[k]) for k in ("Pm", "Ym", "Px", "Yx"))
    assert np.array_equal(Ym, matched["label"].to_numpy())
    assert np.array_equal(Yx, mismatched["label"].to_numpy())

    rng = np.random.default_rng(SEED)
    midx = np.sort(rng.choice(len(matched), N_MATCHED, replace=False))
    xidx = np.sort(rng.choice(len(mismatched), N_MISMATCHED, replace=False))
    didx, tidx = midx[:N_DEV], xidx
    dev_rows, test_rows = matched.iloc[didx], mismatched.iloc[tidx]
    if args.limit:
        test_rows, tidx = test_rows.head(args.limit), tidx[:args.limit]
    y_dev, y_test = (Ym[didx].astype(np.int64), Yx[tidx].astype(np.int64))

    # encoder baseline on exactly the same rows
    enc = metrics(Px[tidx].astype(np.float32), y_test,
                  Pm[didx].astype(np.float32), y_dev)

    short = MODELS[args.model]
    path = WORK / "models" / f"Qwen__{short}"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(path))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids = letter_token_ids(tok)
    dtype = torch.float16 if args.device == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, low_cpu_mem_usage=True).to(args.device).eval()
    print(f"[B] {args.model} loaded in {time.time()-t0:.1f}s", flush=True)

    p_dev = forward_probs(model, tok, ids, dev_rows, args.device, args.bs)
    p_test = forward_probs(model, tok, ids, test_rows, args.device, args.bs)
    llm = metrics(p_test, y_test, p_dev, y_dev)

    out = EXPS / f"mnli_llm-{short}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "preds.npz", y_true=y_test, prob=p_test,
             question=test_rows["premise"].to_numpy().astype(str),
             dev_y_true=y_dev, dev_prob=p_dev)

    reversal = bool(llm["coverage"] > enc["coverage"]
                    and llm["cov_b"] < enc["cov_b"])
    report = {
        "experiment": "B", "model": args.model,
        "data": {"matched": N_MATCHED, "mismatched": N_MISMATCHED,
                 "dev": N_DEV, "test_used": int(len(y_test)), "seed": SEED,
                 "source": "data/public/nli/mnli_validation_*.parquet"},
        "protocol": {"alpha": ALPHA, "budget": BUDGET, "K": K,
                     "score": "LAC", "calibration": "10% of matched subsample",
                     "test": "mismatched subsample"},
        "encoder_baseline_roberta_large_mnli": enc,
        "zero_shot_llm": llm,
        "pre_registered_verdict": {
            "rule": "at least one LLM has coverage > encoder coverage AND "
                    "cov_B < encoder cov_B",
            "this_model_reversal": reversal,
            "near_degenerate_sets": bool(llm["set_size"] >= 2.5),
            "note": "A null result keeps the ranking claim scoped to short-answer "
                    "grading; it is reported, not reinterpreted."},
        "seconds": round(time.time() - t0, 1),
        "device": args.device,
        "note": "No training, no API, no new annotations; public splits only.",
    }
    suffix = "" if args.model == "7B" else f"_{args.model.replace('.','p')}"
    if args.limit:
        suffix += "_smoke"
    (REPORTS / f"mnli_llm_covb{suffix}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"encoder": enc, "llm": llm,
                      "reversal": reversal}, ensure_ascii=False, indent=2),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
