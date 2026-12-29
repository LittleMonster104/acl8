#!/usr/bin/env python3
r"""B1: zero-shot LLM efficiency-reversal check on SciEntsBank/UD.

The paper's ranking reversal has zero-shot LLM arms in two shifted settings
(Beetle/uq, SciEntsBank/uq). SciEntsBank/ud is the third shifted setting and
has encoder probabilities but no LLM probabilities, which Table tab:tradeoff
states explicitly. This script fills that arm.

Protocol fixed before running (see reports/prereg_ud_llm.md)
-----------------------------------------------------------
Data: public SciEntsBank test_ud, all 4,562 answers over 45 question clusters.
LLM calibration: 300 rows drawn from the public train split with seed 20261109,
identical to code/llm_probs.py. Encoder: experiments/v4-scientsbank-ud-base-s{0,1,2},
each calibrated on its own question-disjoint dev set, matching the paper's rule
that every system is calibrated separately on question-disjoint dev data to the
same alpha. Split conformal LAC at alpha=0.10; cov_B sweeps a max-probability
threshold with mean |C| <= 2 (K=5).

Pre-registered verdict
----------------------
reversal_replicates = the LLM's marginal coverage is strictly above the
encoder 3-seed mean coverage AND its cov_B is strictly below the encoder
3-seed mean cov_B. Per-seed verdicts and a question-clustered paired bootstrap
are reported alongside; they do not change the main rule. A null result is
reported as a null result.

Output: reports/scientsbank_ud_llm{,_1p5B}.json and
experiments/scientsbank_ud_llm-<model>/preds.npz.

Usage:
  python3 code/scientsbank_ud_llm.py --model 1.5B --limit 8   # smoke test
  python3 code/scientsbank_ud_llm.py --model 1.5B
  python3 code/scientsbank_ud_llm.py --model 7B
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
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

import conformal_baseline as cb
from cgap.data import load
from reversal_stats import budget_mask, ci

REPORTS = WORK / "reports"
EXPS = WORK / "experiments"
MODELS = {"1.5B": "Qwen2.5-1.5B-Instruct", "7B": "Qwen2.5-7B-Instruct"}
K, ALPHA, BUDGET = 5, 0.10, 2.0
SEED_DATA, SEED_BOOT = 20261109, 20261111
N_CALIB, N_BOOT = 300, 4000
LETTERS = ["A", "B", "C", "D", "E"]
CATS = """A. correct        — contains all required information, nothing wrong
B. contradictory  — states something that contradicts the reference answer
C. incomplete     — on topic and not wrong, but missing required information
D. irrelevant     — does not address the question (but is science-related)
E. non_domain     — not a science answer at all"""
SYS = """You are an experienced science teacher grading short constructed responses.
You always answer with a single capital letter and nothing else."""


def build_prompt(q: str, r: str, a: str) -> str:
    return "\n".join([SYS, "", "Categories:", CATS, "", "Now classify this one.",
                      f"Question: {q}", f"Reference answer: {r}",
                      f"Student answer: {a}", "Category:"])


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
                str(r["question"]), str(r["reference"]), str(r["answer"]))}],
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
        "n_calib": int(len(dev_y)),
    }


def indicators(prob, y, dev_prob, dev_y):
    """Per-answer coverage indicators for LAC and for the budgeted sweep."""
    rng = np.random.default_rng(0)
    s_cal = cb.score_all(dev_prob, "lac", rng)[np.arange(len(dev_y)), dev_y]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(prob, "lac", rng), q)
    covered_cp = sets[np.arange(len(y)), y].astype(np.int8)
    _, mask_b, _ = budget_mask(prob, y, BUDGET)
    return covered_cp, mask_b.astype(np.int8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="1.5B")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke-test row cap")
    args = ap.parse_args()

    test = load("scientsbank", "test_ud")
    train = load("scientsbank", "train")
    if args.limit:
        test = test.head(args.limit)
    rng = np.random.default_rng(SEED_DATA)
    dev = train.iloc[rng.choice(len(train), min(N_CALIB, len(train)), replace=False)]
    y_test = test["label"].to_numpy().astype(np.int64)
    y_dev = dev["label"].to_numpy().astype(np.int64)
    questions = test["question"].to_numpy().astype(str)
    print(f"[B1] test={len(test)} dev={len(dev)} questions={len(set(questions))}",
          flush=True)

    # encoder baselines, each on its own question-disjoint dev set
    enc_rows, enc_ind = [], []
    for s in range(3):
        z = np.load(EXPS / f"v4-scientsbank-ud-base-s{s}" / "preds.npz",
                    allow_pickle=True)
        p_full = np.asarray(z["prob"], float)
        y_full = np.asarray(z["y_true"], int)
        n = len(y_test)
        assert np.array_equal(y_full[:n], y_test), f"label mismatch seed {s}"
        p, y = p_full[:n], y_full[:n]
        m = metrics(p, y, np.asarray(z["dev_prob"], float),
                    np.asarray(z["dev_y_true"], int))
        m["seed"] = s
        enc_rows.append(m)
        enc_ind.append(indicators(p, y, np.asarray(z["dev_prob"], float),
                                  np.asarray(z["dev_y_true"], int)))
    core = ["coverage", "cov_b", "set_size", "all_class", "ece"]
    enc_mean = {k: round(float(np.mean([r[k] for r in enc_rows])), 4) for k in core}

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
    print(f"[B1] {args.model} loaded in {time.time()-t0:.1f}s", flush=True)

    p_dev = forward_probs(model, tok, ids, dev, args.device, args.bs)
    p_test = forward_probs(model, tok, ids, test, args.device, args.bs)
    llm = metrics(p_test, y_test, p_dev, y_dev)

    # pre-registered rule: strictly above encoder mean coverage and below mean cov_B
    reversal = bool(llm["coverage"] > enc_mean["coverage"]
                    and llm["cov_b"] < enc_mean["cov_b"])
    per_seed = [bool(llm["coverage"] > r["coverage"] and llm["cov_b"] < r["cov_b"])
                for r in enc_rows]

    # question-clustered paired bootstrap (LLM vs encoder seed 0), descriptive
    order = np.unique(questions)
    groups = [np.flatnonzero(questions == q) for q in order]
    llm_cp, llm_b = indicators(p_test, y_test, p_dev, y_dev)
    enc_cp, enc_b = enc_ind[0]
    d_cp = llm_cp.astype(float) - enc_cp.astype(float)
    d_b = llm_b.astype(float) - enc_b.astype(float)
    rngb = np.random.default_rng(SEED_BOOT)
    ng = len(groups)
    bs_cp, bs_b = np.empty(N_BOOT), np.empty(N_BOOT)
    for k in range(N_BOOT):
        idx = np.concatenate([groups[j] for j in rngb.integers(0, ng, ng)])
        bs_cp[k], bs_b[k] = d_cp[idx].mean(), d_b[idx].mean()
    corr = float(np.sqrt(ng / (ng - 1))) if ng > 1 else 1.0
    boot = {
        "unit": "question cluster", "n_clusters": ng, "resamples": N_BOOT,
        "delta_coverage": round(float(d_cp.mean()), 4),
        "delta_coverage_ci": [round(v, 4) for v in ci(bs_cp)],
        "delta_budget": round(float(d_b.mean()), 4),
        "delta_budget_ci": [round(v, 4) for v in ci(bs_b)],
        "delta_coverage_ci_sqrt_corrected": [
            round(v, 4) for v in (ci(bs_cp)[0] * corr, ci(bs_cp)[1] * corr)],
        "delta_budget_ci_sqrt_corrected": [
            round(v, 4) for v in (ci(bs_b)[0] * corr, ci(bs_b)[1] * corr)],
        "note": "LLM and encoder use different calibration sets, so this is a "
                "magnitude and direction check, not a strictly paired experiment.",
    }

    out = EXPS / f"scientsbank_ud_llm-{short}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "preds.npz", y_true=y_test, prob=p_test, question=questions,
             dev_y_true=y_dev, dev_prob=p_dev)

    report = {
        "experiment": "B1", "model": args.model,
        "data": {"corpus": "scientsbank", "split": "test_ud",
                 "n_test": int(len(y_test)), "n_questions": int(ng),
                 "n_calib": int(len(y_dev)), "seed_data": SEED_DATA},
        "protocol": {"alpha": ALPHA, "budget": BUDGET, "K": K, "score": "LAC",
                     "llm_calibration": "300 rows from train, seed 20261109",
                     "encoder_calibration": "each seed's question-disjoint dev"},
        "encoder_baseline_roberta_ud": {"per_seed": enc_rows, "mean": enc_mean},
        "zero_shot_llm": llm,
        "bootstrap_llm_vs_encoder_s0": boot,
        "pre_registered_verdict": {
            "rule": "LLM coverage > encoder 3-seed mean coverage AND LLM cov_B "
                    "< encoder 3-seed mean cov_B",
            "reversal_replicates": reversal,
            "per_seed_reversal": per_seed,
            "n_seeds_reversing": int(sum(per_seed)),
            "note": "Fixed in reports/prereg_ud_llm.md before running; a null "
                    "result is reported as a null result.",
        },
        "seconds": round(time.time() - t0, 1),
        "device": args.device,
    }
    suffix = "" if args.model == "7B" else f"_{args.model.replace('.', 'p')}"
    if args.limit:
        suffix += "_smoke"
    (REPORTS / f"scientsbank_ud_llm{suffix}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"encoder_mean": enc_mean, "llm": llm,
                      "reversal": reversal, "per_seed": per_seed,
                      "bootstrap": boot}, ensure_ascii=False, indent=2),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
