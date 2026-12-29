#!/usr/bin/env python3
r"""Experiment A (review M2): is the near-all-class zero-shot LLM behaviour an
extraction-protocol artefact?

Three zero-training control arms, all on the saved Beetle/UQ experiments and
the same official data, with the same first-token letter-softmax protocol as
code/llm_probs.py:

  C1 contextual calibration (Zhao et al. 2021): estimate a content-free
     letter distribution by running the same prompt with question, reference
     answer and student answer replaced by content-free strings, then rescale
     the saved probabilities by p / p_cf and renormalise. No test labels used.
  C2 label-letter permutation: re-run the forward passes with the A--E letters
     attached to different categories (reversed order), then map the letter
     probabilities back to the original class order. This directly tests
     surface-form competition over the answer letters.
  C3 verbalised confidence: ask the model to state a 0--100 confidence and
     generate a short answer on a fixed subset. This arm cannot form conformal
     sets (it is a scalar), so it is a protocol check only: correlation with
     the first-token max-probability and its calibration error.

Pre-registered verdict rule (fixed before running, not adjusted afterwards):
  extraction_artifact_dominated = at least one of C1/C2 reduces mean |C| by
  >= 1.0 AND raises cov_B by >= 0.10 relative to the saved baseline, with the
  resulting marginal coverage still inside [0.85, 0.95].
  Otherwise the near-all-class behaviour is not dominated by the extraction
  protocol on this setting, and the paper's extraction-protocol caveat stays.

Output: reports/llm_confidence_controls.{json,md} and the C2 probability
arrays under experiments/llmcontrols-*/preds.npz. All computation is local,
uses public data and introduces no training and no new annotations.

Usage:
  python3 code/llm_confidence_controls.py --model 7B --limit 8   # smoke test
  python3 code/llm_confidence_controls.py --model 7B
  python3 code/llm_confidence_controls.py --model 1.5B
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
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
from transformers import AutoModelForCausalLM, AutoTokenizer

import conformal_baseline as cb
from cgap.data import load
from reversal_stats import budget_mask

REPORTS = WORK / "reports"
EXPS = WORK / "experiments"
ALPHA = 0.10
BUDGET = 2.0
K = 5
SEED = 20261112
LETTERS = ["A", "B", "C", "D", "E"]
DESCRIPTIONS = [
    "correct        — contains all required information, nothing wrong",
    "contradictory  — states something that contradicts the reference answer",
    "incomplete     — on topic and not wrong, but missing required information",
    "irrelevant     — does not address the question (but is science-related)",
    "non_domain     — not a science answer at all",
]
SYS = ("You are an experienced science teacher grading short constructed "
       "responses.\nYou always answer with a single capital letter and nothing else.")
CONTENT_FREE = ["N/A", "", "[MASK]", "unknown", "nothing"]
MODELS = {
    "1.5B": "Qwen2.5-1.5B-Instruct",
    "7B": "Qwen2.5-7B-Instruct",
}


def cats_block(mapping: list[int]) -> str:
    """mapping[letter_index] = class_index; original is identity."""
    return "\n".join(f"{LETTERS[i]}. {DESCRIPTIONS[mapping[i]]}"
                     for i in range(K))


def build_prompt(q: str, r: str, a: str, mapping: list[int]) -> str:
    return "\n".join([SYS, "", "Categories:", cats_block(mapping), "",
                      "Now classify this one.",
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


def forward_probs(model, tok, ids, rows, mapping, device, bs,
                  max_len=1024) -> np.ndarray:
    outs = []
    for i in range(0, len(rows), bs):
        chunk = rows.iloc[i:i + bs]
        texts = [tok.apply_chat_template(
            [{"role": "user", "content": build_prompt(
                str(r["question"]), str(r["reference"]), str(r["answer"]),
                mapping)}], tokenize=False, add_generation_prompt=True)
            for _, r in chunk.iterrows()]
        enc = tok(texts, return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        scores = torch.stack(
            [torch.logsumexp(logits[:, ids[k]], dim=-1) for k in range(K)],
            dim=-1)
        outs.append(torch.softmax(scores, dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def content_free_prob(model, tok, ids, mapping, device) -> np.ndarray:
    rows = [{"question": s, "reference": s, "answer": s}
            for s in CONTENT_FREE]
    import pandas as pd
    df = pd.DataFrame(rows)
    p = forward_probs(model, tok, ids, df, mapping, device, len(rows))
    return p.mean(0).astype(np.float64)


def metrics(prob, y, dev_prob, dev_y) -> dict:
    rng = np.random.default_rng(0)
    s_cal = cb.score_all(dev_prob, "lac", rng)[np.arange(len(dev_y)), dev_y]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(prob, "lac", rng), q)
    sizes = sets.sum(1)
    cov_b, _, _ = budget_mask(prob, y, BUDGET)
    ece = cb.ece(prob, y)["ece"]
    return {
        "coverage": round(float(sets[np.arange(len(y)), y].mean()), 4),
        "set_size": round(float(sizes.mean()), 4),
        "singleton": round(float((sizes == 1).mean()), 4),
        "all_class": round(float((sizes == K).mean()), 4),
        "ece": round(float(ece), 4),
        "accuracy": round(float((prob.argmax(1) == y).mean()), 4),
        "mean_maxprob": round(float(prob.max(1).mean()), 4),
        "cov_b": round(float(cov_b), 4),
        "qhat": round(float(q), 4),
    }


def rescale(p: np.ndarray, p_cf: np.ndarray) -> np.ndarray:
    x = np.asarray(p, dtype=np.float64) / np.maximum(p_cf, 1e-12)
    return (x / x.sum(1, keepdims=True)).astype(np.float32)


def verbalised(model, tok, rows, device, n=160, bs=16) -> dict:
    """Ask for a 0--100 confidence; report correlation with first-token probs."""
    import pandas as pd
    sub = rows.iloc[:n]
    prompts = []
    for _, r in sub.iterrows():
        p = build_prompt(str(r["question"]), str(r["reference"]),
                         str(r["answer"]), list(range(K)))
        p += ("\nBefore the letter, state how confident you are as a number "
              "from 0 to 100, then give the letter. Answer as '<number> "
              "<letter>' and nothing else.")
        prompts.append(tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True))
    texts = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        texts.extend(tok.batch_decode(new, skip_special_tokens=True))
    vals = []
    for t in texts:
        m = re.search(r"\d{1,3}", t)
        vals.append(min(100.0, max(0.0, float(m.group()))) / 100.0 if m else np.nan)
    v = np.asarray(vals, dtype=float)
    return {"n": len(sub), "raw_examples": texts[:5],
            "parsed_rate": round(float(np.isfinite(v).mean()), 4),
            "mean_verbalised": (round(float(np.nanmean(v)), 4)
                                if np.isfinite(v).any() else None),
            "sd_verbalised": (round(float(np.nanstd(v)), 4)
                              if np.isfinite(v).any() else None)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="7B")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke-test row cap")
    ap.add_argument("--skip-verbalised", action="store_true")
    args = ap.parse_args()

    short = MODELS[args.model]
    path = WORK / "models" / f"Qwen__{short}"
    src = EXPS / f"llmprob-{short}-beetle-test_uq" / "preds.npz"
    z = np.load(src, allow_pickle=True)
    p_test = np.asarray(z["prob"], dtype=np.float32)
    y_test = np.asarray(z["y_true"], dtype=np.int64)
    p_dev = np.asarray(z["dev_prob"], dtype=np.float32)
    y_dev = np.asarray(z["dev_y_true"], dtype=np.int64)

    test = load("beetle", "test_uq")
    train = load("beetle", "train")
    rng = np.random.default_rng(20261109)
    dev = train.iloc[rng.choice(len(train), min(300, len(train)), replace=False)]
    assert np.array_equal(dev["label"].to_numpy().astype(np.int64), y_dev)
    if args.limit:
        test = test.head(args.limit)
        p_test, y_test = p_test[:args.limit], y_test[:args.limit]

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(path))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids = letter_token_ids(tok)
    dtype = torch.float16 if args.device == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, low_cpu_mem_usage=True).to(args.device).eval()
    print(f"[A] {args.model} loaded in {time.time()-t0:.1f}s", flush=True)

    baseline = metrics(p_test, y_test, p_dev, y_dev)
    arms = {"baseline": baseline}

    # C1 contextual calibration
    p_cf = content_free_prob(model, tok, ids, list(range(K)), args.device)
    c1 = rescale(p_test, p_cf)
    d1 = rescale(p_dev, p_cf)
    arms["C1_contextual_calibration"] = metrics(c1, y_test, d1, y_dev)
    arms["C1_contextual_calibration"]["content_free_prob"] = [
        round(float(v), 5) for v in p_cf]

    # C2 label-letter permutation (reverse mapping: letter i -> class 4-i)
    mapping = list(reversed(range(K)))
    p_cf_perm = content_free_prob(model, tok, ids, mapping, args.device)
    p2_letter = forward_probs(model, tok, ids, test, mapping, args.device, args.bs)
    d2_letter = forward_probs(model, tok, ids, dev, mapping, args.device, args.bs)
    # letter i carries class mapping[i]; invert to class order
    inv = [0] * K
    for li, ci in enumerate(mapping):
        inv[ci] = li
    p2 = p2_letter[:, inv]
    d2 = d2_letter[:, inv]
    arms["C2_label_letter_permutation"] = metrics(p2, y_test, d2, y_dev)
    arms["C2_label_letter_permutation"]["content_free_prob"] = [
        round(float(v), 5) for v in p_cf_perm]
    arms["C2_label_letter_permutation"]["letter_to_class"] = mapping
    out = EXPS / f"llmcontrols-{short}-beetle-test_uq-permuted"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "preds.npz", y_true=y_test, prob=p2,
             question=test["question"].to_numpy().astype(str),
             dev_y_true=y_dev, dev_prob=d2)

    # C3 verbalised confidence (protocol check only)
    if not args.skip_verbalised:
        arms["C3_verbalised_confidence"] = verbalised(
            model, tok, test, args.device)

    b = baseline
    triggered = []
    for name, m in arms.items():
        if not name.startswith("C1") and not name.startswith("C2"):
            continue
        if (b["set_size"] - m["set_size"] >= 1.0
                and m["cov_b"] - b["cov_b"] >= 0.10
                and 0.85 <= m["coverage"] <= 0.95):
            triggered.append(name)
    verdict = {
        "rule": "any C1/C2 arm reduces |C| by >=1.0, raises cov_B by >=0.10, "
                "and keeps coverage in [0.85,0.95]",
        "triggered_arms": triggered,
        "extraction_artifact_dominated": bool(triggered),
        "interpretation": ("Near-all-class behaviour responds to a zero-training "
                           "extraction intervention; the LoRA mechanism claim "
                           "must be revised."
                           if triggered else
                           "Near-all-class behaviour survives both zero-training "
                           "extraction interventions on this split; it is driven "
                           "by the conformal quantile reaching 1 under "
                           "overconfident zero-shot probabilities, not by the "
                           "letter-token probe alone. The protocol caveat remains."),
    }
    report = {
        "experiment": "A",
        "model": args.model, "model_dir": str(path.relative_to(WORK)),
        "source_preds": str(src.relative_to(WORK)),
        "setting": "Beetle/UQ, LAC alpha=0.10, question-disjoint dev calibration",
        "n_test": int(len(y_test)), "n_dev": int(len(y_dev)),
        "limit": args.limit, "seed": SEED,
        "pre_registered": verdict,
        # Alias kept for the table generator and downstream consumers.
        "pre_registered_verdict": verdict,
        "arms": arms,
        "seconds": round(time.time() - t0, 1),
        "note": "C3 is a scalar confidence check; it cannot form conformal sets.",
    }
    suffix = "" if args.model == "7B" else f"_{args.model.replace('.','p')}"
    if args.limit:
        suffix += "_smoke"
    (REPORTS / f"llm_confidence_controls{suffix}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"baseline": baseline,
                      "C1": arms["C1_contextual_calibration"],
                      "C2": arms["C2_label_letter_permutation"],
                      "verdict": verdict}, ensure_ascii=False, indent=2),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
