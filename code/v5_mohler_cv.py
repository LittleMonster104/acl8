#!/usr/bin/env python3
"""Independent Mohler ASAG replication with question-level outer folds.

Public cleaned open-ended Mohler data (2,273 answers) are converted to five
pre-specified ordinal bins from score_avg: [0,1), [1,2), [2,3), [3,4), [4,5].
Five outer folds hold out whole questions. Every fold uses the same
question-disjoint 20% calibration split for all five encoder seeds and the LLM
calibration run. No new annotations or text are created.

The reversal criterion is fixed before evaluation: an LLM reverses the encoder
if its marginal coverage is strictly higher and its budgeted coverage strictly
lower. Every fold and seed is retained regardless of outcome.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".tmp"
TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(TMP))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
tempfile.tempdir = str(TMP)

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_neural import (AnswerDS, collate, evaluate_model, linear_warmup,
                          resolve_model)

DATA = ROOT / "data" / "public" / "mohler" / "cleaned_oe.parquet"
OUT = ROOT / "experiments" / "mohler_cv"
REPORTS = ROOT / "reports"
N_FOLDS = 5
N_SEEDS = 5
DEV_FRACTION = 0.20
EPOCHS = 6
BATCH = 16
LR = 2e-5
MAX_LEN = 256
SPLIT_SEED = 20261118


def load_data() -> pd.DataFrame:
    d = pd.read_parquet(DATA)
    out = pd.DataFrame({
        "id": d["id"].astype(str),
        "question": d["question"].astype(str).str.strip(),
        "reference": d["instructor_answer"].astype(str).str.strip(),
        "answer": d["student_answer"].astype(str).str.strip(),
        "label": np.minimum(np.floor(d["score_avg"].to_numpy()).astype(int), 4),
    })
    assert len(out) == 2273 and out["question"].nunique() == 79
    assert not out[["question", "reference", "answer"]].isna().any().any()
    return out


def folds(data: pd.DataFrame) -> list[dict]:
    questions = np.array(sorted(data["question"].unique()))
    rng = np.random.default_rng(SPLIT_SEED)
    questions = questions[rng.permutation(len(questions))]
    parts = np.array_split(questions, N_FOLDS)
    out = []
    for k, part in enumerate(parts):
        test_q = set(part)
        train_q = sorted(set(questions) - test_q)
        dev_q = set(rng.choice(train_q, max(1, round(len(train_q) * DEV_FRACTION)),
                               replace=False))
        test = data[data["question"].isin(test_q)].reset_index(drop=True)
        dev = data[data["question"].isin(dev_q)].reset_index(drop=True)
        train = data[~data["question"].isin(test_q | dev_q)].reset_index(drop=True)
        out.append({"fold": k, "train": train, "dev": dev, "test": test,
                    "test_questions": sorted(test_q),
                    "dev_questions": sorted(dev_q)})
    return out


def class_weights(train: pd.DataFrame, device: torch.device) -> torch.Tensor:
    counts = np.bincount(train["label"].to_numpy(), minlength=5).astype(float)
    w = counts.sum() / np.maximum(5 * counts, 1.0)
    return torch.tensor(w, dtype=torch.float32, device=device)


def train_one(split: dict, seed: int, device: torch.device) -> dict:
    k = split["fold"]
    out = OUT / f"fold{k}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "preds.npz").exists() and (out / "metrics.json").exists():
        print(f"[Mohler] skip completed fold={k} seed={seed}", flush=True)
        return json.loads((out / "metrics.json").read_text())

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device.type == "mps":
        torch.mps.manual_seed(seed)
    path = resolve_model("roberta-base")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=5, ignore_mismatched_sizes=True).to(device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    cf = lambda b: collate(b, pad)  # noqa: E731
    train_dl = DataLoader(AnswerDS(split["train"], tok, MAX_LEN), batch_size=BATCH,
                          shuffle=True, collate_fn=cf)
    dev_dl = DataLoader(AnswerDS(split["dev"], tok, MAX_LEN), batch_size=32,
                        collate_fn=cf)
    test_dl = DataLoader(AnswerDS(split["test"], tok, MAX_LEN), batch_size=32,
                         collate_fn=cf)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(train_dl) * EPOCHS
    sched = linear_warmup(opt, int(steps * 0.1), steps)
    weights = class_weights(split["train"], device)
    best_f1, best_state = -1.0, None
    for epoch in range(EPOCHS):
        model.train()
        for batch in train_dl:
            logits = model(input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device)).logits
            loss = F.cross_entropy(logits, batch["label"].to(device), weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        pred, _ = evaluate_model(model, dev_dl, device)
        f1 = f1_score(split["dev"]["label"], pred, labels=list(range(5)),
                      average="macro", zero_division=0)
        print(f"[Mohler] fold={k} seed={seed} epoch={epoch+1} devF1={f1:.4f}",
              flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    test_pred, test_prob = evaluate_model(model, test_dl, device)
    dev_pred, dev_prob = evaluate_model(model, dev_dl, device)
    np.savez_compressed(out / "preds.npz",
                        y_true=split["test"]["label"].to_numpy(), pred=test_pred,
                        prob=test_prob, id=split["test"]["id"].to_numpy(),
                        question=split["test"]["question"].to_numpy(),
                        dev_y_true=split["dev"]["label"].to_numpy(), dev_pred=dev_pred,
                        dev_prob=dev_prob, dev_id=split["dev"]["id"].to_numpy(),
                        dev_question=split["dev"]["question"].to_numpy())
    metrics = {"fold": k, "seed": seed, "dev_macro_f1": float(best_f1),
               "n_train": len(split["train"]), "n_dev": len(split["dev"]),
               "n_test": len(split["test"]), "epochs": EPOCHS, "batch": BATCH,
               "lr": LR, "max_len": MAX_LEN, "device": device.type,
               "deterministic": True, "model": "roberta-base"}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def write_protocol(data: pd.DataFrame, splits: list[dict]) -> None:
    protocol = {
        "dataset": "Mohler ASAG cleaned open-ended, public local parquet",
        "n_answers": len(data), "n_questions": int(data["question"].nunique()),
        "label_rule": {
            "source": "score_avg", "new_annotations": False,
            "bins": {"0": "[0,1)", "1": "[1,2)", "2": "[2,3)",
                     "3": "[3,4)", "4": "[4,5]"},
            "counts": np.bincount(data["label"], minlength=5).tolist(),
        },
        "outer_folds": N_FOLDS, "encoder_seeds": N_SEEDS,
        "split_seed": SPLIT_SEED, "dev_fraction_of_training_questions": DEV_FRACTION,
        "training": {"model": "roberta-base", "epochs": EPOCHS, "batch": BATCH,
                     "lr": LR, "max_len": MAX_LEN,
                     "model_selection": "best dev macro-F1"},
        "calibration": "LAC, alpha=0.10, same question-disjoint dev rows for all systems",
        "budget": "mean set size <= 2, K=5",
        "reversal_rule": "LLM coverage > encoder seed-mean coverage AND LLM budg < encoder seed-mean budg",
        "inference": "question-clustered paired bootstrap; thresholds re-selected per resample; all folds/seeds retained",
        "folds": [{"fold": s["fold"], "n_train": len(s["train"]),
                   "n_dev": len(s["dev"]), "n_test": len(s["test"]),
                   "test_questions": s["test_questions"],
                   "dev_questions": s["dev_questions"]} for s in splits],
    }
    (REPORTS / "mohler_cv_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    args = ap.parse_args()
    device = torch.device(args.device)
    data = load_data()
    splits = folds(data)
    write_protocol(data, splits)
    OUT.mkdir(parents=True, exist_ok=True)
    for split in splits:
        for seed in range(N_SEEDS):
            train_one(split, seed, device)
    print("[Mohler] all folds and seeds complete", flush=True)


if __name__ == "__main__":
    main()
