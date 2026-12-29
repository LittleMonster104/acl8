"""主干可用性探针：逐个尝试加载候选模型并做一次前向反向，输出可用清单。

当前环境事实（2026-11-07 实测）：
- transformers 5.22 已移除慢速分词器路径，use_fast=False 被忽略；
- DeBERTa-v3 的 spm.model 需要 tiktoken 才能转换，而 tiktoken 装不上；
- 因此优先选 WordPiece 系列（vocab.txt / vocab.json），它们不需要 sentencepiece。

用法：python3 code/probe_backbones.py
"""

import os
import pathlib
import sys
import tempfile
import time

WORK = pathlib.Path(__file__).resolve().parent.parent
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir()
os.environ["TMPDIR"] = str(TMP)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
tempfile.tempdir = str(TMP)

import warnings

warnings.filterwarnings("ignore")

CANDIDATES = [
    "allenai/scibert_scivocab_uncased",
    "roberta-base",
    "bert-base-uncased",
    "distilbert-base-uncased",
    "google/electra-base-discriminator",
]


def try_one(name: str, dev: str) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.time()
    rec = {"name": name, "ok": False}
    try:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=5)
        rec["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
        model = model.to(dev)
        batch = tok(
            ["[Q] why? [R] friction is a force [A] rub them together"] * 8,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(dev)
        model(**batch, labels=torch.zeros(8, dtype=torch.long, device=dev)).loss.backward()
        model.zero_grad(set_to_none=True)
        # 正式计时：3 步取均值
        t1 = time.time()
        for _ in range(3):
            out = model(**batch, labels=torch.zeros(8, dtype=torch.long, device=dev))
            out.loss.backward()
            model.zero_grad(set_to_none=True)
        rec.update(
            ok=True,
            step_s=round((time.time() - t1) / 3, 3),
            load_s=round(t1 - t0, 1),
            vocab=tok.vocab_size,
        )
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return rec


def main() -> int:
    import torch

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={dev} torch={torch.__version__}\n")
    rows = [try_one(n, dev) for n in CANDIDATES]
    print(f"{'backbone':40s} {'ok':3s} {'params':>7s} {'s/step':>7s} {'vocab':>7s}")
    print("-" * 70)
    for r in rows:
        print(
            f"{r['name']:40s} {'YES' if r['ok'] else 'no ':3s} "
            f"{r.get('params_m', '-'):>7} {r.get('step_s', '-'):>7} {r.get('vocab', '-'):>7}"
        )
        if not r["ok"]:
            print(f"    ↳ {r['error']}")
    usable = [r["name"] for r in rows if r["ok"]]
    print("\n可用主干:", usable)
    return 0


if __name__ == "__main__":
    sys.exit(main())
