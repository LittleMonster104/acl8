"""环境自检：确认本机能否端到端跑 DeBERTa（torch + MPS + 分词器 + 前向反向）。

运行：python3 code/probe_env.py
要点：本机沙箱禁止删除 /var/folders 与 /private/tmp 下的文件，Python 的 tempfile
自检会因此失败。脚本第一件事就是把 tempfile 指到工作区内可写目录。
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)

import warnings

warnings.filterwarnings("ignore")


def main() -> int:
    print("tmpdir :", tempfile.gettempdir())

    import torch

    print("torch  :", torch.__version__, "| mps:", torch.backends.mps.is_available())

    import transformers

    print("transformers:", transformers.__version__)

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = "microsoft/deberta-v3-base"
    # transformers 5.x 的 fast 路径要求 tiktoken 才能读 spm.model；
    # 慢速路径只要 sentencepiece，本机已装，因此显式关闭 fast。
    tok = AutoTokenizer.from_pretrained(name, use_fast=False)
    print("tokenizer ok | vocab:", tok.vocab_size)
    print("tokenize  :", tok.tokenize("Rub them together.")[:12])

    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=5)
    print("params    :", round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "M")

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        model = model.to(dev)
        batch = tok(
            ["[Q] why? [R] friction [A] rub them together"] * 8,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(dev)
        t0 = time.time()
        for _ in range(3):
            out = model(**batch, labels=torch.zeros(8, dtype=torch.long, device=dev))
            out.loss.backward()
            model.zero_grad(set_to_none=True)
        dt = (time.time() - t0) / 3
        print(f"step ok   : device={dev} {dt:.2f}s/batch(8) loss={out.loss.item():.3f}")
    except Exception as exc:  # MPS 算子不支持时退回 CPU
        print(f"mps FAIL  : {type(exc).__name__}: {str(exc)[:200]}")
        dev = "cpu"
        model = model.to(dev)
        batch = tok(
            ["[Q] why? [R] friction [A] rub them together"] * 8,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(dev)
        t0 = time.time()
        for _ in range(3):
            out = model(**batch, labels=torch.zeros(8, dtype=torch.long, device=dev))
            out.loss.backward()
            model.zero_grad(set_to_none=True)
        print(f"step ok   : device=cpu {(time.time() - t0) / 3:.2f}s/batch(8)")

    print("RESULT: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
