"""统计 Q/R/A 拼接后的 token 长度分布，用于确定 MAX_LEN 与是否值得动态 padding。

用法：python3 code/check_lengths.py
"""

import os
import pathlib
import sys
import tempfile

WORK = pathlib.Path(__file__).resolve().parent.parent
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir()
os.environ["TMPDIR"] = str(TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)
sys.path.insert(0, str(WORK / "code"))

import warnings

warnings.filterwarnings("ignore")

import numpy as np
from transformers import AutoTokenizer

from cgap.data import FILES, load


def main() -> int:
    tok = AutoTokenizer.from_pretrained(str(WORK / "models" / "roberta-base"))
    for corpus in FILES:
        df = load(corpus, "train")
        texts = (df["question"] + " " + df["reference"] + " " + df["answer"]).tolist()
        lens = np.array([len(tok(t)["input_ids"]) for t in texts])
        q = np.percentile(lens, [50, 90, 95, 99, 100]).astype(int)
        print(
            f"{corpus:12s} n={len(lens):5d}  p50={q[0]:4d} p90={q[1]:4d} "
            f"p95={q[2]:4d} p99={q[3]:4d} max={q[4]:4d}  mean={lens.mean():.0f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
