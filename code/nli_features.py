"""用现成 NLI 模型给每个 (reference, answer) 对打"矛盾/中立/蕴含"三分，作为极性证据。

动机：SRA 的 5 类标签里，incomplete 与 contradictory 的差别是**极性**——答案是否与参考
相冲突。答案级标签不给这个信号，编码器只能从"都对不上"里猜。一个在 MNLI 上训好的
自然语言推理模型恰好提供这一维证据，且不需要 SRA 标注。

两个方向都算：
  fwd = NLI(reference -> answer)     答案是否被参考蕴含
  bwd = NLI(answer -> reference)     答案是否蕴含参考（学生说得比参考多/矛盾）

输出 reports/nli_<corpus>_<split>.parquet，列 idx + 6 个概率，按行序对齐原始数据。

用法：
    python3 code/nli_features.py --corpus beetle --split train --device cpu
    python3 code/nli_features.py --all --device mps
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

WORK = pathlib.Path(__file__).resolve().parents[1]
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir(parents=True, exist_ok=False)
os.environ.setdefault("TMPDIR", str(TMP))
sys.path.insert(0, str(WORK / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cgap.data import load  # noqa: E402

MODEL_DIR = WORK / "models" / "roberta-large-mnli"
SPLITS = ["train", "test_ua", "test_uq", "test_ud"]
# roberta-large-mnli 的标签顺序：0 contradiction, 1 neutral, 2 entailment
COLS = ["fwd_con", "fwd_neu", "fwd_ent", "bwd_con", "bwd_neu", "bwd_ent"]


def compute(corpus: str, split: str, device: str, max_len: int, bs: int) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    df = load(corpus, split)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()

    def infer(pairs: list[tuple[str, str]]) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(pairs), bs):
                chunk = pairs[i : i + bs]
                enc = tok([a for a, _ in chunk], [b for _, b in chunk], truncation=True,
                          max_length=max_len, padding=True, return_tensors="pt").to(device)
                prob = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
                out.append(prob)
        return np.concatenate(out)

    refs = df["reference"].fillna("").tolist()
    ans = df["answer"].fillna("").tolist()
    fwd = infer(list(zip(refs, ans)))   # reference -> answer
    bwd = infer(list(zip(ans, refs)))   # answer -> reference
    feats = np.concatenate([fwd, bwd], axis=1)
    out = pd.DataFrame(feats, columns=COLS)
    out.insert(0, "idx", np.arange(len(df)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="beetle")
    ap.add_argument("--split", default="train")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()

    jobs = [(c, s) for c in ["beetle", "scientsbank"] for s in SPLITS] if args.all else [(args.corpus, args.split)]
    for corpus, split in jobs:
        try:
            df = load(corpus, split)
        except Exception:
            continue
        dst = WORK / "reports" / f"nli_{corpus}_{split}.parquet"
        if dst.exists():
            print(f"skip {dst.name}")
            continue
        feats = compute(corpus, split, args.device, args.max_len, args.bs)
        assert len(feats) == len(df)
        feats.to_parquet(dst, index=False)
        print(f"{dst.name:34s} n={len(feats)}  "
              f"mean P(con) fwd={feats['fwd_con'].mean():.3f} bwd={feats['bwd_con'].mean():.3f}")


if __name__ == "__main__":
    main()
