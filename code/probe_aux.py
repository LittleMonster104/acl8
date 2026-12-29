"""表示探针：冻结编码器，检验表示里是否真的编码了 cov / pol / rel。

论文 §7.2 的内部证据。做法：
1. 加载 `--save_ckpt` 存下的最优权重；
2. 用 [CLS] 表示（分类头实际读的那一维）作为特征；
3. 在**训练集**上拟合三个逻辑回归探针，在**测试集**上评估。

若 N2（分解监督）的 pol 探针显著高于 N1（纯 CE），说明增益不是输出端"调阈值"，
而是编码器真的把"与参考答案矛盾"变成了线性可分的维度。

用法：
    python3 code/probe_aux.py --ckpt experiments/main/beetle-test_ua-ce-s0/ckpt.pt \
                              --ckpt experiments/main/beetle-test_ua-ce_mtl-s0/ckpt.pt
"""

from __future__ import annotations

import argparse
import json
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from cgap.data import load  # noqa: E402

AUX = {0: (1, 0, 1), 1: (0, 1, 1), 2: (0, 0, 1), 3: (0, 0, 0), 4: (0, 0, 0)}
AUX_NAMES = ["cov", "pol", "rel"]


def extract(ckpt_path: pathlib.Path, corpus: str, split: str, max_len: int, device: str) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(0)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(ck["model_path"])
    model = AutoModelForSequenceClassification.from_pretrained(ck["model_path"], num_labels=ck["n_out"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()

    def encode(df: pd.DataFrame) -> np.ndarray:
        reps = []
        with torch.no_grad():
            for i in range(0, len(df), 32):
                chunk = df.iloc[i : i + 32]
                texts = [
                    f"{q} {tok.sep_token} {r} {tok.sep_token} {a}"
                    for q, r, a in zip(chunk["question"], chunk["reference"], chunk["answer"])
                ]
                enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
                out = model.roberta(**enc).last_hidden_state[:, 0, :]
                reps.append(out.float().cpu().numpy())
        return np.concatenate(reps)

    tr, te = load(corpus, "train"), load(corpus, split)
    res = {"ckpt": str(ckpt_path), "mode": ck["mode"], "aux": ck["aux"], "seed": ck["seed"]}
    Xtr, Xte = encode(tr), encode(te)
    for j, name in enumerate(AUX_NAMES):
        ytr = np.array([AUX[int(l)][j] for l in tr["label"]])
        yte = np.array([AUX[int(l)][j] for l in te["label"]])
        if len(np.unique(ytr)) < 2:
            continue
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        res[f"probe_{name}_acc"] = round(float((pred == yte).mean()), 4)
        res[f"probe_{name}_f1"] = round(float(f1_score(yte, pred, zero_division=0)), 4)
        res[f"probe_{name}_majority"] = round(float(max(yte.mean(), 1 - yte.mean())), 4)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--corpus", default="beetle")
    ap.add_argument("--split", default="test_ua")
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="reports/probe_aux.json")
    args = ap.parse_args()

    rows = [extract(pathlib.Path(p), args.corpus, args.split, args.max_len, args.device) for p in args.ckpt]
    out = WORK / args.out
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in rows:
        print(f"{r['mode']:8s} aux={r['aux']:8s} "
              + "  ".join(f"{k.split('_')[1]}={r[k]:.3f}" for k in r if k.startswith("probe_") and k.endswith("_acc")))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
