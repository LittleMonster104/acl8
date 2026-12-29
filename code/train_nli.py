"""在编码器输出上外接"极性证据"（NLI 三分概率），检验它是否降低缺/错混淆。

与 train_neural.py 的区别只有一处：logits = W·[CLS] + V·nli_features，
其中 nli_features 由 code/nli_features.py 预算好并冻结（不反向传播）。

为什么这可能有效：SRA 的答案级标签里，incomplete 与 contradictory 的差别是极性，
标签本身不提供这一维证据。MNLI 模型提供的是**外部、未标注 SRA、但与当前参考答案配对**
的证据，因此它是一个真正加了信息的干预，而不是重新参数化。

对照（关键）：
  --nli none      纯 CE（同架构，少 30 个参数）
  --nli perm      把特征在 split 内随机置换（同分布、对应关系被破坏）
  --nli real      真实特征

用法：
    python3 code/train_nli.py --corpus beetle --split test_ua --nli real --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys

WORK = pathlib.Path(__file__).resolve().parents[1]
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir(parents=True, exist_ok=False)
os.environ.setdefault("TMPDIR", str(TMP))
sys.path.insert(0, str(WORK / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

from cgap.data import load  # noqa: E402
from eval.metrics import evaluate  # noqa: E402

MODEL_DIR = WORK / "models" / "roberta-base"
COLS = ["fwd_con", "fwd_neu", "fwd_ent", "bwd_con", "bwd_neu", "bwd_ent"]


def sep_token(tok) -> str:
    return tok.sep_token or "</s>"


class FeatClf(nn.Module):
    def __init__(self, model_dir: pathlib.Path, n_out: int = 5, n_feat: int = 0):
        super().__init__()
        self.enc = AutoModel.from_pretrained(str(model_dir))
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(h, n_out)
        self.feat = nn.Linear(n_feat, n_out, bias=False) if n_feat else None

    def forward(self, input_ids, attention_mask, feats=None):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        z = self.head(self.drop(h))
        if self.feat is not None and feats is not None:
            z = z + self.feat(feats.float())
        return z


class DS(Dataset):
    def __init__(self, df: pd.DataFrame, feats: np.ndarray | None, tok, max_len: int):
        self.df = df.reset_index(drop=True)
        self.feats = feats
        self.tok = tok
        self.sep = sep_token(tok)
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        e = self.tok(f"{r['question']} {self.sep} {r['reference']} {self.sep} {r['answer']}",
                     truncation=True, max_length=self.max_len)
        out = {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"],
               "label": int(r["label"])}
        if self.feats is not None:
            out["feats"] = self.feats[i].astype("float32")
        return out


def collate(batch, pad_id: int) -> dict:
    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.tensor([b["input_ids"] + [pad_id] * (width - len(b["input_ids"])) for b in batch])
    msk = torch.tensor([b["attention_mask"] + [0] * (width - len(b["attention_mask"])) for b in batch])
    out = {"input_ids": ids, "attention_mask": msk,
           "label": torch.tensor([b["label"] for b in batch], dtype=torch.long)}
    if "feats" in batch[0]:
        out["feats"] = torch.tensor(np.stack([b["feats"] for b in batch]))
    return out


def load_feats(corpus: str, split: str, mode: str, seed: int) -> np.ndarray | None:
    if mode == "none":
        return None
    p = WORK / "reports" / f"nli_{corpus}_{split}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"先运行 code/nli_features.py 生成 {p}")
    df = pd.read_parquet(p).sort_values("idx")
    arr = df[COLS].to_numpy(dtype="float32")
    if mode == "perm":
        rng = np.random.default_rng(seed + 5501)
        arr = arr[rng.permutation(len(arr))]
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="beetle")
    ap.add_argument("--split", default="test_ua")
    ap.add_argument("--nli", default="real", choices=["none", "perm", "real"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--dev_frac", type=float, default=0.1)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "mps":
        torch.mps.manual_seed(args.seed)

    train, test = load(args.corpus, "train"), load(args.corpus, args.split)
    rng = np.random.default_rng(args.seed)
    qs = train["question"].unique()
    dev_qs = set(rng.choice(qs, max(1, int(len(qs) * args.dev_frac)), replace=False))
    is_dev = train["question"].isin(dev_qs).to_numpy()
    dev = train[is_dev].reset_index(drop=True)
    tr = train[~is_dev].reset_index(drop=True)

    ftr_all = load_feats(args.corpus, "train", args.nli, args.seed)
    fte = load_feats(args.corpus, args.split, args.nli, args.seed)
    n_feat = 0 if ftr_all is None else ftr_all.shape[1]
    ftr, fdv = (None, None) if ftr_all is None else (ftr_all[~is_dev], ftr_all[is_dev])

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = FeatClf(MODEL_DIR, 5, n_feat).to(device)
    print(f"[nli] mode={args.nli} n_feat={n_feat} params="
          f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1
    cf = lambda b: collate(b, pad_id)  # noqa: E731
    tr_dl = DataLoader(DS(tr, ftr, tok, args.max_len), batch_size=args.bs, shuffle=True, collate_fn=cf)
    dv_dl = DataLoader(DS(dev, fdv, tok, args.max_len), batch_size=32, collate_fn=cf)
    te_dl = DataLoader(DS(test, fte, tok, args.max_len), batch_size=32, collate_fn=cf)

    counts = tr["label"].value_counts().reindex(range(5), fill_value=0).to_numpy()
    cw = torch.tensor(np.where(counts > 0, len(tr) / (5 * np.maximum(counts, 1)), 0.0),
                      dtype=torch.float, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(tr_dl) * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(1, int(steps * 0.1)), max(0.0, (steps - s) / max(1, steps - int(steps * 0.1))))
    )

    def run(loader) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        preds, probs = [], []
        with torch.no_grad():
            for b in loader:
                feats = b["feats"].to(device) if "feats" in b else None
                z = model(b["input_ids"].to(device), b["attention_mask"].to(device), feats)
                p = F.softmax(z.float(), dim=-1).cpu().numpy()
                probs.append(p)
                preds.append(p.argmax(1))
        return np.concatenate(preds), np.concatenate(probs)

    best_dev, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        for b in tr_dl:
            feats = b["feats"].to(device) if "feats" in b else None
            z = model(b["input_ids"].to(device), b["attention_mask"].to(device), feats)
            loss = F.cross_entropy(z, b["label"].to(device), weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        dp, _ = run(dv_dl)
        dev_f1 = evaluate(dev["label"].to_numpy(), dp)["macro_f1_5"]
        print(f"epoch {ep + 1}: dev macro-F1={dev_f1:.4f}", flush=True)
        if dev_f1 > best_dev:
            best_dev = dev_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    pred, prob = run(te_dl)
    res = evaluate(test["label"].to_numpy(), pred, prob)
    res.update({"dev_macro_f1_5": round(float(best_dev), 4), "nli": args.nli, "n_feat": n_feat,
                "corpus": args.corpus, "split": args.split, "seed": args.seed})
    out = pathlib.Path(args.out) if args.out else WORK / "experiments" / f"nli-{args.corpus}-{args.split}-{args.nli}-s{args.seed}"
    if not out.is_dir():
        out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
