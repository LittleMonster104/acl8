"""极性专家：只在 contradictory(1) 与 incomplete(2) 上训练的二分类器。

动机：5-way 模型同时要分五个类，inc/con 边界在共享容量里被稀释；若把这一对单独
交给一个专家，并让它的判定阈值在 dev 上标定，再用于级联覆写，可能比
"在共享输出上加辅助损失"更直接（后者已证伪）。

输出：
  experiments/binary-<corpus>-<split>-s<seed>/{metrics.json,preds.npz}
  preds.npz 里含 test/dev 的 p_con（对**全部**样本打分，便于级联覆写）。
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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from cgap.data import load  # noqa: E402
from eval.metrics import evaluate  # noqa: E402

MODEL_DIR = WORK / "models" / "roberta-base"
SEP = "</s>"


class DS(Dataset):
    def __init__(self, df, tok, max_len):
        self.df = df.reset_index(drop=True)
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        e = self.tok(f"{r['question']} {SEP} {r['reference']} {SEP} {r['answer']}",
                     truncation=True, max_length=self.max_len)
        y = 1 if int(r["label"]) == 1 else 0  # 1 = contradictory, 0 = incomplete
        return {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"], "y": y}


def collate(batch, pad_id):
    w = max(len(b["input_ids"]) for b in batch)
    ids = torch.tensor([b["input_ids"] + [pad_id] * (w - len(b["input_ids"])) for b in batch])
    msk = torch.tensor([b["attention_mask"] + [0] * (w - len(b["attention_mask"])) for b in batch])
    y = torch.tensor([b["y"] for b in batch], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": msk, "y": y}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="beetle")
    ap.add_argument("--split", default="test_ua")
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
    dev_all = train[train["question"].isin(dev_qs)].reset_index(drop=True)
    tr_all = train[~train["question"].isin(dev_qs)].reset_index(drop=True)
    tr = tr_all[tr_all["label"].isin([1, 2])].reset_index(drop=True)
    dev = dev_all[dev_all["label"].isin([1, 2])].reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), num_labels=2).to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1
    cf = lambda b: collate(b, pad_id)  # noqa: E731
    tr_dl = DataLoader(DS(tr, tok, args.max_len), batch_size=args.bs, shuffle=True, collate_fn=cf)
    dev_dl = DataLoader(DS(dev, tok, args.max_len), batch_size=32, collate_fn=cf)
    test_dl = DataLoader(DS(test, tok, args.max_len), batch_size=32, collate_fn=cf)

    n_pos = int((tr["label"] == 1).sum())
    n_neg = int((tr["label"] == 2).sum())
    w = torch.tensor([len(tr) / (2 * max(n_neg, 1)), len(tr) / (2 * max(n_pos, 1))],
                     dtype=torch.float, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(tr_dl) * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(1, int(steps * 0.1)),
                           max(0.0, (steps - s) / max(1, steps - int(steps * 0.1)))))

    def p_con(loader) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for b in loader:
                z = model(input_ids=b["input_ids"].to(device),
                          attention_mask=b["attention_mask"].to(device)).logits.float()
                out.append(F.softmax(z, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    best, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        for b in tr_dl:
            z = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
            loss = F.cross_entropy(z, b["y"].to(device), weight=w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        pd = (p_con(dev_dl) > 0.5).astype(int)
        f1 = evaluate(dev["label"].to_numpy(), np.where(pd == 1, 1, 2))["macro_f1_5"]
        print(f"epoch {ep + 1}: dev(inc/con) macro-F1={f1:.4f}", flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)

    res = {"corpus": args.corpus, "split": args.split, "seed": args.seed,
           "dev_binary_f1": round(float(best), 4), "n_train": len(tr), "n_pos": n_pos, "n_neg": n_neg}
    out = pathlib.Path(args.out) if args.out else WORK / "experiments" / f"binary-{args.corpus}-{args.split}-s{args.seed}"
    if not out.is_dir():
        out.mkdir(parents=True)
    # 对**全量** dev / test 打分，便于级联按行号直接对齐
    dev_all_dl = DataLoader(DS(dev_all, tok, args.max_len), batch_size=32, collate_fn=cf)
    np.savez_compressed(out / "preds.npz",
                        test_p_con=p_con(test_dl), dev_p_con=p_con(dev_all_dl),
                        dev_y=dev_all["label"].to_numpy())
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
