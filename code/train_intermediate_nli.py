"""P1-4：在公开 MNLI 上做中间任务微调，产出可直接被 train_neural.py 加载的主干。

动机：v3 论文唯一正向结果是"换成 NLI 预训练主干有效"，但那是观察，不是因果证据，
且换主干同时改了参数量。本脚本把 NLI 知识做成**可操作、可消融的干预**：
同一个 roberta-base，先在 MNLI 上学 1 个 epoch，再用完全相同配置微调 SRA。

关键对照 --shuffle-labels：同样的样本、同样的步数、同样的标签分布，只把标签打乱。
若 real 有效而 shuffled 无效，则增益来自 NLI 任务知识，而不是"多训练了一段时间"。

用法：
    python3 code/train_intermediate_nli.py --tag mnli-real-s0 --seed 0
    python3 code/train_intermediate_nli.py --tag mnli-shuf-s0 --seed 0 --shuffle-labels
产物：models/intermediate/<tag>/（含 config/tokenizer/权重 + intermediate_config.json）

数据：data/public/nli/mnli_train.parquet，来自 nyu-mll/glue 的 mnli 划分（公开），
经 hf-mirror.com 下载；GLUE 标签 0=entailment / 1=neutral / 2=contradiction。
不构建、不标注、不修改任何语料。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

_TMP = ROOT / ".tmp"
if not _TMP.is_dir():
    _TMP.mkdir()
os.environ.setdefault("TMPDIR", str(_TMP))
tempfile.tempdir = str(_TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA = ROOT / "data" / "public" / "nli" / "mnli_train.parquet"
BASE = ROOT / "models" / "roberta-base"


class NLIDS(Dataset):
    def __init__(self, df: pd.DataFrame, tok, max_len: int):
        enc = tok(df["premise"].astype(str).tolist(),
                  df["hypothesis"].astype(str).tolist(),
                  truncation=True, max_length=max_len)
        self.enc = enc
        self.labels = df["label"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        return {k: v[i] for k, v in self.enc.items()} | {"label": self.labels[i]}


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"], dtype=torch.long)
        mask[i, :k] = 1
        if "token_type_ids" in b:
            pass  # RoBERTa 不用 token_type_ids；保持与 train_neural.py 输入一致
    return {"input_ids": ids, "attention_mask": mask,
            "label": torch.tensor([b["label"] for b in batch], dtype=torch.long)}


def save_local(model, tok, out: Path) -> None:
    """纯直接写盘保存主干；不调用任何 transformers.save_pretrained。

    本机沙箱会拦截 HF 保存 API 创建的临时文件删除（`.tmpXXXX` + os.replace），
    实测 config.save_pretrained / tok.save_pretrained / model.save_pretrained 都可能触发。
    因此这里：手写 config.json、从基座目录复制 tokenizer 文件、用 safetensors
    直接 serialize 权重到最终路径，全程不产生临时文件。
    """
    import shutil
    from safetensors.torch import save as serialize_bytes

    labels = ["entailment", "neutral", "contradiction"]
    cfg = model.config.to_dict()
    cfg["architectures"] = ["RobertaForSequenceClassification"]
    cfg["num_labels"] = len(labels)
    cfg["id2label"] = {i: t for i, t in enumerate(labels)}
    cfg["label2id"] = {t: i for i, t in enumerate(labels)}
    (out / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    for fn in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
               "special_tokens_map.json", "added_tokens.json"]:
        src, dst = BASE / fn, out / fn
        if src.exists() and not dst.exists():
            shutil.copyfile(src, dst)

    sd, seen = {}, set()
    for k, v in model.state_dict().items():
        t = v.detach().cpu().contiguous()
        sig = (t.data_ptr(), t.numel(), t.element_size())
        if sig in seen:            # safetensors 不允许共享存储的张量
            continue
        seen.add(sig)
        sd[k] = t
    # safetensors 0.8 的 save_file 会在同目录写 .tmpXXXX 再 os.replace，沙箱拦截删除；
    # 改用返回字节的 save + write_bytes，一次直接写最终路径。
    (out / "model.safetensors").write_bytes(
        serialize_bytes(sd, metadata={"format": "pt"}))
    print(f"[save_local] {out} | tensors={len(sd)} | tokenizer from {BASE}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="输出目录名，如 mnli-real-s0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=50000, help="使用的 MNLI 样本数（固定种子采样）")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--shuffle-labels", action="store_true",
                    help="对照：同一样本、同一步数，只打乱标签")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    if not DATA.exists():
        raise SystemExit(f"缺少公开 MNLI 数据：{DATA}")
    df = pd.read_parquet(DATA)
    if args.n < len(df):
        df = df.iloc[np.sort(rng.choice(len(df), args.n, replace=False))].reset_index(drop=True)
    if args.shuffle_labels:
        df = df.copy()
        df["label"] = rng.permutation(df["label"].to_numpy())
    print(f"[nli] n={len(df)} shuffle_labels={args.shuffle_labels} "
          f"label_dist={df['label'].value_counts().sort_index().to_dict()}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BASE))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(BASE), num_labels=3, ignore_mismatched_sizes=True
    ).to(device)
    ds = NLIDS(df, tok, args.max_len)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True,
                    collate_fn=lambda b: collate(b, pad_id))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    model.train()
    step, total_loss = 0, 0.0
    for ep in range(args.epochs):
        for b in dl:
            out = model(input_ids=b["input_ids"].to(device),
                        attention_mask=b["attention_mask"].to(device),
                        labels=b["label"].to(device))
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            total_loss += float(loss.item())
            step += 1
            if step % 200 == 0:
                print(f"  step {step}/{len(dl) * args.epochs} "
                      f"loss={total_loss / step:.4f}", flush=True)

    out = ROOT / "models" / "intermediate" / args.tag
    if not out.is_dir():
        out.mkdir(parents=True)
    save_local(model, tok, out)
    cfg = {
        "tag": args.tag, "base_model": str(BASE), "data": str(DATA),
        "n": int(len(df)), "seed": args.seed, "epochs": args.epochs,
        "bs": args.bs, "lr": args.lr, "max_len": args.max_len,
        "device": args.device, "shuffle_labels": args.shuffle_labels,
        "steps": step, "mean_loss": round(total_loss / max(step, 1), 4),
        "label_map": {"0": "entailment", "1": "neutral", "2": "contradiction"},
    }
    (out / "intermediate_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out} | {json.dumps(cfg, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
