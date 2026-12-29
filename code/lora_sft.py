#!/usr/bin/env python3
"""W5：在公开 SRA train 上手写 LoRA 微调 Qwen2.5-7B（三臂对照）。

臂与判据见 reports/W5_lora_plan.md（写死，不得事后放宽）。
  ce_lora           one-hot CE
  svs_lora          inc/con 软集合监督（ε=0.1769，来自 13 个公开 RoBERTa dev run）
  random_soft_lora  同样比例样本、同样 ε、partner 随机（零信息对照）

训练信号与 llm_probs.py 评估口径完全一致：左填充、取最后位置 logits、
按字母变体 logsumexp 得到 5 维 scores。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")
WORK = pathlib.Path(__file__).resolve().parents[1]
T = WORK / ".tmp"
if not T.is_dir():
    T.mkdir()
os.environ["TMPDIR"] = str(T)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(T)
sys.path.insert(0, str(WORK / "code"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from cgap.data import load  # noqa: E402
from llm_probs import build_prompt, letter_token_ids  # noqa: E402
from lora_common import LoRAAdapter  # noqa: E402

BASE = WORK / "models" / "Qwen__Qwen2.5-7B-Instruct"
EPSILON = 0.1769
PAIR = {1: 2, 2: 1}


def target_matrix(labels: np.ndarray, arm: str, rng: np.random.Generator,
                  eps: float) -> np.ndarray:
    t = np.zeros((len(labels), 5), dtype=np.float32)
    for i, y in enumerate(labels):
        t[i, y] = 1.0
    pair_idx = np.flatnonzero(np.isin(labels, [1, 2]))
    if arm == "ce_lora":
        return t
    if arm == "svs_lora":
        for i in pair_idx:
            y = int(labels[i])
            t[i, y] = 1.0 - eps
            t[i, PAIR[y]] = eps
        return t
    if arm == "random_soft_lora":
        # 软化同样数量的样本，但 partner 随机（排除「任何标签平滑都有效」）
        chosen = rng.choice(len(labels), size=len(pair_idx), replace=False)
        for i in chosen:
            y = int(labels[i])
            others = [k for k in range(5) if k != y]
            p = int(rng.choice(others))
            t[i, y] = 1.0 - eps
            t[i, p] = eps
        return t
    raise ValueError(arm)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="svs_lora",
                    choices=["ce_lora", "svs_lora", "random_soft_lora"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=200, help="训练样本数（smoke 用 200）")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--layers", default="", help="逗号分隔的层号，空=全部 28 层")
    ap.add_argument("--corpus", default="beetle")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    name = f"{args.arm}-{args.corpus}-s{args.seed}" + (f"-{args.tag}" if args.tag else "")
    out = WORK / "models" / "lora" / name
    if not out.is_dir():
        out.mkdir(parents=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(BASE))
    tok.padding_side = "left"
    tok.truncation_side = "left"           # 保住末尾的 "Category:"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ids = letter_token_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE), dtype=torch.float16, low_cpu_mem_usage=True).to(args.device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()                            # 关闭 dropout，保证可复现
    ad = LoRAAdapter(model, rank=args.rank, alpha=args.alpha,
                     layers=layers).to(args.device)
    opt = torch.optim.AdamW([p for p in ad.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0)

    df = load(args.corpus, "train")
    take = df.iloc[rng.permutation(len(df))[:min(args.n, len(df))]].reset_index(drop=True)
    labels = take["label"].to_numpy().astype(np.int64)
    targets = target_matrix(labels, args.arm, rng, EPSILON)
    texts = [tok.apply_chat_template(
        [{"role": "user", "content": build_prompt(
            str(r["question"]), str(r["reference"]), str(r["answer"]))}],
        tokenize=False, add_generation_prompt=True)
        for _, r in take.iterrows()]
    print(f"[lora_sft] {name} | n={len(take)} bs={args.bs} epochs={args.epochs} "
          f"layers={len(ad.specs)} eps={EPSILON} loaded={time.time()-t0:.1f}s", flush=True)

    losses = []
    for ep in range(args.epochs):
        order = rng.permutation(len(texts))
        for i in range(0, len(order), args.bs):
            sel = order[i:i + args.bs]
            enc = tok([texts[j] for j in sel], return_tensors="pt", padding=True,
                      truncation=True, max_length=args.max_len).to(args.device)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            scores = torch.stack([
                torch.logsumexp(logits[:, ids[k]], dim=-1) for k in range(5)
            ], dim=-1)
            tgt = torch.from_numpy(targets[sel]).to(args.device)
            loss = -(tgt * torch.log_softmax(scores, dim=-1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(round(float(loss), 4))
            if (i // args.bs) % 20 == 0:
                print(f"  ep{ep} {min(i+args.bs,len(order))}/{len(order)} "
                      f"loss={losses[-1]:.4f} {time.time()-t0:.0f}s", flush=True)
        print(f"[epoch {ep}] mean_loss={np.mean(losses):.4f}", flush=True)

    ad.save(out / "adapter.pt")
    rec = {"name": name, "arm": args.arm, "seed": args.seed, "corpus": args.corpus,
           "n": len(take), "epochs": args.epochs, "bs": args.bs, "lr": args.lr,
           "rank": args.rank, "alpha": args.alpha, "max_len": args.max_len,
           "epsilon": EPSILON, "layers": layers, "n_injected": len(ad.specs),
           "device": args.device, "seconds": round(time.time() - t0, 1),
           "loss_first": losses[0], "loss_last": losses[-1],
           "loss_mean": round(float(np.mean(losses)), 4)}
    (out / "metrics.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)
    print(f"-> {out/'adapter.pt'}", flush=True)
    ad.remove()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
