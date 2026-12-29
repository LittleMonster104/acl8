"""本地 LLM zero/few-shot 基线（全本地，不调用任何商业 API）。

ACL Main 的审稿人几乎必然会问"和 LLM 比怎么样"。全本地约束下只能用小型 instruct
模型（默认 Qwen2.5-1.5B-Instruct），论文里如实写明规模。

只生成一个字母，解析失败单独统计并如实报告（这是 LLM 基线的重要劣势之一）。

用法：
    python3 code/run_llm_baseline.py --shots 0
    python3 code/run_llm_baseline.py --shots 3 --corpus beetle --split test_ua
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import tempfile
import time

WORK = pathlib.Path(__file__).resolve().parents[1]
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir(parents=True)
os.environ["TMPDIR"] = str(TMP)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)
sys.path.insert(0, str(WORK / "code"))

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from cgap.data import SETTINGS, load
from eval.metrics import evaluate

LETTERS = ["A", "B", "C", "D", "E"]
LABEL_OF_LETTER = dict(zip(LETTERS, [0, 1, 2, 3, 4]))  # A=correct B=contra C=incomp D=irrel E=non_domain

CATS = """A. correct        — contains all required information, nothing wrong
B. contradictory  — states something that contradicts the reference answer
C. incomplete     — on topic and not wrong, but missing required information
D. irrelevant     — does not address the question (but is science-related)
E. non_domain     — not a science answer at all"""

SYS = """You are an experienced science teacher grading short constructed responses.
You always answer with a single capital letter and nothing else."""


def build_prompt(q: str, r: str, a: str, shots: list[tuple[str, str, str, str]] | None) -> str:
    parts = [SYS, "", "Categories:", CATS, ""]
    if shots:
        parts.append("Examples:")
        for qq, rr, aa, letter in shots:
            parts += [
                f"Question: {qq}",
                f"Reference answer: {rr}",
                f"Student answer: {aa}",
                f"Category: {letter}",
                "",
            ]
    parts += [
        "Now classify this one.",
        f"Question: {q}",
        f"Reference answer: {r}",
        f"Student answer: {a}",
        "Category:",
    ]
    return "\n".join(parts)


def pick_shots(train: pd.DataFrame, k: int, seed: int) -> list[tuple[str, str, str, str]]:
    """每种标签抽 ceil(k/5) 个，保证示例覆盖全部类，避免示例偏置。"""
    if k <= 0:
        return []
    rng = np.random.default_rng(seed)
    per = max(1, k // 5)
    shots = []
    for lab in range(5):
        sub = train[train["label"] == lab]
        if len(sub) == 0:
            continue
        idx = rng.choice(len(sub), min(per, len(sub)), replace=False)
        for i in idx:
            row = sub.iloc[int(i)]
            shots.append((row["question"], row["reference"], row["answer"], LETTERS[lab]))
    return shots[:k] if k <= 5 else shots


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=0, help="调试用，限制样本数")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = WORK / "models" / args.model.replace("/", "__")
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"模型缺失：{path}，先跑 code/fetch_llm.py")

    if args.device == "auto":
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        dev = args.device
    tok = AutoTokenizer.from_pretrained(str(path))
    # decoder-only 批量生成必须左填充；右填充会让短样本的生成位置错位，
    # 实测解析失败率高达 75%（4 条里 3 条无字母输出）。
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # CPU 后端对 float16 算子支持有限，强制 float32；MPS 用 float16 省显存。
    dtype = torch.float16 if dev == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype).to(dev).eval()
    print(f"[llm] {args.model} on {dev}, shots={args.shots}")

    settings = SETTINGS
    if args.corpus and args.split:
        settings = [(args.corpus, args.split)]

    rows = []
    for corpus, split in settings:
        train = load(corpus, "train")
        test = load(corpus, split)
        if args.limit:
            test = test.head(args.limit)
        shots = pick_shots(train, args.shots, seed=0)

        preds, failed = [], 0
        t0 = time.time()
        for i in range(0, len(test), args.bs):
            batch = test.iloc[i : i + args.bs]
            prompts = [build_prompt(r["question"], r["reference"], r["answer"], shots) for _, r in batch.iterrows()]
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
                )
                for p in prompts
            ]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(dev)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
            gen = tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for g in gen:
                m = re.search(r"[ABCDE]", g.upper())
                if m:
                    preds.append(LABEL_OF_LETTER[m.group(0)])
                else:
                    failed += 1
                    preds.append(-1)  # 解析失败：单独统计，不偷偷折算成某一类
            if (i // args.bs) % 20 == 0:
                print(f"  {split} {i + len(batch)}/{len(test)}  {time.time() - t0:.0f}s", flush=True)

        preds = np.array(preds)
        valid = preds >= 0
        # 指标只在可解析样本上算，同时报告解析失败率
        m = evaluate(test["label"].to_numpy()[valid], preds[valid])
        m.update(
            {
                "corpus": corpus, "split": split, "shots": args.shots, "model": args.model,
                "parse_fail_rate": round(float((~valid).mean()), 4), "n": int(len(test)),
            }
        )
        rows.append(m)
        print(f"\n{census_fmt(m)}")

    tag = f"llm-{args.model.split('/')[-1]}-{args.shots}shot"
    # 单设定运行时把语料/划分写进目录名，避免两次运行互相覆盖 metrics.json
    if args.corpus and args.split:
        tag += f"-{args.corpus}-{args.split}"
    out = WORK / "experiments" / tag
    if not out.is_dir():
        out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {out/'metrics.json'}")
    return 0


def census_fmt(m: dict) -> str:
    return (
        f"{m['corpus']}/{m['split']:9s} f1_5={m['macro_f1_5']:.4f} f1_3={m['macro_f1_3']:.4f} "
        f"acc2={m['accuracy_2']:.4f} swap={m['inc_con_swap_rate']:.4f} fail={m['parse_fail_rate']:.3f}"
    )


if __name__ == "__main__":
    sys.exit(main())
