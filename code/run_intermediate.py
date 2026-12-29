"""P1-4 编排：MNLI 中间任务微调 → SRA 微调，含打乱标签对照。

实验逻辑（全部公开数据、全部本地）：
    base                → SRA            （已有基线 v4）
    base → MNLI(real)   → SRA            （任务知识干预）
    base → MNLI(shuf)   → SRA            （同样本/同步数/同标签分布的对照）
    roberta-large-mnli  → SRA            （已有的上界参考）

若 real 显著优于 shuf 且接近 large-mnli，则 v3 的"knowledge-limited"从观察升级为
可复现的因果结论，并给出一个不依赖大模型的可操作方法。

用法：
    python3 code/run_intermediate.py --dry-run
    python3 code/run_intermediate.py --seeds 0,1,2 --nli-n 50000
（不要与 MPS 上的 P0/v4 并行运行；等前一个后台任务结束再启动。）
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models" / "intermediate"
SETTINGS = [("beetle", "test_ua", 96), ("beetle", "test_uq", 96)]
VARIANTS = ["real", "shuf"]


def train_intermediate(variant: str, seed: int, args) -> Path | None:
    tag = f"mnli-{variant}-s{seed}"
    out = MODELS / tag
    cfg = out / "intermediate_config.json"
    if cfg.exists() and not args.force:
        print(f"[skip] intermediate {tag}", flush=True)
        return out
    cmd = [sys.executable, str(ROOT / "code" / "train_intermediate_nli.py"),
           "--tag", tag, "--seed", str(seed), "--n", str(args.nli_n),
           "--device", args.device]
    if variant == "shuf":
        cmd.append("--shuffle-labels")
    print(f"[RUN ] intermediate {tag} ...", flush=True)
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if p.returncode != 0 or not cfg.exists():
        print(f"[FAIL] {tag} rc={p.returncode}\n{(p.stderr or p.stdout)[-1200:]}", flush=True)
        return None
    return out


def train_sra(variant: str, seed: int, model_path: Path, setting, args) -> dict | None:
    corpus, split, max_len = setting
    name = f"int-{variant}-{split.replace('test_', '')}-s{seed}"
    mfile = EXPS / name / "metrics.json"
    if mfile.exists() and not args.force:
        print(f"[skip] {name}", flush=True)
        return None
    cmd = [sys.executable, str(ROOT / "code" / "train_neural.py"),
           "--corpus", corpus, "--split", split, "--mode", "ce",
           "--model", str(model_path), "--seed", str(seed),
           "--device", args.device, "--no-deterministic",
           "--max_len", str(max_len), "--epochs", str(args.epochs),
           "--save_pred", "--out", str(EXPS / name)]
    t0 = time.time()
    print(f"[RUN ] {name} ...", flush=True)
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0 or not mfile.exists():
        print(f"[FAIL] {name} rc={p.returncode} ({dt:.0f}s)\n"
              f"{(p.stderr or p.stdout or '')[-1200:]}", flush=True)
        return None
    m = json.loads(mfile.read_text(encoding="utf-8"))
    rec = {"name": name, "variant": variant, "seed": seed, "corpus": corpus,
           "split": split, "model": str(model_path), "max_len": max_len,
           "device": args.device, "seconds": round(dt, 1), "cmd": " ".join(cmd),
           **{k: m.get(k) for k in
              ["macro_f1_5", "macro_f1_3", "inc_con_swap_rate", "dev_macro_f1_5"]}}
    with (REPORTS / "intermediate.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[done] {name:26s} f1_5={rec['macro_f1_5']:.4f} "
          f"swap={rec['inc_con_swap_rate']:.4f} {dt:.0f}s", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--nli-n", type=int, default=50000)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]

    if args.dry_run:
        for s in seeds:
            for v in VARIANTS:
                print(f"# intermediate mnli-{v}-s{s}")
                for corpus, split, ml in SETTINGS:
                    print(f"train_neural.py --corpus {corpus} --split {split} "
                          f"--model models/intermediate/mnli-{v}-s{s} --seed {s} "
                          f"--max_len {ml} --epochs {args.epochs}")
        return

    if not MODELS.is_dir():
        MODELS.mkdir(parents=True)
    t_all = time.time()
    for s in seeds:
        for v in VARIANTS:
            mp = train_intermediate(v, s, args)
            if mp is None:
                continue
            for setting in SETTINGS:
                train_sra(v, s, mp, setting, args)
    print(f"done in {(time.time() - t_all) / 60:.1f} min -> reports/intermediate.jsonl",
          flush=True)


if __name__ == "__main__":
    main()
