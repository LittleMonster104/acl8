"""神经实验矩阵运行器：按 (语料, 划分, 模式, seed) 批量调用 train_neural.py。

每个 run 的指标写入 experiments/neural-<corpus>-<split>-<mode>-s<seed>/metrics.json，
并汇总到 experiments/neural_matrix_summary.json，便于直接生成论文表格。

用法：
    # 关键对照：同一设定下 ce 与 ce_pair
    python3 code/run_neural_matrix.py --only beetle:test_ua --modes ce,ce_pair --seeds 0

    # 全量（5 设定 × 2 模式 × 3 seed）
    python3 code/run_neural_matrix.py --modes ce,ce_pair --seeds 0,1,2

断点续跑：已存在 metrics.json 的 run 默认跳过，加 --force 强制重跑。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
SETTINGS = [
    ("beetle", "test_ua"),
    ("beetle", "test_uq"),
    ("scientsbank", "test_ua"),
    ("scientsbank", "test_uq"),
    ("scientsbank", "test_ud"),
]


def run_one(corpus: str, split: str, mode: str, seed: int, model: str, epochs: int, bs: int, force: bool) -> dict | None:
    out = WORK / "experiments" / f"neural-{corpus}-{split}-{mode}-s{seed}"
    mf = out / "metrics.json"
    if mf.exists() and not force:
        d = json.loads(mf.read_text(encoding="utf-8"))
        print(f"  SKIP {corpus}/{split}/{mode}/s{seed}  f1_5={d.get('macro_f1_5'):.4f}")
        return d

    cmd = [
        sys.executable,
        str(WORK / "code" / "train_neural.py"),
        "--corpus", corpus,
        "--split", split,
        "--mode", mode,
        "--seed", str(seed),
        "--model", model,
        "--epochs", str(epochs),
        "--bs", str(bs),
        "--out", str(out),
    ]
    t0 = time.time()
    print(f"  RUN  {corpus}/{split}/{mode}/s{seed} ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(WORK))
    dt = time.time() - t0
    if proc.returncode != 0 or not mf.exists():
        tail = (proc.stderr or proc.stdout or "")[-800:]
        print(f"  FAIL {corpus}/{split}/{mode}/s{seed} ({dt:.0f}s)\n{tail}")
        return None
    d = json.loads(mf.read_text(encoding="utf-8"))
    print(f"  done {corpus}/{split}/{mode}/s{seed}  f1_5={d['macro_f1_5']:.4f} "
          f"swap={d.get('inc_con_swap_rate'):.4f} dev={d.get('dev_macro_f1_5'):.4f}  ({dt:.0f}s)")
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="逗号分隔的 corpus:split，限定子集")
    ap.add_argument("--modes", default="ce,ce_pair")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    settings = SETTINGS
    if args.only:
        want = {tuple(s.split(":")) for s in args.only.split(",")}
        settings = [s for s in SETTINGS if s in want]
    modes = args.modes.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]

    total = len(settings) * len(modes) * len(seeds)
    print(f"计划 {total} 个 run | model={args.model} epochs={args.epochs} bs={args.bs}")
    t0 = time.time()
    results = []
    for corpus, split in settings:
        for mode in modes:
            for seed in seeds:
                d = run_one(corpus, split, mode, seed, args.model, args.epochs, args.bs, args.force)
                if d:
                    results.append(
                        {
                            "corpus": corpus, "split": split, "mode": mode, "seed": seed,
                            "macro_f1_5": d.get("macro_f1_5"),
                            "macro_f1_3": d.get("macro_f1_3"),
                            "accuracy_2": d.get("accuracy_2"),
                            "inc_con_swap_rate": d.get("inc_con_swap_rate"),
                            "dev_macro_f1_5": d.get("dev_macro_f1_5"),
                            "model": args.model,
                        }
                    )

    summary = WORK / "experiments" / "neural_matrix_summary.json"
    old = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else []
    key = lambda r: (r["corpus"], r["split"], r["mode"], r["seed"], r.get("model"))  # noqa: E731
    merged = {key(r): r for r in old}
    merged.update({key(r): r for r in results})
    rows = sorted(merged.values(), key=key)
    summary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n完成 {len(results)}/{total}，总耗时 {(time.time() - t0) / 60:.1f} 分钟")
    print(f"{'setting':26s} {'mode':9s} {'seed':4s} {'f1_5':>7s} {'f1_3':>7s} {'acc2':>7s} {'swap':>7s}")
    for r in results:
        print(
            f"{r['corpus'] + '/' + r['split']:26s} {r['mode']:9s} {r['seed']:<4d} "
            f"{r['macro_f1_5']:7.4f} {r['macro_f1_3']:7.4f} {r['accuracy_2']:7.4f} "
            f"{r['inc_con_swap_rate']:7.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
