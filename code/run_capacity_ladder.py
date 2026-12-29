"""容量阶梯：把 RoBERTa-base 的训练容量按题目隔离地压低，得到一条
macro-F1 从 0.24 到 0.61 的曲线，用于检验 \budg 是否只是能力的替身。

设计
----
Beetle 训练集只有 33 个题目、3654 个答案，因此"按题目保留比例"是唯一
干净的容量旋钮：校准集（题目隔离 10% dev）保持不变，测试集不变，只有
训练题目数变化。三个档位：

  f050  保留约一半训练题目   macro-F1 约 0.24
  f065  保留约三分之二       macro-F1 约 0.35，与零样本 7B 对齐
  full  全量 + 6 epoch       macro-F1 约 0.61（沿用 v4 的 5 seeds）

每档 5 seeds，全部单 epoch 训练（full 档用既有产物，口径见 v4 记录）。

用法
    python3 code/run_capacity_ladder.py            # 跑缺的 run
    python3 code/run_capacity_ladder.py --dry-run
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

LADDER = [
    ("f050", 0.50),
    ("f065", 0.65),
]


def jobs(args: argparse.Namespace) -> list[dict]:
    seeds = [int(x) for x in args.seeds.split(",")]
    out = []
    for tag, frac in LADDER:
        for s in seeds:
            out.append(dict(
                tag=tag, frac=frac, seed=s,
                name=f"cap-beetle-uq-{tag}-s{s}",
            ))
    return out


def cmd(j: dict) -> list[str]:
    return [
        sys.executable, str(ROOT / "code" / "train_neural.py"),
        "--corpus", "beetle", "--split", "test_uq", "--model", "roberta-base",
        "--mode", "ce", "--seed", str(j["seed"]), "--device", "mps",
        "--max_len", "96", "--epochs", "1",
        "--train_frac", str(j["frac"]),
        "--save_pred", "--no-deterministic",
        "--out", str(EXPS / j["name"]),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    js = jobs(args)
    if args.dry_run:
        for j in js:
            print(" ".join(cmd(j)))
        print(f"# {len(js)} runs", file=sys.stderr)
        return

    log = REPORTS / "capacity_ladder.jsonl"
    t0 = time.time()
    done = 0
    for i, j in enumerate(js, 1):
        mfile = EXPS / j["name"] / "metrics.json"
        if mfile.exists():
            print(f"[{i}/{len(js)}] skip {j['name']}", flush=True)
            done += 1
            continue
        st = time.time()
        print(f"[{i}/{len(js)}] RUN {j['name']} frac={j['frac']} ...", flush=True)
        p = subprocess.run(cmd(j), cwd=str(ROOT), capture_output=True, text=True)
        dt = time.time() - st
        if p.returncode != 0 or not mfile.exists():
            print(f"[{i}/{len(js)}] FAIL {j['name']} rc={p.returncode} "
                  f"({dt:.0f}s)\n{(p.stderr or p.stdout or '')[-900:]}", flush=True)
            continue
        m = json.loads(mfile.read_text(encoding="utf-8"))
        rec = {"name": j["name"], "frac": j["frac"], "seed": j["seed"],
               "seconds": round(dt, 1),
               "macro_f1_5": m.get("macro_f1_5"),
               "accuracy_5": m.get("accuracy_5"),
               "dev_macro_f1_5": m.get("dev_macro_f1_5"),
               "n_train_rows": m.get("n_train_rows"),
               "n_dev_rows": m.get("n_dev_rows"),
               "cmd": " ".join(cmd(j))}
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done += 1
        print(f"[{i}/{len(js)}] {j['name']:26s} f1={rec['macro_f1_5']:.4f} "
              f"dev={rec['dev_macro_f1_5']:.4f} {dt:.0f}s", flush=True)
    print(f"done {done}/{len(js)} in {(time.time() - t0) / 60:.1f} min -> {log}",
          flush=True)


if __name__ == "__main__":
    main()
