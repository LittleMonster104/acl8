"""按套件串行跑训练任务，逐条写 JSONL（可随时中断续跑）。

用法：
    python3 code/run_suite.py --suite sweep      # λ3 的 dev 选择
    python3 code/run_suite.py --suite main       # 主表：5 设定 × 2 模式 × 3 seed
    python3 code/run_suite.py --suite ablation   # 消融：random / no_pol / only_pol

设计要点：
- 每个任务的原始指标由 train_neural.py 写进 experiments/<name>/metrics.json，
  这里只做汇总，不重算，保证论文数字与产物一一对应。
- 已存在的 metrics.json 默认跳过，便于中断后继续（--force 可重跑）。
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

# 语料 -> 各设定的 max_len（按 p95 token 长度取，Beetle 短、SciEntsBank 长）
SETTINGS = [
    ("beetle", "test_ua", 96),
    ("beetle", "test_uq", 96),
    ("scientsbank", "test_ua", 144),
    ("scientsbank", "test_uq", 144),
    ("scientsbank", "test_ud", 144),
]
LAMBDA3 = 0.5  # 由 sweep 套件在 dev 上选定，写入 PROTOCOL.md


def job_name(corpus, split, mode, seed, extra=""):
    return f"{corpus}-{split}-{mode}{extra}-s{seed}"


def build_suite(suite: str, seeds: list[int]) -> list[dict]:
    jobs: list[dict] = []
    if suite == "sweep":
        # λ3 只在小规模子集上按 dev 选，避免测试集调参
        for lam in [0.25, 0.5, 1.0]:
            for corpus, split, ml in SETTINGS[:3]:
                for s in seeds:
                    jobs.append(dict(corpus=corpus, split=split, max_len=ml, mode="ce_mtl",
                                     seed=s, extra_args=["--lambda3", str(lam)],
                                     name=job_name(corpus, split, "ce_mtl", s, f"-l3{lam}")))
    elif suite == "main":
        for corpus, split, ml in SETTINGS:
            for mode in ["ce", "ce_mtl"]:
                for s in seeds:
                    extra = ["--lambda3", str(LAMBDA3)] if mode == "ce_mtl" else []
                    jobs.append(dict(corpus=corpus, split=split, max_len=ml, mode=mode,
                                     seed=s, extra_args=extra,
                                     name=job_name(corpus, split, mode, s)))
    elif suite == "ablation":
        # 在 Beetle/ua 与 SciEntsBank/ua 上做，足够说明机制
        for corpus, split, ml in [SETTINGS[0], SETTINGS[2]]:
            for aux in ["random", "no_pol", "only_pol"]:
                for s in seeds:
                    jobs.append(dict(corpus=corpus, split=split, max_len=ml, mode="ce_mtl",
                                     seed=s, extra_args=["--lambda3", str(LAMBDA3), "--aux", aux],
                                     name=job_name(corpus, split, "ce_mtl", s, f"-{aux}")))
    else:
        raise SystemExit(f"unknown suite: {suite}")
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["sweep", "main", "ablation"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]

    jobs = build_suite(args.suite, seeds)
    out_jsonl = REPORTS / f"suite_{args.suite}.jsonl"
    if args.force and out_jsonl.exists():
        out_jsonl.unlink()
    print(f"[{args.suite}] {len(jobs)} jobs -> {out_jsonl}", flush=True)

    t_all = time.time()
    for i, j in enumerate(jobs, 1):
        outdir = EXPS / j["name"]
        mfile = outdir / "metrics.json"
        if mfile.exists() and not args.force:
            print(f"[{i}/{len(jobs)}] skip {j['name']}", flush=True)
            continue
        cmd = [sys.executable, str(ROOT / "code/train_neural.py"),
               "--corpus", j["corpus"], "--split", j["split"], "--mode", j["mode"],
               "--seed", str(j["seed"]), "--epochs", str(args.epochs),
               "--device", args.device, "--no-deterministic",
               "--max_len", str(j["max_len"]), "--out", str(outdir)] + j["extra_args"]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        dt = time.time() - t0
        if p.returncode != 0 or not mfile.exists():
            print(f"[{i}/{len(jobs)}] FAIL {j['name']} rc={p.returncode}\n{p.stderr[-1200:]}", flush=True)
            continue
        m = json.loads(mfile.read_text())
        rec = dict(j, **{k: m.get(k) for k in
                         ["macro_f1_5", "macro_f1_3", "accuracy_2", "inc_con_swap_rate",
                          "dev_macro_f1_5", "epochs_run"]})
        rec["seconds"] = round(dt, 1)
        with out_jsonl.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(jobs)}] {j['name']:38s} f1_5={rec['macro_f1_5']:.4f} "
              f"swap={rec['inc_con_swap_rate']:.4f} dev={rec['dev_macro_f1_5']:.4f} {dt:.0f}s", flush=True)
    print(f"done in {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
