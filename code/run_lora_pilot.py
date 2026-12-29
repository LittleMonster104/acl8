#!/usr/bin/env python3
"""W5 pilot 编排：3 臂 × 1 seed，训练 + 评估，断点续跑，末尾自动出判定。

判据（写死，只回答「值不值得扩到 3 seeds」，不是论文级显著性）见
code/lora_pilot_report.py 与 reports/W5_lora_plan.md。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
LOG = REPORTS / "lora_pilot.log"
JSONL = REPORTS / "lora_pilot.jsonl"
ARMS = ["ce_lora", "svs_lora", "random_soft_lora"]
SPLITS = [("beetle", "test_ua"), ("beetle", "test_uq")]


def run(cmd: list[str], tag: str) -> int:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"\n=== {tag} | {time.strftime('%H:%M:%S')} ===\n")
        f.write(" ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"--- rc={rc} ---\n")
    rec = {"tag": tag, "rc": rc, "ts": time.strftime("%H:%M:%S")}
    with JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{tag}] rc={rc}", flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--skip-report", action="store_true")
    args = ap.parse_args()
    if not REPORTS.is_dir():
        REPORTS.mkdir(parents=True)

    for arm in args.arms.split(","):
        name = f"{arm}-beetle-s{args.seed}"
        adir = ROOT / "models" / "lora" / name
        apt = adir / "adapter.pt"
        if not apt.exists():
            rc = run([sys.executable, str(ROOT / "code" / "lora_sft.py"),
                      "--arm", arm, "--seed", str(args.seed), "--n", str(args.n),
                      "--epochs", str(args.epochs), "--bs", str(args.bs)], f"train {name}")
            if rc != 0:
                print(f"[abort] train {name} rc={rc}", flush=True)
                return rc
        else:
            print(f"[skip] train {name}", flush=True)
        for corpus, split in SPLITS:
            tag = f"{name}-{split}"
            edir = ROOT / "experiments" / f"llmprob-Qwen2.5-7B-Instruct-{corpus}-{split}-{name}"
            if (edir / "preds.npz").exists():
                print(f"[skip] eval {tag}", flush=True)
                continue
            rc = run([sys.executable, str(ROOT / "code" / "llm_probs.py"),
                      "--model", "Qwen/Qwen2.5-7B-Instruct",
                      "--lora", str(adir.relative_to(ROOT)),
                      "--corpus", corpus, "--split", split,
                      "--bs", "8", "--n-calib", "300", "--tag", name], f"eval {tag}")
            if rc != 0:
                print(f"[abort] eval {tag} rc={rc}", flush=True)
                return rc

    with LOG.open("a", encoding="utf-8") as f:
        f.write("\n=== LORA PILOT DONE ===\n")
    if not args.skip_report:
        rc = run([sys.executable, str(ROOT / "code" / "lora_pilot_report.py")], "report")
        return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
