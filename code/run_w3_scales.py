#!/usr/bin/env python3
"""W3 三规模概率落盘编排（可断点续跑、逐条记录、日志落盘）。

替代之前失败的 shell 循环（嵌套 set -- 覆盖了 bs 变量，6 个 run 全部
因 --bs '' 失败）。这里用 Python 显式参数，不依赖 shell 位置变量。

jobs: 1.5B / 7B × (beetle/ua, beetle/uq, scientsbank/uq)，
每个 run 的 5 类概率写入 experiments/llmprob-*/preds.npz。

用法：
  python3 code/run_w3_scales.py             # 跑全部，跳过已完成
  python3 code/run_w3_scales.py --force     # 全部重跑
  python3 code/run_w3_scales.py --dry-run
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
LOG = REPORTS / "w3_scales.log"
JSONL = REPORTS / "w3_scales.jsonl"

MODELS = [
    ("Qwen/Qwen2.5-1.5B-Instruct", 8),
    ("Qwen/Qwen2.5-7B-Instruct", 4),
]
SETTINGS = [("beetle", "test_ua"), ("beetle", "test_uq"),
            ("scientsbank", "test_uq")]


def out_dir(model: str, corpus: str, split: str) -> Path:
    short = model.split("/")[-1]
    return EXPS / f"llmprob-{short}-{corpus}-{split}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = []
    for model, bs in MODELS:
        for corpus, split in SETTINGS:
            jobs.append({"model": model, "bs": bs, "corpus": corpus, "split": split,
                         "out": str(out_dir(model, corpus, split))})
    REPORTS.mkdir(exist_ok=True) if not REPORTS.exists() else None
    done = set()
    if JSONL.exists() and not args.force:
        for line in JSONL.read_text().splitlines():
            try:
                r = json.loads(line)
                if r.get("rc") == 0:
                    done.add(r["name"])
            except Exception:
                pass

    with LOG.open("a", encoding="utf-8") as log:
        for j in jobs:
            name = Path(j["out"]).name
            if (Path(j["out"]) / "preds.npz").exists() and not args.force:
                log.write(f"[skip] {name}\n"); log.flush()
                print(f"[skip] {name}", flush=True)
                continue
            cmd = [sys.executable, str(ROOT / "code" / "llm_probs.py"),
                   "--model", j["model"], "--corpus", j["corpus"],
                   "--split", j["split"], "--bs", str(j["bs"]), "--n-calib", "300"]
            print(f"[run ] {name} bs={j['bs']}", flush=True)
            if args.dry_run:
                print("       " + " ".join(cmd))
                continue
            log.write(f"\n=== RUN {name} ===\n"); log.flush()
            t0 = time.time()
            p = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                               text=True)
            log.flush()
            rec = {"name": name, "model": j["model"], "corpus": j["corpus"],
                   "split": j["split"], "bs": j["bs"], "rc": p.returncode,
                   "seconds": round(time.time() - t0, 1)}
            with JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[done] {name} rc={p.returncode} {rec['seconds']}s", flush=True)
            if p.returncode != 0:
                print(f"!! {name} 失败，详见 {LOG}", flush=True)
        log.write("\n=== W3 SCALES DONE ===\n")
    if not args.dry_run:
        # 跑完自动出三规模汇总与判定，避免「跑完了没人收结果」
        r = subprocess.run([sys.executable, str(ROOT / "code" / "w3_scales_report.py")],
                           cwd=str(ROOT), capture_output=True, text=True)
        (REPORTS / "w3_scales_report.log").write_text(
            (r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf-8")
        print(f"[report] rc={r.returncode} -> reports/w3_scales.md", flush=True)
    print(f"log -> {LOG}\njsonl -> {JSONL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
