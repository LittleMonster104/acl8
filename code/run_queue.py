"""v4 证据补齐队列：把 MPS 与 CPU 两条计算线串行排好，避免空转与资源争抢。

背景（2026-11-08）：
  - P0-1 判定 SciEntsBank 的 "+10.8 分解监督" 为噪声（5-seed 配对 Δ=-0.0376，
    4/5 seed 为负；CE 组 seed 级 sd=0.0391、极差 0.0949）；
  - 因此 v3 主表的 +4.3 点（2 seeds、MPS）低于噪声下限，必须按统一口径重跑；
  - 按 PLAN.md 的 P0/P1 顺序，本脚本把后续所有本机实验排成两条互不抢资源的队列。

用法：
    python3 code/run_queue.py --lane mps            # 后台跑 MPS 线
    python3 code/run_queue.py --lane cpu            # 后台跑 CPU 线（先等前一个 CPU 任务收尾）
    python3 code/run_queue.py --lane mps --dry-run  # 只打印命令
    python3 code/run_queue.py --lane mps --from 3   # 从第 3 步继续（断点续跑）

每一步单独写日志到 reports/queue_<lane>_step<N>.log；单步失败不阻断后续步骤，
失败明细统一记入 reports/queue_<lane>_status.json。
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

PY = sys.executable


def cmd(*args: str) -> list[str]:
    return [PY, str(ROOT / "code" / args[0]), *args[1:]]


# MPS 线：全部是训练/推理密集任务，必须串行，不能与另一条 MPS 任务并行。
MPS_STEPS: list[dict] = [
    {
        "name": "v4 主表 UA：3 主干 × 5 seeds（统一口径复核 +4.3）",
        "argv": cmd("run_main_v4.py", "--stage", "1"),
    },
    {
        "name": "v4 主表 UQ：3 主干 × 5 seeds（检验增益是否迁移到未见题目）",
        "argv": cmd("run_main_v4.py", "--stage", "2"),
    },
    {
        "name": "SciBERT 领域知识对照（UA/UQ × 3 seeds）",
        "argv": cmd("run_main_v4.py", "--stage", "3", "--seeds", "0,1,2"),
    },
    {
        "name": "SciEntsBank UQ/UD 的 CE 基线（补齐第二语料三设定）",
        "argv": cmd("run_main_v4.py", "--stage", "0",
                    "--settings", "scientsbank:test_uq,scientsbank:test_ud",
                    "--models", "roberta-base", "--seeds", "0,1,2",
                    "--max-len", "144"),
    },
    {
        "name": "MNLI 中间任务微调：real vs shuffle-labels 因果对照",
        "argv": cmd("run_intermediate.py", "--seeds", "0,1", "--nli-n", "50000"),
    },
]

# CPU 线：确定性后端，用于验证 MPS 上看到的方向不是 GPU 非确定性造成的。
CPU_STEPS: list[dict] = [
    {
        "name": "CPU 确定性复核：base / large-mnli × seeds 1,2（seed 0 已在跑）",
        "argv": cmd("run_main_v4.py", "--stage", "1", "--device", "cpu",
                    "--seeds", "1,2", "--models", "roberta-base,roberta-large-mnli",
                    "--suffix", "cpu", "--deterministic"),
    },
]


def wait_for_marker(path: Path, marker: str, poll: int = 30, timeout_h: float = 6.0):
    """等另一个后台任务的完成标记出现；超时则记 warning 后继续（由人工判断）。"""
    t0 = time.time()
    while time.time() - t0 < timeout_h * 3600:
        if path.exists() and marker in path.read_text(encoding="utf-8", errors="ignore"):
            print(f"[wait] {path.name} 出现完成标记：{marker}", flush=True)
            return True
        time.sleep(poll)
    print(f"[wait][WARN] 等待 {path.name} 超时 {timeout_h}h，继续执行", flush=True)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True, choices=["mps", "cpu"])
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    steps = MPS_STEPS if args.lane == "mps" else CPU_STEPS
    if args.dry_run:
        for i, s in enumerate(steps, 1):
            print(f"[{i}] {s['name']}\n    {' '.join(s['argv'])}")
        return

    status: list[dict] = []
    status_path = REPORTS / f"queue_{args.lane}_status.json"
    if args.lane == "cpu":
        wait_for_marker(REPORTS / "v4_cpu.log", "done 2/2", timeout_h=4.0)

    for i, s in enumerate(steps, 1):
        if i < args.start:
            status.append({"step": i, "name": s["name"], "skipped": True})
            continue
        log = REPORTS / f"queue_{args.lane}_step{i}.log"
        t0 = time.time()
        print(f"[{args.lane} {i}/{len(steps)}] START {s['name']} -> {log.name}", flush=True)
        with log.open("w", encoding="utf-8") as f:
            f.write(f"# {s['name']}\n# {' '.join(s['argv'])}\n\n")
            f.flush()
            p = subprocess.run(s["argv"], cwd=str(ROOT), stdout=f,
                               stderr=subprocess.STDOUT, text=True)
        rec = {"step": i, "name": s["name"], "rc": p.returncode,
               "seconds": round(time.time() - t0, 1), "log": log.name}
        status.append(rec)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        print(f"[{args.lane} {i}/{len(steps)}] END rc={p.returncode} "
              f"{rec['seconds']:.0f}s", flush=True)
        if p.returncode != 0:
            print(f"[WARN] 第 {i} 步失败，明细见 {log.name}；继续下一步", flush=True)
    print(f"[queue {args.lane}] all done -> {status_path}", flush=True)


if __name__ == "__main__":
    main()
