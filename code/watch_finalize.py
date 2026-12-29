"""等 MPS 队列跑完后自动执行 code/finalize.py，产出最终表格、判定与报告。

为什么需要它：队列 step4/step5 还要跑数小时，而"跑完那一刻"人不一定在；
把收尾做成 watcher，队列一结束就自动出齐可汇报的结果，避免中间反复轮询。

用法（后台挂起）：
    python3 code/watch_finalize.py > reports/finalize_watch.log 2>&1

判定完成的标记：reports/queue_mps.log 出现 "[queue mps] all done"。
若队列日志出现 END rc!=0，仍继续执行 finalize，但在总结里保留 warning。
超时 12 h 后退出并写 warning，不会无限挂着。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
QUEUE_LOG = REPORTS / "queue_mps.log"
DONE = "[queue mps] all done"
POLL = 60
TIMEOUT_H = 12.0


def main() -> int:
    t0 = time.time()
    print(f"[watch] waiting for {DONE} in {QUEUE_LOG.name}", flush=True)
    while time.time() - t0 < TIMEOUT_H * 3600:
        if QUEUE_LOG.exists():
            text = QUEUE_LOG.read_text(encoding="utf-8", errors="ignore")
            if DONE in text:
                print(f"[watch] queue finished after "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
                failed = [l for l in text.splitlines() if "END rc=" in l and "rc=0" not in l]
                if failed:
                    print("[watch][WARN] 队列有失败步骤：" + " | ".join(failed), flush=True)
                break
            # 每 10 分钟打印一次心跳，便于确认 watcher 仍活着
            if int(time.time() - t0) % 600 < POLL:
                tail = [l for l in text.splitlines() if "mps " in l][-1:]
                print(f"[watch] still running ({int((time.time() - t0) / 60)} min): "
                      f"{tail[0] if tail else ''}", flush=True)
        time.sleep(POLL)
    else:
        print(f"[watch][WARN] 等待超时 {TIMEOUT_H}h；仍尝试 finalize", flush=True)

    cmd = [sys.executable, str(ROOT / "code" / "finalize.py"), "--n-boot", "5000"]
    print("[watch] RUN finalize.py", flush=True)
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    print(p.stdout, flush=True)
    if p.stderr:
        print("[watch] stderr:\n" + p.stderr[-2000:], flush=True)
    print(f"[watch] finalize rc={p.returncode} -> reports/finalize_summary.json", flush=True)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
