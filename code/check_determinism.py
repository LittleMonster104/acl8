"""确定性检查：同配置短训练重复两次，比较 dev / test 指标是否一致。

若不一致，说明存在隐藏随机源（MPS 上常见：原子加、kernel 调度），
则任何单 seed 的方法对比都不可信，必须改为多 seed 均值 ± 标准差。

用法：python3 code/check_determinism.py [--epochs 1] [--device mps|cpu]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

WORK = pathlib.Path(__file__).resolve().parents[1]
TMP = WORK / ".tmp"
if not TMP.is_dir():
    if not TMP.is_dir():
        TMP.mkdir(parents=True)
os.environ["TMPDIR"] = str(TMP)
tempfile.tempdir = str(TMP)


def run(device: str, epochs: int, tag: str) -> dict:
    out = WORK / "experiments" / f"_det_{tag}"
    cmd = [
        sys.executable, str(WORK / "code" / "train_neural.py"),
        "--corpus", "beetle", "--split", "test_ua", "--mode", "ce",
        "--seed", "0", "--epochs", str(epochs), "--bs", "16",
        "--model", "roberta-base", "--out", str(out), "--device", device,
    ]
    subprocess.run(cmd, capture_output=True, text=True, cwd=str(WORK))
    mf = out / "metrics.json"
    if not mf.exists():
        return {"error": "no metrics"}
    return json.loads(mf.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    print(f"device={args.device} epochs={args.epochs} 同一 seed=0 跑两次\n")
    rows = []
    for i in (1, 2):
        d = run(args.device, args.epochs, f"{args.device}{i}")
        if "error" in d:
            print(f"run{i} FAILED")
            return 1
        rows.append(d)
        print(f"run{i}: test f1_5={d['macro_f1_5']:.6f}  f1_3={d['macro_f1_3']:.6f}  "
              f"acc2={d['accuracy_2']:.6f}  dev={d['dev_macro_f1_5']:.6f}")

    diffs = {
        k: abs(rows[0][k] - rows[1][k])
        for k in ("macro_f1_5", "macro_f1_3", "accuracy_2", "dev_macro_f1_5")
    }
    print("\n绝对差:", {k: round(v, 6) for k, v in diffs.items()})
    ok = max(diffs.values()) < 1e-9
    print("判定:", "确定性 OK" if ok else "**不可复现**：同 seed 两次结果不同")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
