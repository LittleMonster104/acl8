"""P0 复核矩阵：SciEntsBank 上"分解监督 +10.8 点"是真效应还是单 seed 噪声。

背景：experiments/_ce_sb_ua (0.4815) 与 _mtl_sb_ua (0.5894) 是同配置单 seed，
与 paper/main.tex v3 "七条干预全部无效"的论点冲突。本脚本按 PROTOCOL.md 的口径
（SciEntsBank max_len=144、lambda3=0.5、6 epoch、题目隔离 dev、MPS 多 seed）
重跑，并保存逐样本预测供配对 bootstrap 使用。

用法：
    python3 code/run_p0.py --stage 1            # CE vs ce_mtl(full)，5 seeds，10 runs
    python3 code/run_p0.py --stage 2            # 加 random / no_pol 两个消融，10 runs
    python3 code/run_p0.py --stage 1 --dry-run  # 只打印命令
    python3 code/run_p0.py --stage 1 --device cpu --seeds 0  # CPU 确定性复核

断点续跑：已有 metrics.json 的 run 默认跳过；--force 重跑。
每个 run 的完整命令与后端信息 append 到 reports/p0_recheck.jsonl；
--force 重跑会产生同名多行，汇总时按 name 取最后一条。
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

CORPUS = "scientsbank"
SPLIT = "test_ua"
MAX_LEN = 144          # PROTOCOL.md §3：SciEntsBank p95 长度对应
LAMBDA3 = 0.5          # PROTOCOL.md §3.1：由 dev sweep 选定


def jobs_for(stage: int, seeds: list[int], suffix: str = "") -> list[dict]:
    cfgs = [("ce", None)]
    cfgs.append(("ce_mtl", "full"))
    if stage >= 2:
        cfgs += [("ce_mtl", "random"), ("ce_mtl", "no_pol")]
    jobs = []
    for mode, aux in cfgs:
        for s in seeds:
            tag = f"{mode}-{aux}" if aux else mode
            tail = f"-{suffix}" if suffix else ""
            jobs.append(dict(mode=mode, aux=aux, seed=s,
                             name=f"p0-sb-ua-{tag}-s{s}{tail}"))
    return jobs


def build_cmd(j: dict, args: argparse.Namespace) -> list[str]:
    outdir = EXPS / j["name"]
    cmd = [
        sys.executable, str(ROOT / "code" / "train_neural.py"),
        "--corpus", CORPUS, "--split", SPLIT,
        "--mode", j["mode"], "--seed", str(j["seed"]),
        "--device", args.device, "--no-deterministic",
        "--max_len", str(MAX_LEN), "--epochs", str(args.epochs),
        "--save_pred", "--out", str(outdir),
    ]
    if j["mode"] == "ce_mtl":
        cmd += ["--lambda3", str(LAMBDA3), "--aux", j["aux"]]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--suffix", default="",
                    help="输出目录后缀，用于与 MPS 主跑隔离（如 CPU 复核用 --suffix cpu）")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = jobs_for(args.stage, seeds, args.suffix)
    if args.dry_run:
        for j in jobs:
            print(" ".join(build_cmd(j, args)))
        return

    out_jsonl = REPORTS / "p0_recheck.jsonl"
    if not EXPS.is_dir():
        EXPS.mkdir()
    print(f"[P0 stage {args.stage}] {len(jobs)} runs | device={args.device} "
          f"seeds={seeds} max_len={MAX_LEN} lambda3={LAMBDA3}", flush=True)

    t_all = time.time()
    done = 0
    for i, j in enumerate(jobs, 1):
        outdir = EXPS / j["name"]
        mfile = outdir / "metrics.json"
        if mfile.exists() and not args.force:
            print(f"[{i}/{len(jobs)}] skip {j['name']}", flush=True)
            done += 1
            continue
        cmd = build_cmd(j, args)
        t0 = time.time()
        print(f"[{i}/{len(jobs)}] RUN {j['name']} ...", flush=True)
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        dt = time.time() - t0
        if p.returncode != 0 or not mfile.exists():
            tail = (p.stderr or p.stdout or "")[-1200:]
            print(f"[{i}/{len(jobs)}] FAIL {j['name']} rc={p.returncode} ({dt:.0f}s)\n{tail}",
                  flush=True)
            continue
        m = json.loads(mfile.read_text(encoding="utf-8"))
        rec = {
            "name": j["name"], "corpus": CORPUS, "split": SPLIT,
            "mode": j["mode"], "aux": j["aux"], "seed": j["seed"],
            "device": args.device, "max_len": MAX_LEN, "epochs": args.epochs,
            "lambda3": LAMBDA3 if j["mode"] == "ce_mtl" else None,
            "cmd": " ".join(cmd), "seconds": round(dt, 1),
            **{k: m.get(k) for k in
               ["macro_f1_5", "macro_f1_3", "accuracy_2",
                "inc_con_swap_rate", "dev_macro_f1_5", "ece"]},
        }
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done += 1
        print(f"[{i}/{len(jobs)}] {j['name']:32s} f1_5={rec['macro_f1_5']:.4f} "
              f"swap={rec['inc_con_swap_rate']:.4f} dev={rec['dev_macro_f1_5']:.4f} "
              f"{dt:.0f}s", flush=True)

    print(f"done {done}/{len(jobs)} in {(time.time() - t_all) / 60:.1f} min -> {out_jsonl}",
          flush=True)


if __name__ == "__main__":
    main()
