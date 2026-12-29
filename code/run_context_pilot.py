r"""v4 之后的新一臂：同题标注样例上下文（检索增强）的 pilot 编排。

为什么这一臂与已证伪的九条路径不同
------------------------------------
此前所有方法（规则增广、自然最小对、极性 margin、分解监督、因子解码、
NLI 特征、极性级联、换主干、MNLI 中间微调）都只改变**损失 / 主干 / 后验特征**，
每条样本始终被当成孤立的 (question, reference, answer)。
本方法增加的是**输入信息**：同一道题下其他学生答案及其公开训练标签。
机制假设：incomplete 是相对"完整答案"的缺失，contradictory 是与参考的冲突；
给模型看同题 correct / incomplete / contradictory 样例，应让二者可比较。

数据合规性
----------
只用 `data/public/sra/*/train.parquet` 里已有的答案与标签做检索，
不产生任何新标注、不自建数据集、不调用外部服务。

三臂对照（全部共享 max_len=192 / 6 epoch / bs16 / lr2e-5 / 同检索种子）
  none    同超参的无上下文基线（**不能用 max_len=96 的旧 base 比**）
  labeled 按标签各抽 1 条同题样例
  random  不看标签随机抽 3 条，但保留同样的标签符 → 隔离"标签语义"是否起作用

判定门槛（见 code/context_report.py）：
  labeled 必须同时显著优于 none 和 random，且 inc/con swap 下降，才算有信号。
  只赢 none 不赢 random = 单纯多喂了文本，没有信息增量，判失败。

用法：
    python3 code/run_context_pilot.py --dry-run
    python3 code/run_context_pilot.py --modes none,labeled,random --seeds 0,1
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="none,labeled,random")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--corpus", default="beetle")
    ap.add_argument("--split", default="test_ua")
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="", help="产物后缀，第二臂用 refs 以隔离 jsonl")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    sp = args.split.replace("test_", "")
    jobs = [(m, s) for m in modes for s in seeds]

    if not EXPS.is_dir():
        EXPS.mkdir()
    if not REPORTS.is_dir():
        REPORTS.mkdir()

    out_jsonl = REPORTS / (f"context_{args.tag}.jsonl" if args.tag
                           else "context_pilot.jsonl")
    t_all, done = time.time(), 0
    for i, (mode, seed) in enumerate(jobs, 1):
        name = f"ctx-{mode}-{sp}-s{seed}"
        out = EXPS / name
        mfile = out / "metrics.json"
        if mfile.exists() and not args.force:
            print(f"[{i}/{len(jobs)}] skip {name}", flush=True)
            done += 1
            continue
        cmd = [
            sys.executable, str(ROOT / "code" / "train_neural.py"),
            "--corpus", args.corpus, "--split", args.split,
            "--model", "roberta-base", "--mode", "ce",
            "--seed", str(seed), "--device", args.device, "--no-deterministic",
            "--max_len", str(args.max_len), "--epochs", str(args.epochs),
            "--context", mode, "--save_pred", "--out", str(out),
        ]
        if args.dry_run:
            print(" ".join(cmd))
            continue
        t0 = time.time()
        print(f"[{i}/{len(jobs)}] RUN {name} ...", flush=True)
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        dt = time.time() - t0
        if p.returncode != 0 or not mfile.exists():
            print(f"[{i}/{len(jobs)}] FAIL {name} rc={p.returncode} ({dt:.0f}s)\n"
                  f"{(p.stderr or p.stdout or '')[-1200:]}", flush=True)
            continue
        m = json.loads(mfile.read_text(encoding="utf-8"))
        ctx_lines = [l for l in (p.stdout or "").splitlines() if "[ctx]" in l]
        rec = {
            "name": name, "mode": mode, "seed": seed,
            "corpus": args.corpus, "split": args.split,
            "max_len": args.max_len, "epochs": args.epochs,
            "device": args.device, "seconds": round(dt, 1),
            "cmd": " ".join(cmd), "ctx_log": ctx_lines,
            **{k: m.get(k) for k in
               ["macro_f1_5", "macro_f1_3", "accuracy_2", "inc_con_swap_rate",
                "dev_macro_f1_5", "ctx_no_same_question_test", "context"]},
        }
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done += 1
        print(f"[{i}/{len(jobs)}] {name:24s} f1_5={rec['macro_f1_5']:.4f} "
              f"swap={rec['inc_con_swap_rate']:.4f} {dt:.0f}s", flush=True)
    if not args.dry_run:
        print(f"done {done}/{len(jobs)} in {(time.time() - t_all) / 60:.1f} min "
              f"-> {out_jsonl}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
