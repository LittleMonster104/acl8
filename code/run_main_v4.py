"""v4 主表重跑：统一口径复核"只换主干"的核心对照，并补齐 5 seeds。

为什么必须重跑：
  - v3 主表 (reports/tables/v3_main.tex) 的 +4.3 点来自 2 seeds 的 MPS；
  - experiments/large-bua-s*/metrics.json 未记录 max_len / epochs / device，
    而 train_neural.py 默认 MAX_LEN=256、suite_main.jsonl 里 base 用的是 96；
    "同一套超参只换主干"这一声明目前**无法从产物审计**；
  - PROTOCOL.md §5 要求 ≥3 seeds 与配对 bootstrap。

本脚本把所有主干固定在相同 max_len / epochs / 优化器 / 选模 / device 下重跑，
并由 train_neural.py 把完整超参写进 metrics.json；--save_pred 供配对检验。

用法：
    python3 code/run_main_v4.py --dry-run
    python3 code/run_main_v4.py --stage 1                    # UA × 3 主干 × 5 seeds
    python3 code/run_main_v4.py --stage 2                    # UQ × 3 主干 × 5 seeds
    python3 code/run_main_v4.py --stage 3                    # SciBERT 领域知识对照
    python3 code/run_main_v4.py --stage 1 --device cpu --seeds 0 --suffix cpu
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

MODEL_SHORT = {
    "roberta-base": "base",
    "roberta-large": "large",
    "roberta-large-mnli": "large-mnli",
    "allenai/scibert_scivocab_uncased": "scibert",
}
SPLIT_SHORT = {"test_ua": "ua", "test_uq": "uq", "test_ud": "ud"}


def build_jobs(args: argparse.Namespace) -> list[dict]:
    if args.stage == 1:
        settings, models = [("beetle", "test_ua")], list(MODEL_SHORT)[:3]
    elif args.stage == 2:
        settings, models = [("beetle", "test_uq")], list(MODEL_SHORT)[:3]
    elif args.stage == 3:
        settings = [("beetle", "test_ua"), ("beetle", "test_uq")]
        models = ["allenai/scibert_scivocab_uncased"]
    else:
        settings, models = [], []
    if args.settings:
        settings = [tuple(s.split(":")) for s in args.settings.split(",")]
    if args.models:
        models = args.models.split(",")

    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = []
    for corpus, split in settings:
        for model in models:
            for s in seeds:
                short = MODEL_SHORT.get(model, model.replace("/", "_"))
                tail = f"-{args.suffix}" if args.suffix else ""
                name = f"v4-{corpus}-{SPLIT_SHORT[split]}-{short}-s{s}{tail}"
                jobs.append(dict(corpus=corpus, split=split, model=model,
                                 seed=s, name=name, max_len=args.max_len))
    return jobs


def build_cmd(j: dict, args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable, str(ROOT / "code" / "train_neural.py"),
        "--corpus", j["corpus"], "--split", j["split"],
        "--model", j["model"], "--mode", "ce", "--seed", str(j["seed"]),
        "--device", args.device,
        "--max_len", str(j["max_len"]), "--epochs", str(args.epochs),
        "--cal_frac", str(args.cal_frac), "--split_seed", str(args.split_seed if args.split_seed is not None else j["seed"]),
        "--save_pred", "--out", str(EXPS / j["name"]),
    ]
    if not args.deterministic:
        cmd.append("--no-deterministic")
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2, 3, 0])
    ap.add_argument("--settings", default=None, help="覆盖 stage 的 corpus:split 列表")
    ap.add_argument("--models", default=None, help="覆盖 stage 的主干列表")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda", "auto"])
    ap.add_argument("--cal-frac", type=float, default=0.)
    ap.add_argument("--split-seed", type=int)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--deterministic", action="store_true",
                    help="CPU 确定性复核：保留 torch 的确定性算法，不传 --no-deterministic")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if (args.cal_frac or args.split_seed is not None) and not args.suffix:
        ap.error("Use a new --suffix for a changed question split")
    jobs = build_jobs(args)
    if args.dry_run:
        for j in jobs:
            print(" ".join(build_cmd(j, args)))
        print(f"# {len(jobs)} runs", file=sys.stderr)
        return

    if not EXPS.is_dir():
        EXPS.mkdir()
    REPORTS.mkdir(exist_ok=True)
    out_jsonl = REPORTS / "v4_main.jsonl"
    print(f"[v4 stage {args.stage}] {len(jobs)} runs | device={args.device} "
          f"max_len={args.max_len} epochs={args.epochs} seeds={args.seeds}", flush=True)
    t_all, done = time.time(), 0
    for i, j in enumerate(jobs, 1):
        mfile = EXPS / j["name"] / "metrics.json"
        if mfile.exists() and not args.force:
            if args.cal_frac:
                record = json.loads(mfile.read_text(encoding='utf8'))
                expected_seed = args.split_seed if args.split_seed is not None else j['seed']
                if (record.get('cal_frac') != args.cal_frac or record.get('split_seed') != expected_seed
                        or not all((mfile.parent / f).is_file() for f in ('preds.npz', 'splits.json'))):
                    raise SystemExit(f"Incomplete or incompatible run: {j['name']}. Use another suffix.")
            print(f"[{i}/{len(jobs)}] skip {j['name']}", flush=True)
            done += 1
            continue
        cmd = build_cmd(j, args)
        t0 = time.time()
        print(f"[{i}/{len(jobs)}] RUN {j['name']} ...", flush=True)
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        dt = time.time() - t0
        if p.returncode != 0 or not mfile.exists():
            print(f"[{i}/{len(jobs)}] FAIL {j['name']} rc={p.returncode} ({dt:.0f}s)\n"
                  f"{(p.stderr or p.stdout or '')[-1200:]}", flush=True)
            continue
        m = json.loads(mfile.read_text(encoding="utf-8"))
        rec = {**j, "device": args.device, "epochs": args.epochs,
               "cmd": " ".join(cmd), "seconds": round(dt, 1),
               **{k: m.get(k) for k in
                  ["macro_f1_5", "macro_f1_3", "accuracy_2", "inc_con_swap_rate",
                   "dev_macro_f1_5", "max_len", "model_path"]}}
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done += 1
        print(f"[{i}/{len(jobs)}] {j['name']:34s} f1_5={rec['macro_f1_5']:.4f} "
              f"swap={rec['inc_con_swap_rate']:.4f} {dt:.0f}s", flush=True)
    if done != len(jobs):
        raise SystemExit(f"{len(jobs) - done} runs failed")
    print(f"done {done}/{len(jobs)} in {(time.time() - t_all) / 60:.1f} min -> {out_jsonl}",
          flush=True)


if __name__ == "__main__":
    main()
