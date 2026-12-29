"""NLI 极性证据的矩阵运行器（与 run_suite.py 同构，但调用 train_nli.py）。

用法：
    python3 code/run_nli_matrix.py --settings beetle:test_ua,scientsbank:test_ua \
        --modes none,real,perm --seeds 0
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
MAXLEN = {"beetle": 96, "scientsbank": 144}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="beetle:test_ua,scientsbank:test_ua")
    ap.add_argument("--modes", default="none,real,perm")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="pilot")
    args = ap.parse_args()

    settings = [s.split(":") for s in args.settings.split(",")]
    jobs = []
    for corpus, split in settings:
        for mode in args.modes.split(","):
            for seed in [int(s) for s in args.seeds.split(",")]:
                jobs.append((corpus, split, mode, seed))

    out_jsonl = REPORTS / f"nli_{args.tag}.jsonl"
    if args.force and out_jsonl.exists():
        out_jsonl.unlink()
    print(f"[nli-{args.tag}] {len(jobs)} jobs", flush=True)

    t_all = time.time()
    for i, (corpus, split, mode, seed) in enumerate(jobs, 1):
        name = f"nli-{corpus}-{split}-{mode}-s{seed}"
        outdir = EXPS / name
        if (outdir / "metrics.json").exists() and not args.force:
            print(f"[{i}/{len(jobs)}] skip {name}", flush=True)
            continue
        cmd = [sys.executable, str(ROOT / "code/train_nli.py"),
               "--corpus", corpus, "--split", split, "--nli", mode, "--seed", str(seed),
               "--epochs", str(args.epochs), "--device", args.device,
               "--max_len", str(MAXLEN[corpus]), "--out", str(outdir)]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        dt = time.time() - t0
        if p.returncode != 0 or not (outdir / "metrics.json").exists():
            print(f"[{i}/{len(jobs)}] FAIL {name}\n{p.stderr[-800:]}", flush=True)
            continue
        m = json.loads((outdir / "metrics.json").read_text())
        rec = {"corpus": corpus, "split": split, "nli": mode, "seed": seed,
               "macro_f1_5": m["macro_f1_5"], "macro_f1_3": m["macro_f1_3"],
               "accuracy_2": m["accuracy_2"], "inc_con_swap_rate": m["inc_con_swap_rate"],
               "dev_macro_f1_5": m["dev_macro_f1_5"], "seconds": round(dt, 1)}
        with out_jsonl.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(jobs)}] {name:44s} f1_5={rec['macro_f1_5']:.4f} "
              f"swap={rec['inc_con_swap_rate']:.4f} dev={rec['dev_macro_f1_5']:.4f} {dt:.0f}s", flush=True)
    print(f"done in {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
