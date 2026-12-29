"""挖掘"极性对"：同一 (question, reference) 下，incomplete 与 contradictory 的
近重复答案对。

动机
----
现有 mine_pairs.py 挖的是 correct vs (incomplete|contradictory)，学到的边界是
"对不对"（粗粒度）。而定 5-way 成败、也决定反馈策略的边界是
incomplete vs contradictory ——"没说到"与"说错了"。

本脚本只做可行性统计与样本导出，不做训练：
  - 同一 (q, r) 内，两类的两两组合；
  - 用内容词 Jaccard 度量相似度，保留 sim >= 阈值者；
  - 统计产量、覆盖题数、相似度分布，并打印若干真实样本供人工核对。

用法：python3 code/mine_polarity.py [--min_sim 0.3]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import tempfile
from collections import defaultdict
from itertools import combinations

WORK = pathlib.Path(__file__).resolve().parents[1]
TMP = WORK / ".tmp"
if not TMP.is_dir():  # 沙箱的 mkdir 钩子不支持 exist_ok
    if not TMP.is_dir():
        TMP.mkdir(parents=True)
os.environ["TMPDIR"] = str(TMP)
tempfile.tempdir = str(TMP)
sys.path.insert(0, str(WORK / "code"))

import numpy as np
import pandas as pd

from cgap.data import FILES, load

STOP = set(
    """a an the is are was were be been being of in on at to for with by and or but if then
    that this these those it its as from than so such not no can could would should may might
    will do does did have has had there their they we you i he she his her them our your
    what which who whom whose when where why how all any both each few more most other some
    very just also only into over under about""".split()
)
WORD = re.compile(r"[A-Za-z]+")


def content_tokens(text: str) -> set[str]:
    return {w.lower() for w in WORD.findall(str(text)) if len(w) > 2 and w.lower() not in STOP}


def jaccard(a: str, b: str) -> float:
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def mine(df: pd.DataFrame, min_sim: float, max_per_group: int = 60) -> pd.DataFrame:
    rows = []
    for (q, r), grp in df.groupby(["question", "reference"], sort=False):
        inc = grp[grp["label"] == 2]["answer"].tolist()
        con = grp[grp["label"] == 1]["answer"].tolist()
        if not inc or not con:
            continue
        cands = []
        for a in inc[:max_per_group]:
            for b in con[:max_per_group]:
                if a.strip().lower() == b.strip().lower():
                    continue  # 文本相同而标签相反，属噪声，剔除
                s = jaccard(a, b)
                if s >= min_sim:
                    cands.append((s, a, b))
        cands.sort(key=lambda x: -x[0])
        for s, a, b in cands[:5]:  # 每组最多留 5 对，避免单题主导
            rows.append({"question": q, "reference": r, "incomplete": a, "contradictory": b,
                         "sim": round(s, 3)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_sim", type=float, default=0.3)
    args = ap.parse_args()

    report = {}
    for corpus in FILES:
        train = load(corpus, "train")
        pairs = mine(train, args.min_sim)
        tag = corpus
        if len(pairs):
            pairs.to_parquet(WORK / f"data/derived/polarity_pairs_{tag}.parquet", index=False)
        sims = pairs["sim"].to_numpy() if len(pairs) else np.array([])
        report[tag] = {
            "min_sim": args.min_sim,
            "pairs": int(len(pairs)),
            "questions_covered": int(pairs["question"].nunique()) if len(pairs) else 0,
            "questions_total": int(train["question"].nunique()),
            "sim_p50": round(float(np.median(sims)), 3) if len(sims) else None,
            "sim_p90": round(float(np.percentile(sims, 90)), 3) if len(sims) else None,
            "sim_max": round(float(sims.max()), 3) if len(sims) else None,
        }
        print(f"\n== {corpus}")
        print(json.dumps(report[tag], ensure_ascii=False))
        for _, row in pairs.head(4).iterrows():
            print(f"\n  Q: {row['question'][:90]}")
            print(f"  R: {row['reference'][:90]}")
            print(f"  INCOMPLETE   : {row['incomplete'][:110]}")
            print(f"  CONTRADICTORY: {row['contradictory'][:110]}")
            print(f"  sim={row['sim']}")

    out = WORK / "reports" / "polarity_pair_feasibility.json"
    if not out.parent.is_dir():
        out.parent.mkdir(parents=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
