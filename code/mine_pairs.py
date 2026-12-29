"""可行性研究：能否从公开数据里"挖"出足够的自然最小对（不生成任何文本）。

思路
----
同一道题下，学生答案的标签不同但措辞高度相似 —— 这就是天然的对照样本。
若能在 (correct, contradictory) 与 (correct, incomplete) 之间找到高相似度对，
就能在不生成文本、不新增标注的前提下，直接监督"缺证据 vs 反证据"这条边界。

输出
----
每个语料的可用对数、相似度分布、以及按相似度阈值的前缀规模。
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from cgap.data import LABELS, load  # noqa: E402


def toks(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 1}


def jaccard(a: str, b: str) -> float:
    A, B = toks(a), toks(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def mine(df: pd.DataFrame, min_sim: float = 0.3) -> tuple[pd.DataFrame, dict]:
    """在同一 (question, reference) 内挖对照对：标签只在这个条件下可比。

    SRA 的标签是相对于某一条参考答案给出的，同一句学生答案面对不同参考答案
    可能得到不同标签。因此必须固定 reference，并剔除规范化后完全相同的文本。
    """
    rows = []
    for (q, ref), grp in df.groupby(["question", "reference"]):
        by = defaultdict(list)
        for _, r in grp.iterrows():
            by[int(r["label"])].append(r)
        correct = by.get(0, [])
        if not correct:
            continue
        for target, tag in [(1, "contradictory"), (2, "incomplete")]:
            for a in by.get(target, []):
                best, sim = None, 0.0
                for c in correct:
                    if a["answer"].strip().lower() == c["answer"].strip().lower():
                        continue  # 文本相同、标签不同：属于标签噪声，不进对照
                    s = jaccard(a["answer"], c["answer"])
                    if s > sim:
                        best, sim = c, s
                if best is not None and min_sim <= sim < 0.999:
                    rows.append(
                        {
                            "question": q,
                            "reference": ref,
                            "neg": a["answer"],
                            "pos": best["answer"],
                            "neg_label": tag,
                            "sim": round(sim, 3),
                        }
                    )
    return pd.DataFrame(rows)


def label_conflicts(df: pd.DataFrame) -> dict:
    """同一 (question, reference) 下文本相同的学生答案，标签是否一致 —— 数据质量事实。"""
    key = ["question", "reference"]
    df = df.copy()
    df["norm"] = df["answer"].str.strip().str.lower()
    grp = df.groupby(key + ["norm"])
    sizes = grp.size()
    nuniq = grp["label"].nunique()
    dup_groups = int((sizes > 1).sum())
    conflict_groups = int(((sizes > 1) & (nuniq > 1)).sum())
    dup_rows = int(df.duplicated(subset=key + ["norm"], keep=False).sum())
    conflict_keys = set(nuniq[(sizes > 1) & (nuniq > 1)].index)
    conflict_rows = 0
    if conflict_keys:
        conflict_rows = int(
            df.merge(
                pd.DataFrame(list(conflict_keys), columns=key + ["norm"]),
                on=key + ["norm"],
                how="inner",
            ).shape[0]
        )
    return {
        "duplicate_groups": dup_groups,
        "rows_in_duplicate_groups": dup_rows,
        "conflicting_groups": conflict_groups,
        "rows_in_conflict_groups": conflict_rows,
        "duplicate_rate": round(dup_rows / max(len(df), 1), 4),
    }


def main() -> None:
    report = {}
    for corpus in ["beetle", "scientsbank"]:
        train = load(corpus, "train")
        pairs = mine(train)
        conflict = label_conflicts(train)
        sims = pairs["sim"].to_numpy() if len(pairs) else np.array([])
        dist = pairs["neg_label"].value_counts().to_dict() if len(pairs) else {}
        qs = pairs["question"].nunique() if len(pairs) else 0
        report[corpus] = {
            "train_answers": int(len(train)),
            "questions": int(train["question"].nunique()),
            "mined_pairs": int(len(pairs)),
            "questions_covered": int(qs),
            "by_type": dist,
            "sim_mean": round(float(sims.mean()), 3) if len(sims) else None,
            "sim_p50": round(float(np.percentile(sims, 50)), 3) if len(sims) else None,
            "sim_p90": round(float(np.percentile(sims, 90)), 3) if len(sims) else None,
            "pairs_sim_ge_0.5": int((sims >= 0.5).sum()) if len(sims) else 0,
            "label_conflicts": conflict,
        }
        if len(pairs):
            pairs.to_parquet(ROOT / f"data/derived/natural_pairs_{corpus}.parquet", index=False)
            print(f"\n== {corpus}: {len(pairs)} pairs over {qs} questions")
            for tag, g in pairs.groupby("neg_label"):
                print(f"   {tag:14s} n={len(g):5d}  mean_sim={g['sim'].mean():.3f}")
            for _, r in pairs.nlargest(2, "sim").iterrows():
                print(f"   [{r['neg_label']}] sim={r['sim']}")
                print(f"     POS: {r['pos'][:95]}")
                print(f"     NEG: {r['neg'][:95]}")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "natural_pair_feasibility.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
