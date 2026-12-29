"""统一数据加载层：SemEval-2013 Task 7 SRA（Beetle / SciEntsBank）。

全部数据来自公开仓库，不做任何再标注：
  - hf-mirror.com/datasets/nkazi/SciEntsBank  (CC-BY-4.0)
  - hf-mirror.com/datasets/nkazi/Beetle      (CC-BY-4.0)

5-way 标签编码（依据 nkazi 数据集卡片的 ClassLabel 顺序核实，
并与各语料已知的类别分布交叉验证）：
  0 correct / 1 contradictory / 2 partially_correct_incomplete
  3 irrelevant / 4 non_domain
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PUB = ROOT / "data" / "public"

LABELS = {
    0: "correct",
    1: "contradictory",
    2: "incomplete",
    3: "irrelevant",
    4: "non_domain",
}
LABEL_IDS = {v: k for k, v in LABELS.items()}

# 论文里使用的两种粗粒度聚合
LABEL_3WAY = {
    0: "correct",
    1: "contradictory",
    2: "incorrect",
    3: "incorrect",
    4: "incorrect",
}

FILES = {
    "beetle": {
        "train": "sra/beetle/train.parquet",
        "test_ua": "sra/beetle/test_ua.parquet",
        "test_uq": "sra/beetle/test_uq.parquet",
    },
    "scientsbank": {
        "train": "sra/scientsbank/train.parquet",
        "test_ua": "sra/scientsbank/test_ua.parquet",
        "test_uq": "sra/scientsbank/test_uq.parquet",
        "test_ud": "sra/scientsbank/test_ud.parquet",
    },
}

SETTINGS = [
    ("beetle", "test_ua"),
    ("beetle", "test_uq"),
    ("scientsbank", "test_ua"),
    ("scientsbank", "test_uq"),
    ("scientsbank", "test_ud"),
]


@dataclass(frozen=True)
class Example:
    uid: str
    question: str
    reference: str
    answer: str
    label: int

    @property
    def label_name(self) -> str:
        return LABELS[self.label]


def _normalise(df: pd.DataFrame, corpus: str, split: str) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "uid": df["id"].astype(str),
            "question": df["question"].astype(str).str.strip(),
            "reference": df["reference_answer"].astype(str).str.strip(),
            "answer": df["student_answer"].astype(str).str.strip(),
            "label": df["label"].astype(int),
        }
    )
    out = out[out["answer"].str.len() > 0].reset_index(drop=True)
    out["corpus"] = corpus
    out["split"] = split
    out["label_name"] = out["label"].map(LABELS)
    return out


def load(corpus: str, split: str) -> pd.DataFrame:
    path = PUB / FILES[corpus][split]
    if not path.exists():
        raise FileNotFoundError(f"missing public data file: {path}")
    return _normalise(pd.read_parquet(path), corpus, split)


def load_setting(corpus: str, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load(corpus, split), load(corpus, "train")


def describe() -> dict:
    """数据侧事实清单，写入 reports/data_summary.json。"""
    summary: dict = {"labels": LABELS, "corpora": {}}
    for corpus, splits in FILES.items():
        info = {}
        for split in splits:
            df = load(corpus, split)
            dist = df["label"].value_counts().sort_index()
            info[split] = {
                "n": int(len(df)),
                "questions": int(df["question"].nunique()),
                "dist": {LABELS[int(k)]: int(v) for k, v in dist.items()},
            }
        summary["corpora"][corpus] = info
    return summary


if __name__ == "__main__":
    out = ROOT / "reports" / "data_summary.json"
    if not out.parent.is_dir():
        out.parent.mkdir(parents=True)
    summary = describe()
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for corpus, splits in summary["corpora"].items():
        for split, info in splits.items():
            dist = " ".join(f"{k}={v}" for k, v in info["dist"].items())
            print(f"{corpus:12s} {split:10s} n={info['n']:5d} Q={info['questions']:4d}  {dist}")
