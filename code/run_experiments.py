"""主实验：干预增广的消融阶梯（公开数据，无任何再标注）。

系统
----
S0 majority      训练集类别先验
S1 tfidf         自然训练集
S2 tfidf+randdel 等量随机删除增广（控制"只是多数据"这一解释）
S3 tfidf+CEI-dc  只加 delete + contradict 两类干预
S4 tfidf+CEI     加全部三类干预（含语义保持对照）

评价
----
5 个公开设定：Beetle(ua,uq) / SciEntsBank(ua,uq,ud)
指标：5-way macro-F1、3-way macro-F1、2-way 准确率、incomplete<->contradictory 互换率、ECE
每个增广系统跑 3 个种子，报均值±标准差，并对主指标给 bootstrap 95% CI。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from cgap import intervene  # noqa: E402
from cgap.data import SETTINGS, load  # noqa: E402
from eval.metrics import bootstrap_ci, evaluate  # noqa: E402

RUN_ID = "20261107-tfidf-ladder"
SEEDS = [0, 1, 2]


def compose(df: pd.DataFrame) -> pd.Series:
    from cgap.features import compose as _c

    return _c(df)


def make_pipeline() -> Pipeline:
    from cgap.features import vectorizer

    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
    return Pipeline([("feat", vectorizer()), ("clf", clf)])


def random_delete_augment(train: pd.DataFrame, n_rows: int, seed: int) -> pd.DataFrame:
    """与真实干预等量的随机删除：只破坏文本，不针对参考内容。"""
    rng = np.random.default_rng(seed)
    correct = train[train["label"] == 0].reset_index(drop=True)
    picks = rng.integers(0, len(correct), min(n_rows, len(correct)))
    rows = []
    for i in picks:
        ex = correct.iloc[int(i)]
        toks = ex["answer"].split()
        if len(toks) < 5:
            continue
        cut = int(rng.integers(1, max(2, len(toks) // 2)))
        start = int(rng.integers(0, len(toks) - cut))
        edited = " ".join(toks[:start] + toks[start + cut :]).strip()
        if len(edited.split()) < 3:
            continue
        rows.append(
            {
                "question": ex["question"],
                "reference": ex["reference"],
                "answer": edited,
                "label": 2,
            }
        )
    return pd.DataFrame(rows)


def augment(train: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    extra = pairs[["question", "reference", "answer", "derived_label"]].rename(
        columns={"derived_label": "label"}
    )
    return pd.concat([train[["question", "reference", "answer", "label"]], extra], ignore_index=True)


def run() -> dict:
    out_dir = ROOT / "experiments" / RUN_ID
    if not out_dir.is_dir():
        out_dir.mkdir(parents=True)
    results: dict = {}

    for corpus, split in SETTINGS:
        test = load(corpus, split)
        train = load(corpus, "train")
        key = f"{corpus}/{split}"
        results[key] = {}

        y_true = test["label"].to_numpy()
        prior = train["label"].value_counts(normalize=True)
        maj = np.full(len(test), int(prior.idxmax()))
        results[key]["S0_majority"] = evaluate(y_true, maj)

        cei_full = intervene.build(train, seed=0)

        for system in ["S1_tfidf", "S2_tfidf+randdel", "S3_tfidf+CEI-dc", "S4_tfidf+CEI"]:
            metrics_seeds = []
            for seed in SEEDS:
                if system == "S1_tfidf":
                    tr = train[["question", "reference", "answer", "label"]]
                elif system == "S2_tfidf+randdel":
                    n = int((cei_full["operator"] == "delete").sum())
                    tr = pd.concat(
                        [train[["question", "reference", "answer", "label"]],
                         random_delete_augment(train, n, seed)],
                        ignore_index=True,
                    )
                elif system == "S3_tfidf+CEI-dc":
                    pairs = intervene.build(train, seed=seed)
                    tr = augment(train, pairs[pairs["operator"].isin(["delete", "contradict"])])
                else:
                    pairs = intervene.build(train, seed=seed)
                    tr = augment(train, pairs)

                pipe = make_pipeline()
                pipe.fit(compose(tr), tr["label"].to_numpy())
                prob = pipe.predict_proba(compose(test))
                pred = pipe.classes_[prob.argmax(axis=1)]
                m = evaluate(y_true, pred, prob)
                m["seed"] = seed
                metrics_seeds.append(m)

            agg = {}
            for k in ["macro_f1_5", "macro_f1_3", "accuracy_2", "accuracy_5", "ece", "inc_con_swap_rate"]:
                vals = [m.get(k) for m in metrics_seeds if m.get(k) is not None]
                if vals:
                    agg[k] = round(float(np.mean(vals)), 4)
                    agg[k + "_sd"] = round(float(np.std(vals)), 4)
            agg["per_class_f1"] = metrics_seeds[0]["per_class_f1"]
            agg["confusion"] = metrics_seeds[0]["confusion"]
            agg["macro_f1_5_ci"] = bootstrap_ci(y_true, pred)
            results[key][system] = agg
            print(
                f"{key:22s} {system:18s} F1_5={agg['macro_f1_5']:.4f} "
                f"F1_3={agg['macro_f1_3']:.4f} acc2={agg['accuracy_2']:.4f} "
                f"swap={agg['inc_con_swap_rate']:.4f}"
            )

    (out_dir / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "run_id": RUN_ID,
                "data": "SemEval-2013 Task 7 SRA (public, CC-BY-4.0) via hf-mirror",
                "systems": ["S0_majority", "S1_tfidf", "S2_tfidf+randdel", "S3_tfidf+CEI-dc", "S4_tfidf+CEI"],
                "model": "TF-IDF(word 1-2 + char_wb 3-5) + LogisticRegression(C=1, balanced)",
                "seeds": SEEDS,
                "note": "所有数字来自本脚本输出，禁止手改",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    run()
