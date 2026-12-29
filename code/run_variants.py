"""v2：归因诊断 + 先验保持型增广。

v1 观察（experiments/20261107-tfidf-ladder）：
  直接拼接干预样本后，S4 在 4/5 个设定上低于 S1。需要区分两种解释：
  H1 构造痕迹可被学习（模型学到 "Well," / 残留标点，而不是语义对比）
  H2 增广改变了训练集类别先验，评价分布未变

本脚本做两件事：
  1) artifact AUC：能否区分"自然 correct 答案"与"干预生成答案"（H1 的直接证据）
  2) 先验保持加权：让每个类别新增样本的总权重等于该类原有总权重（H2 的修复）
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from cgap import intervene  # noqa: E402
from cgap.data import SETTINGS, load  # noqa: E402
from eval.metrics import evaluate  # noqa: E402

RUN_ID = "20261107-v2-weighting"


def vec() -> FeatureUnion:
    from cgap.features import vectorizer

    return vectorizer()


def compose(df: pd.DataFrame) -> pd.Series:
    from cgap.features import compose as _c

    return _c(df)


def artifact_auc(train: pd.DataFrame, pairs: pd.DataFrame, seed: int = 0) -> float:
    """自然答案 vs 生成答案的可分性（5 折 CV AUC）。越接近 1，构造痕迹越明显。"""
    nat = pd.DataFrame(
        {"q": train.loc[train.label == 0, "question"], "r": train.loc[train.label == 0, "reference"],
         "a": train.loc[train.label == 0, "answer"], "y": 0}
    )
    gen = pd.DataFrame({"q": pairs["question"], "r": pairs["reference"], "a": pairs["answer"], "y": 1})
    df = pd.concat([nat, gen], ignore_index=True)
    X_text = "Q: " + df["q"] + " || R: " + df["r"] + " || A: " + df["a"]
    y = df["y"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X_text, y):
        pipe = Pipeline([("f", vec()), ("c", LogisticRegression(C=1.0, max_iter=2000))])
        pipe.fit(X_text.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[te], pipe.predict_proba(X_text.iloc[te])[:, 1]))
    return float(np.mean(aucs))


def fit_eval(train, test, weights=None, seed=0):
    pipe = Pipeline(
        [("f", vec()), ("c", LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))]
    )
    kw = {} if weights is None else {"c__sample_weight": weights}
    pipe.fit(compose(train), train["label"].to_numpy(), **kw)
    prob = pipe.predict_proba(compose(test))
    pred = pipe.classes_[prob.argmax(axis=1)]
    return evaluate(test["label"].to_numpy(), pred, prob)


def priors_preserving_weights(train: pd.DataFrame, pairs: pd.DataFrame, cap: float = 1.0):
    """每个类别新增样本的总权重 = 该类原有总权重 × cap，避免先验漂移。"""
    nat = train[["question", "reference", "answer", "label"]].copy()
    nat["w"] = 1.0
    gen = pairs[["question", "reference", "answer", "derived_label"]].rename(
        columns={"derived_label": "label"}
    ).copy()
    gen["w"] = 0.0
    for lab, grp in gen.groupby("label"):
        base = float((train["label"] == lab).sum())
        w = min(cap, base / max(len(grp), 1))
        gen.loc[grp.index, "w"] = w
    both = pd.concat([nat, gen], ignore_index=True)
    return both, both["w"].to_numpy()


def main() -> dict:
    out_dir = ROOT / "experiments" / RUN_ID
    if not out_dir.is_dir():
        out_dir.mkdir(parents=True)
    report: dict = {}

    for corpus, split in SETTINGS:
        train, test = load(corpus, "train"), load(corpus, split)
        pairs = intervene.build(train, seed=0)
        key = f"{corpus}/{split}"

        base = fit_eval(train, test)
        both_naive = pd.concat(
            [train[["question", "reference", "answer", "label"]],
             pairs[["question", "reference", "answer", "derived_label"]].rename(columns={"derived_label": "label"})],
            ignore_index=True,
        )
        naive = fit_eval(both_naive, test)
        both_w, w = priors_preserving_weights(train, pairs, cap=1.0)
        weighted = fit_eval(both_w, test, weights=w)
        both_w5, w5 = priors_preserving_weights(train, pairs, cap=0.5)
        weighted_half = fit_eval(both_w5, test, weights=w5)

        report[key] = {
            "n_train": int(len(train)),
            "n_pairs": int(len(pairs)),
            "artifact_auc": round(artifact_auc(train, pairs), 4),
            "S1_natural": {k: base[k] for k in ["macro_f1_5", "macro_f1_3", "accuracy_2", "inc_con_swap_rate", "ece"]},
            "S4_naive_concat": {k: naive[k] for k in ["macro_f1_5", "macro_f1_3", "accuracy_2", "inc_con_swap_rate", "ece"]},
            "V_weight_cap1": {k: weighted[k] for k in ["macro_f1_5", "macro_f1_3", "accuracy_2", "inc_con_swap_rate", "ece"]},
            "V_weight_cap05": {k: weighted_half[k] for k in ["macro_f1_5", "macro_f1_3", "accuracy_2", "inc_con_swap_rate", "ece"]},
        }
        print(
            f"{key:22s} auc={report[key]['artifact_auc']:.3f}  "
            f"base={base['macro_f1_5']:.4f} naive={naive['macro_f1_5']:.4f} "
            f"w1={weighted['macro_f1_5']:.4f} w0.5={weighted_half['macro_f1_5']:.4f}"
        )

    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
