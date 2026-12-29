"""统一特征定义：所有 CPU 实验必须共用，否则数字不可比。"""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, strip_accents="unicode")),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=60000
                ),
            ),
        ]
    )


def compose(df: pd.DataFrame) -> pd.Series:
    return "Q: " + df["question"].fillna("") + " || R: " + df["reference"].fillna("") + " || A: " + df["answer"].fillna("")
