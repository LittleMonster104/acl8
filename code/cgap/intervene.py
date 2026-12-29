"""证据干预：从公开数据的训练集自动构造"最小对"。

动机
----
SemEval-2013 SRA 只有答案级 5-way 标签，没有概念/片段级标注。
我们不需要新的标注：对一条**已被标注为 correct** 的答案施加三种保持或改变语义的
最小编辑，编辑类型本身就确定了新的标签：

  DELETE  删除承载必需内容的最长片段  -> partially_correct_incomplete (2)
  CONTRADICT 对承载内容的片段加否定/改数值 -> contradictory (1)
  CONTROL 同义替换或语义中性插入      -> 仍为 correct (0)

这样得到的监督信号完全来自公开数据 + 确定性规则，无人工标注、无外部语料。
"""
from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass

import pandas as pd

STOP = set(
    """a an the of to in on at by for with from into over under between and or but if then
    that this these those it its they them their there here is are was were be been being
    do does did not no as so because which who whom what when where why how you your i we
    he she his her """.split()
)

CLAUSE_RE = re.compile(r"(?<=[.?!;])\s+|,\s*(?=(?:so|because|but|and|which|then)\b)", re.I)
PP_RE = re.compile(
    r"\b(?:because|since|so that|in order to|between\s+[^,.;]+|from\s+[^,.;]+|"
    r"by\s+[^,.;]+|with\s+[^,.;]+|at\s+[^,.;]+|in\s+[^,.;]+|when\s+[^,.;]+)",
    re.I,
)
AUX_RE = re.compile(
    r"\b(is|are|was|were|has|have|had|can|could|will|would|should|must|does|do|did|"
    r"creates?|causes?|makes?|separates?)\b",
    re.I,
)
NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
SYNONYMS = {
    "because": ["since"],
    "since": ["because"],
    "shows": ["indicates"],
    "show": ["indicate"],
    "big": ["large"],
    "small": ["little"],
    "hard": ["difficult"],
    "use": ["employ"],
    "gets": ["becomes"],
    "get": ["become"],
    "connected": ["attached"],
    "connection": ["link"],
    "different": ["dissimilar"],
}


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOP and len(t) > 1}


def split_clauses(text: str) -> list[str]:
    parts = [p.strip() for p in CLAUSE_RE.split(text) if p and p.strip()]
    return [p for p in parts if len(tokens(p)) >= 2]


def candidate_spans(answer: str) -> list[str]:
    """可删除的片段：优先子句，退化到介词/状语短语。"""
    clauses = split_clauses(answer)
    if len(clauses) >= 2:
        return clauses
    spans = [m.group(0).strip() for m in PP_RE.finditer(answer)]
    spans = [s for s in spans if 2 <= len(tokens(s)) <= len(tokens(answer)) - 3]
    return spans


def _overlap(span: str, reference: str) -> float:
    a, b = content_tokens(span), content_tokens(reference)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a)


def _splice(answer: str, span: str, replacement: str) -> str:
    idx = answer.find(span)
    if idx < 0:
        return answer
    return (answer[:idx] + replacement + answer[idx + len(span) :]).strip()


def _tidy(text: str) -> str:
    """删除片段后清理标点残渣：'... water .' -> '... water.'"""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,;:?!])", r"\1", text)
    text = re.sub(r"([.,;:])\1+", r"\1", text)
    text = text.strip(" ,;:")
    if text and text[0].islower() and text[:1].isalpha():
        pass
    if text and text[-1] not in ".?!":
        text += "."
    return text


def delete_operator(answer: str, reference: str) -> tuple[str, str] | None:
    spans = candidate_spans(answer)
    if not spans:
        return None
    span = max(spans, key=lambda s: (_overlap(s, reference), len(tokens(s))))
    edited = _tidy(_splice(answer, span, ""))
    if len(tokens(edited)) < 3 or edited == _tidy(answer):
        return None
    return edited, span


def contradict_operator(answer: str, reference: str) -> tuple[str, str] | None:
    clauses = split_clauses(answer) or [answer]
    clauses = [c for c in clauses if _overlap(c, reference) > 0] or clauses
    span = max(clauses, key=lambda s: (_overlap(s, reference), len(tokens(s))))

    num = NUM_RE.search(span)
    if num:  # 改数值足以构成"与要求冲突"
        old = num.group(0)
        try:
            new = str(int(float(old) * 2)) if float(old) else "2"
        except ValueError:
            new = "2"
        edited = _tidy(_splice(answer, old, new))
        return (edited, old) if edited != _tidy(answer) else None

    aux = AUX_RE.search(span)
    if not aux:
        return None
    word = aux.group(0)
    neg = "cannot" if word.lower() == "can" else f"{word} not"
    negated = span[: aux.start()] + neg + span[aux.end() :]
    edited = _tidy(_splice(answer, span, negated))
    return (edited, span) if edited != _tidy(answer) else None


PHRASE_EQ = [
    ("is not", "isn't"),
    ("are not", "aren't"),
    ("was not", "wasn't"),
    ("does not", "doesn't"),
    ("do not", "don't"),
    ("cannot", "can't"),
    ("there is", "there's"),
    ("it is", "it's"),
    ("that is", "that's"),
    ("in order to", "to"),
    ("a lot of", "many"),
    ("due to", "because of"),
]


def control_operator(answer: str, reference: str, rng: random.Random) -> tuple[str, str] | None:
    """语义保持的最小编辑：短语等价替换 > 单词同义替换 > 话语标记插入。"""
    lowered = answer.lower()
    phrasal = [(p, q) for p, q in PHRASE_EQ if p in lowered]
    if phrasal:
        p, q = rng.choice(phrasal)
        edited = _tidy(re.sub(rf"\b{re.escape(p)}\b", q, answer, count=1, flags=re.I))
        if edited != _tidy(answer):
            return edited, f"phrase:{p}"

    words = re.findall(r"[A-Za-z]+", answer)
    hits = [w for w in words if w.lower() in SYNONYMS]
    if hits:
        w = rng.choice(hits)
        new = rng.choice(SYNONYMS[w.lower()])
        if w[0].isupper():
            new = new.capitalize()
        edited = _tidy(re.sub(rf"\b{re.escape(w)}\b", new, answer, count=1))
        if edited != _tidy(answer):
            return edited, f"synonym:{w}"

    edited = _tidy("Well, " + answer[0].lower() + answer[1:]) if answer else ""
    return (edited, "discourse:well") if edited != _tidy(answer) else None


@dataclass
class Intervention:
    uid: str
    source_uid: str
    operator: str
    derived_label: int
    question: str
    reference: str
    answer: str
    original: str
    edit_span: str


OPERATORS = {
    "delete": (delete_operator, 2),
    "contradict": (contradict_operator, 1),
    "control": (control_operator, 0),
}


def build(answers: pd.DataFrame, seed: int = 0, max_per_source: int = 3) -> pd.DataFrame:
    """只对 correct 答案生成；每个来源最多 max_per_source 条，避免重复主导训练集。"""
    rng = random.Random(seed)
    rows: list[dict] = []
    correct = answers[answers["label"] == 0]
    for _, ex in correct.iterrows():
        made = 0
        order = ["delete", "contradict", "control"]
        rng.shuffle(order)
        for op in order:
            if made >= max_per_source:
                break
            fn, label = OPERATORS[op]
            out = fn(ex["answer"], ex["reference"], rng) if op == "control" else fn(
                ex["answer"], ex["reference"]
            )
            if out is None:
                continue
            edited, span = out
            rows.append(
                asdict(
                    Intervention(
                        uid=f"{ex['uid']}::{op}",
                        source_uid=ex["uid"],
                        operator=op,
                        derived_label=label,
                        question=ex["question"],
                        reference=ex["reference"],
                        answer=edited,
                        original=ex["answer"],
                        edit_span=span,
                    )
                )
            )
            made += 1
    return pd.DataFrame(rows)


def audit(df: pd.DataFrame) -> dict:
    """构造过程的客观统计，直接进论文的构建表。"""
    if df.empty:
        return {"n": 0}
    rates = [
        abs(len(tokens(a)) - len(tokens(o))) / max(len(tokens(o)), 1)
        for a, o in zip(df["answer"], df["original"])
    ]
    stats = {"n": int(len(df)), "by_operator": df["operator"].value_counts().to_dict()}
    stats["mean_token_delete_rate"] = round(sum(rates) / len(rates), 3)
    stats["changed_ratio"] = round(float((df["answer"] != df["original"]).mean()), 3)
    stats["by_operator_token_rate"] = {
        op: round(
            sum(r for r, o in zip(rates, df["operator"]) if o == op)
            / max(sum(1 for o in df["operator"] if o == op), 1),
            3,
        )
        for op in df["operator"].unique()
    }
    return stats


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from cgap.data import ROOT, load

    report = {}
    for corpus in ["beetle", "scientsbank"]:
        train = load(corpus, "train")
        pairs = build(train, seed=0)
        report[corpus] = audit(pairs)
        pairs.to_parquet(ROOT / f"data/derived/interventions_{corpus}.parquet", index=False)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "intervention_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
