r"""Systematic PII screen over every public parquet under data/public/.

The screen is a pattern scan, not a de-identification certification. It reports
counts per pattern and per file together with redacted samples, so the numbers
can be quoted in the paper's ethics section without overstating them.

Usage:
    python3 code/pii_scan.py        # writes reports/pii_scan.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "public"
OUT = ROOT / "reports" / "pii_scan.json"

PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    "url": re.compile(r"https?://\S+|www\.\S+", re.I),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "phone_like": re.compile(r"(?<!\d)(?:\+\d{1,3}[ \-]?)?(?:\d[ \-]?){9,14}\d(?!\d)"),
    "long_digit": re.compile(r"(?<!\d)\d{8,}(?!\d)"),
    "at_handle": re.compile(r"(?<!\w)@[A-Za-z0-9_]{3,}"),
    "ssn_like": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}

# Columns whose very name would signal a direct identifier.
NAME_HINTS = re.compile(r"\b(name|email|student|user|phone|address|ssn|id_no)\b", re.I)

# Findings from inspecting the matched strings in their original context.
# These are qualitative judgements, not outputs of the regex screen.
MANUAL_REVIEW = {
    "short_answer_grading_corpora": (
        "Beetle and SciEntsBank parquet files have zero matches for every pattern. "
        "They contain answer IDs, question text, student answers and reference "
        "answers, with no student names or student identifiers."
    ),
    "mnli": (
        "All matches occur in the premise field and come from publicly published "
        "source text (government reports, news articles, travel guides). Examples "
        "include institutional contact addresses such as AgencyProtocols@gao.gov, "
        "public hotlines such as 800-677-1116, and www URLs. Long digit strings and "
        "phone-like strings are mostly year ranges and quantities. These are contact "
        "details printed in the source documents, not identifiers of study "
        "participants; we do not use them to identify anyone and do not redistribute "
        "the corpus."
    ),
    "asag2024_unused": (
        "ASAG2024 is not used in the paper. Its IPv4 matches are example network "
        "addresses in computer-networking questions (for example 10.0.0.255 and "
        "0.0.0.0/8), and its single phone_like match is the quantity 4 294 967 296 "
        "(2^32) in an IPv4 answer. All are false positives."
    ),
    "mohler_unused": "Mohler is not used in the paper and has zero matches.",
    "conclusion": (
        "The screen found no student-level identifiers in the corpora used for the "
        "main results. An automated regex screen is not a de-identification "
        "certification, and the published contact details present in the external "
        "MNLI corpus are reported here rather than described as absent."
    ),
}


def redact(s: str, keep: int = 3) -> str:
    s = s.replace("\n", " ")[:80]
    if len(s) <= 2 * keep:
        return s[:keep] + "*" * (len(s) - keep)
    return s[:keep] + "*" * (len(s) - 2 * keep) + s[-keep:]


def main() -> dict:
    files = sorted(DATA.rglob("*.parquet"))
    report = {
        "scope": "all parquet files under data/public/, including files not used in the paper",
        "method": "regex pattern screen over every string cell; no human adjudication",
        "caveats": [
            "An automated screen is not a de-identification certification.",
            "Numeric answer IDs are dataset-internal identifiers, not student identifiers.",
            "Person names inside question stems are pedagogical context; the screen does "
            "not treat capitalised word pairs as PII because the false-positive rate is high.",
            "Digit-string patterns can match scientific quantities and reference numbers.",
        ],
        "manual_review": MANUAL_REVIEW,
        "by_file": {},
        "totals": {k: 0 for k in PATTERNS},
        "totals_identifier_columns": 0,
        "totals_text_cells": 0,
    }
    for p in files:
        df = pd.read_parquet(p)
        entry = {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "identifier_named_columns": [c for c in df.columns if NAME_HINTS.search(str(c))],
            "hits": {k: 0 for k in PATTERNS},
            "samples": {k: [] for k in PATTERNS},
            "text_cells": 0,
        }
        entry["identifier_named_columns"] = [
            c for c in entry["identifier_named_columns"]
            if str(c).lower() not in {"id", "answer_id", "question_id", "qid", "ref_id"}
        ]
        for col in df.columns:
            if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
                continue
            for val in df[col].dropna().astype(str):
                entry["text_cells"] += 1
                for name, rx in PATTERNS.items():
                    for m in rx.finditer(val):
                        entry["hits"][name] += 1
                        if len(entry["samples"][name]) < 3:
                            entry["samples"][name].append(redact(m.group(0)))
        for name, n in entry["hits"].items():
            report["totals"][name] += n
        report["totals_text_cells"] += entry["text_cells"]
        report["totals_identifier_columns"] += len(entry["identifier_named_columns"])
        report["by_file"][str(p.relative_to(ROOT))] = entry

    report["files_scanned"] = len(files)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = main()
    print(f"scanned {r['files_scanned']} parquet files, {r['totals_text_cells']} text cells")
    print("identifier-named columns (excluding dataset IDs):", r["totals_identifier_columns"])
    for k, v in r["totals"].items():
        print(f"  {k:14s}: {v}")
    print("wrote", OUT)
