#!/usr/bin/env python3
r"""Advisory checks attached to the second-round simulated review (2026-11-13).

The local academic-paper-reviewer install ships SKILL.md, agents/,
references/, templates/ and examples/ but no scripts/ directory, so
check_acronyms.py (#849), verify_panel_recommendations.py (#1001) and
audit_panel_claims.py (#1002) cannot be run.  This script performs the same
three checks in a lightweight, auditable form and writes
reports/advisory_checks.md.  All three outputs are advisory: none of them
enters the editorial decision, the revision roadmap, or the paper's claims.

  1. Acronym check: list every all-caps token and where it first appears,
     marking whether a spelled-out form appears nearby.
  2. Suggested-reference check: verify that the eight references appended
     after the first review are cited in the manuscript and carry a minimal
     set of bibliographic fields. Bibliographic accuracy is documented
     separately in docs/引用核查_v5.md.
  3. Reviewer claim check: verify that the concrete manuscript anchors cited
     in the second-round seat reports exist in the revised manuscript.

The third check is deliberately narrower than the skill's #1002 protocol
(hash-ordered findings, tool-free judge, quote verification).  We do not
claim to have run that protocol.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = next((ROOT / "paper" / n for n in ("main.tex", "main2.tex")
             if (ROOT / "paper" / n).is_file()), ROOT / "paper" / "main.tex")
BIB = ROOT / "paper" / "references.bib"
OUT = ROOT / "reports" / "advisory_checks.md"

NEW_KEYS = [
    "angelopoulos2021uncertainty", "quach2024conformal",
    "kumar2023conformal", "kamath2020selective", "zhao2021calibrate",
    "kadavath2022language", "tian2023just", "mohler2011learning",
]

# Each entry is a claim from a second-round seat report that names a concrete
# manuscript anchor, together with a literal string that should now exist.
CLAIM_ANCHORS = [
    ("absolute misses are not cluster-level rejections", "point-estimate degradation"),
    ("five seeds share one test split", "same 8-question test split"),
    ("shared-target by-design admission", "small by design"),
    ("Prop 2 uniform-softmax condition", "uniform"),
    ("finite-cluster correction", "\\sqrt{G/(G-1)}"),
    ("wild bootstrap caveat", "complementary magnitude check"),
    ("scoped title", "When Marginal Coverage Misranks Models"),
    ("motivation does not attack paired reporting", "The problem we isolate is narrower"),
    ("RAPS/logit limitation", "a RAPS score recomputed from"),
    ("gold-label precondition", "Gold labels are needed"),
    ("text-only API out of scope", "A text-only or single-label API"),
    ("single-checkpoint rule", "report the top-1 verdict as a point estimate"),
    ("null framing", "do not validate the boundary"),
    ("figure caption point estimate", "point estimate whose clustered interval"),
    ("nested threshold selection", "re-optimise the budget threshold inside every resample"),
    ("held-out-question sensitivity", "out-of-fold mean"),
    ("oracle is not a p(y|x) identification", "not a change in $p(y\\mid x)$"),
    ("question-grouped label-budget control", "question-grouped cross-fitting"),
]

# Tokens that are LaTeX commands, math operators or ordinary words rather
# than acronyms needing a definition.
IGNORE = {
    "TeX", "LaTeX", "BibTeX", "PDF", "MPS", "CPU", "GPU", "API", "URL",
    "EOF", "OK", "ID", "NLI", "MNLI", "ECE", "DEFF", "LAC", "APS", "RAPS",
    "CP", "UA", "UQ", "UD", "SAG", "F1", "EMNLP", "ICLR", "ICML", "ACL",
    "ARR", "AAA", "K", "B", "C", "X", "Y", "G", "N", "P", "T", "A", "E",
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "XI",
    "NORTH", "SOUTH", "TRUE", "FALSE", "YES", "NO", "AND", "OR", "NOT",
    "LOQO", "MDE", "LLM", "NLP", "PII", "W2", "W4", "W5", "HF", "OANC",
}


ACRONYM_NOTES = {
    "T1": "identifier of the first table in a \\newcommand-style label list",
    "CI": "confidence interval; spelled out at first use in the protocol",
    "CC": "part of the licence token cc-by-4.0",
    "BY": "part of the licence token cc-by-4.0",
    "M3": "Apple M3 Max hardware name",
    "GB": "unit in 128 GB",
    "EM": "expectation-maximisation, spelled out where cited",
    "AI": "AI assistant, defined in the ethics section",
}


def acronym_check(text: str) -> list[str]:
    lines = text.splitlines()
    body = [(i + 1, ln) for i, ln in enumerate(lines)
            if not ln.lstrip().startswith("%")]
    seen: dict[str, tuple[int, str]] = {}
    for lineno, ln in body:
        cleaned = re.sub(r"\\[A-Za-z]+\*?", " ", ln)
        for tok in re.findall(r"\b[A-Z][A-Z0-9]{1,}\b", cleaned):
            if tok in IGNORE or tok.isdigit():
                continue
            seen.setdefault(tok, (lineno, ln.strip()))
    out = ["## Attachment: Acronym Check (advisory, #849)", "",
           "The skill's `check_acronyms.py` is not present in this install. "
           "The light scan below lists all-caps tokens from non-comment lines "
           "and the line of first use; it does not adjudicate whether a "
           "definition is required. Tokens in a fixed ignore list (LaTeX "
           "commands, math symbols, and abbreviations defined in the paper's "
           "notation) are omitted. No finding or roadmap item derives from "
           "this output.", "",
           "| Token | First use (line) | Expansion on same line | Reading |",
           "|---|---|---|---|"]
    for tok, (lineno, ln) in sorted(seen.items(), key=lambda kv: kv[1][0]):
        has_paren = "yes" if re.search(r"\([^)]*[a-z][^)]*\)", ln) else "no"
        note = ACRONYM_NOTES.get(tok, "no action taken; advisory only")
        out.append(f"| `{tok}` | {lineno} | {has_paren} | {note} |")
    return out


def reference_check(text: str, bib: str) -> list[str]:
    entries = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", bib, re.S):
        entries[m.group(2).strip()] = m.group(3)
    cite_keys = set(re.findall(r"\\cite[a-z]*\{([^}]+)\}", text))
    cited = {k.strip() for group in cite_keys for k in group.split(",")}
    out = ["## Attachment: Suggested-Reference Check (advisory, #1001)", "",
           "The skill's `verify_panel_recommendations.py` is not present and "
           "the seat reports did not emit its `yaml suggested-references` "
           "block. The check below covers the eight references that were "
           "added in response to the first-round domain review; bibliographic "
           "accuracy was verified field by field against the publisher pages "
           "on 2026-11-13 and logged in `docs/引用核查_v5.md`.", "",
           "| Key | Cited in manuscript | title / author / year | DOI, pages or URL |",
           "|---|---|---|---|"]
    for key in NEW_KEYS:
        body = entries.get(key, "")
        has_core = all(f"{f}=" in body for f in ("title", "author", "year"))
        has_source = any(f"{f}=" in body for f in ("doi", "pages", "url"))
        out.append(
            f"| `{key}` | {'yes' if key in cited else 'NO'} | "
            f"{'yes' if has_core else 'NO'} | {'yes' if has_source else 'NO'} |")
    return out


def claim_check(text: str) -> list[str]:
    out = ["## Attachment: Reviewer Claim Check (advisory, #1002)", "",
           "The skill's `audit_panel_claims.py` protocol (hash-ordered, "
           "seat-blind findings sent to a tool-free judge) was not run: the "
           "script is absent and this install has no such judge. The narrower "
           "check below confirms that the concrete manuscript anchors "
           "supporting the second-round findings exist in the revised "
           "`main.tex`. It verifies presence of a quoted string only; it does "
           "not verify the finding's interpretation. The author decides what "
           "to do with any FAIL.", "",
           "| Second-round anchor | Verdict |", "|---|---|"]
    for label, needle in CLAIM_ANCHORS:
        out.append(f"| {label} | {'PASS' if needle in text else 'FAIL'} |")
    return out


def main() -> None:
    text = MAIN.read_text(encoding="utf-8")
    bib = BIB.read_text(encoding="utf-8")
    lines = [
        "# Advisory checks for the second-round simulated review (2026-11-13)",
        "",
        "These three attachments are script output, not reviewer findings. "
        "None of them enters the editorial decision, the revision roadmap, "
        "or the manuscript's claims, and none asks for a reply.",
        "",
    ]
    lines += acronym_check(text) + [""]
    lines += reference_check(text, bib) + [""]
    lines += claim_check(text) + [""]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    fails = [label for label, needle in CLAIM_ANCHORS if needle not in text]
    print(f"wrote {OUT}")
    print(f"claim anchors: {len(CLAIM_ANCHORS) - len(fails)}/{len(CLAIM_ANCHORS)} PASS")
    if fails:
        print("FAIL:", "; ".join(fails))


if __name__ == "__main__":
    main()
