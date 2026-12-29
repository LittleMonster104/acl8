r"""Pre-submission consistency checks for the v5 paper (no TeX required).

Checks:
  1. every \cite* key exists in references.bib and main.bbl;
  2. every \ref/\eqref target has a \label somewhere in main.tex or an \input;
  3. every \input and \includegraphics target exists;
  4. no stale v3 claims or overclaiming phrases survive in the body;
  5. the honesty/red-line statements are present;
  6. braces are balanced in main.tex (ignoring comments).

Usage: python3 code/v5_check.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
main_path = next((PAPER / n for n in ("main.tex", "main2.tex")
                 if (PAPER / n).is_file()), None)
if main_path is None:
    raise SystemExit("missing paper/main.tex or paper/main2.tex")
main = main_path.read_text(encoding="utf-8")
bib = (PAPER / "references.bib").read_text(encoding="utf-8")
bbl = (PAPER / f"{main_path.stem}.bbl").read_text(encoding="utf-8")

problems: list[str] = []
warnings: list[str] = []


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        # remove unescaped % comments
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        out.append(cleaned)
    return "\n".join(out)


body = strip_comments(main)

# --- gather all \input content -------------------------------------------------
inputs = re.findall(r"\\input\{([^}]*)\}", body)
input_texts: dict[str, str] = {}
for name in inputs:
    p = PAPER / (name if name.endswith(".tex") else name + ".tex")
    if not p.exists():
        problems.append(f"missing \\input target: {p}")
        continue
    input_texts[name] = p.read_text(encoding="utf-8")
all_text = body + "\n" + "\n".join(input_texts.values())

# --- 1. citations --------------------------------------------------------------
cite_keys: set[str] = set()
for group in re.findall(r"\\cite[a-zA-Z]*\{([^}]*)\}", all_text):
    cite_keys.update(k.strip() for k in group.split(",") if k.strip())
bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
bbl_keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}", bbl))
for k in sorted(cite_keys - bib_keys):
    problems.append(f"cite key not in references.bib: {k}")
for k in sorted(cite_keys - bbl_keys):
    problems.append(f"cite key not in {main_path.stem}.bbl: {k}")
unused_bbl = sorted(bbl_keys - cite_keys)
if unused_bbl:
    warnings.append(f"bbl entries not cited (bibtex will drop them): {unused_bbl}")

# --- 2. cross references -------------------------------------------------------
labels: set[str] = set()
for text in [body, *input_texts.values()]:
    labels.update(re.findall(r"\\label\{([^}]*)\}", strip_comments(text)))
refs: set[str] = set()
for text in [body, *input_texts.values()]:
    refs.update(re.findall(r"\\(?:ref|eqref|autoref|Cref|cref)\{([^}]*)\}",
                           strip_comments(text)))
for r in sorted(refs - labels):
    problems.append(f"undefined \\ref target: {r}")

# --- 3. graphics ---------------------------------------------------------------
for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body):
    p = PAPER / g
    if not p.exists():
        p = PAPER / (g + ".pdf")
    if not p.exists():
        problems.append(f"missing figure: {g}")

# --- 4. overclaiming / stale v3 claims ----------------------------------------
FORBIDDEN = [
    "+4.3",
    "4.3 points",
    "raises macro-F1",
    "our method outperforms",
    "we propose a new classifier",
    "significantly outperforms",
    "state-of-the-art performance",
    "stronger models are less reliable",
    "CP abstention is more accurate",
    "coverage guarantees that the model is reliable",
]
low = body.lower()
for phrase in FORBIDDEN:
    if phrase.lower() in low:
        problems.append(f"forbidden claim present: {phrase!r}")

REQUIRED = [
    "not more accurate",
    "not ability-matched",
    "no method-level positive result",
    "we do not claim",
    "zero-shot",
    "Proposition",
    "Limitations",
    "AI assistant",
]
for phrase in REQUIRED:
    if phrase.lower() not in low:
        warnings.append(f"expected honesty statement missing: {phrase!r}")

# --- 5. brace balance ----------------------------------------------------------
# crude but effective: ignore escaped braces
tmp = re.sub(r"\\[{}]", "", body)
depth = 0
for ch in tmp:
    if ch == "{":
        depth += 1
    elif ch == "}":
        depth -= 1
        if depth < 0:
            problems.append("unbalanced braces: extra '}'")
            break
if depth > 0:
    problems.append(f"unbalanced braces: {depth} unclosed '{{'")

# --- 6. document structure -----------------------------------------------------
for env in ["document", "abstract", "thebibliography"]:
    if env == "thebibliography":
        continue
    if f"\\begin{{{env}}}" not in body or f"\\end{{{env}}}" not in body:
        problems.append(f"missing {env} environment")
if "\\todo" in body:
    warnings.append("\\todo macro used in body")

# --- report --------------------------------------------------------------------
print(f"cite keys: {len(cite_keys)}  |  bib: {len(bib_keys)}  |  bbl: {len(bbl_keys)}")
print(f"labels: {len(labels)}  |  refs: {len(refs)}  |  inputs: {len(inputs)}")
for w in warnings:
    print("WARN:", w)
if problems:
    for p in problems:
        print("FAIL:", p)
    sys.exit(1)
print("v5 paper consistency: OK")
