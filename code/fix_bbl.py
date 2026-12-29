r"""按当前 main.tex 的引用重建 main.bbl（本机无 TeX，无法跑 bibtex）。

背景：paper/main.bbl 是旧稿遗留的 41 条，当前正文引用 15 条，其中
caruana1997multitask / liu2019roberta / williams2018broad 三条在 .bbl 里
完全缺失。若直接编译会出现 (?) 引用，且未引用的 26 条会被误列进参考文献。

本脚本：
  1. 从 main.tex 抽取 \cite* 的 key 集合；
  2. 从 main.bbl 按 \bibitem 切块，只保留被引用的块；
  3. 缺失的三条按 references.bib 的字段以 natbib 格式补入（EXTRA_ENTRIES）；
  4. 按短标签字母序重排，写回 paper/main.bbl。

注意：正式投稿前仍应在装有 TeX 的机器上跑一遍 bibtex 重新生成；
本脚本只是让当前源码在无 TeX 环境下也能编译出正确的引用。

用法：
    python3 code/fix_bbl.py            # 重建
    python3 code/fix_bbl.py --check    # 只检查一致性
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "paper" / "main.tex"
BBL = ROOT / "paper" / "main.bbl"

# 三条在旧 .bbl 中缺失、但正文确实引用的文献；字段与 references.bib 一致。
EXTRA_ENTRIES = {
    "caruana1997multitask": (
        r"\bibitem[Caruana(1997)]{caruana1997multitask}" "\n"
        "Rich Caruana. 1997.\n"
        r"\newblock Multitask learning." "\n"
        r"\newblock \emph{Machine Learning}, 28(1):41--75."
    ),
    "liu2019roberta": (
        r"\bibitem[Liu et~al.(2019)Liu, Ott, Goyal, Du, Joshi, Chen, Levy, Lewis,"
        " Zettlemoyer, and Stoyanov]{liu2019roberta}" "\n"
        "Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, "
        "Omer Levy, Mike Lewis, Luke Zettlemoyer, and Veselin Stoyanov. 2019.\n"
        r"\newblock \href {https://arxiv.org/abs/1907.11692} {{RoBERTa}: A robustly"
        " optimized {BERT} pretraining approach}." "\n"
        r"\newblock \emph{arXiv preprint arXiv:1907.11692}."
    ),
    "williams2018broad": (
        r"\bibitem[Williams et~al.(2018)Williams, Nangia, and Bowman]"
        "{williams2018broad}" "\n"
        "Adina Williams, Nikita Nangia, and Samuel~R. Bowman. 2018.\n"
        r"\newblock A broad-coverage challenge corpus for sentence understanding"
        " through inference." "\n"
        r"\newblock In \emph{Proceedings of the 2018 Conference of the North"
        " American Chapter of the Association for Computational Linguistics:"
        " Human Language Technologies, Volume 1 (Long Papers)}, pages 1112--1122."
    ),
}


def cited_keys() -> set[str]:
    tex = TEX.read_text(encoding="utf-8")
    out: set[str] = set()
    for m in re.finditer(r"\\cite[tp]?\{([^}]+)\}", tex):
        out |= {x.strip() for x in m.group(1).split(",")}
    return out


def parse_blocks(text: str) -> dict[str, tuple[str, str]]:
    """返回 key -> (排序用短标签, 完整 bibitem 块)。"""
    starts = [m for m in re.finditer(r"^\\bibitem\[", text, re.M)]
    out: dict[str, tuple[str, str]] = {}
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else text.find(
            r"\end{thebibliography}")
        block = text[m.start():end].rstrip()
        km = re.match(r"\\bibitem\[([^]]*)\]\{([^}]+)\}", block)
        if not km:
            continue
        label, key = km.group(1), km.group(2)
        # natbib 会把多作者标签包一层 {}（如 {Black and Wiliam(1998)}），
        # 排序键需去掉花括号，否则旧条目会一律排到新增条目之后。
        short = label.split("(")[0].strip("{}").lower()
        yr = re.search(r"\((\d{4})\)", label)
        out[key] = (f"{short}{(yr.group(1) if yr else '')}", block)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    cited = cited_keys()
    blocks = parse_blocks(BBL.read_text(encoding="utf-8"))
    missing = sorted(cited - set(blocks) - set(EXTRA_ENTRIES))
    if missing:
        raise SystemExit(f"以下引用既不在 .bbl 也没有补录模板：{missing}")

    if args.check:
        extra = sorted(set(blocks) - cited)
        print(f"cited={len(cited)} bbl={len(blocks)} missing={len(cited - set(blocks))} "
              f"uncited_in_bbl={len(extra)}")
        return

    merged = {k: v for k, v in blocks.items() if k in cited}
    for k, block in EXTRA_ENTRIES.items():
        if k in cited:
            km = re.match(r"\\bibitem\[([^]]*)\]\{([^}]+)\}", block)
            label = km.group(1)
            short = label.split("(")[0].strip("{}").lower()
            yr = re.search(r"\((\d{4})\)", label)
            merged[k] = (f"{short}{(yr.group(1) if yr else '')}", block)

    ordered = [v[1] for _, v in sorted(merged.items(), key=lambda kv: kv[1][0])]
    out = ("\\begin{thebibliography}{" + str(len(ordered)) + "}\n"
           "\\providecommand{\\natexlab}[1]{#1}\n\n"
           + "\n\n".join(ordered)
           + "\n\n\\end{thebibliography}\n")
    BBL.write_text(out, encoding="utf-8")
    print(f"rebuilt {BBL}: {len(ordered)} entries | "
          f"added {sorted(cited - set(blocks))} | "
          f"dropped {sorted(set(blocks) - cited)}")


if __name__ == "__main__":
    main()
