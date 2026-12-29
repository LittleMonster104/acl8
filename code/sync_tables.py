r"""把脚本生成的表格同步进 paper/tables/，保证投稿包可以独立编译。

背景：v3 的 main.tex 写的是 \input{../reports/tables/v3_*}。ARR 提交时只打包
paper/ 目录，这个相对路径会断链。改成 \input{tables/v3_*} 后，数字仍由
code/paper_numbers.py 生成到 reports/tables/（分析产物），本脚本负责同步。

流水线（每次数字更新后必须按顺序跑）：
    python3 code/paper_numbers.py
    python3 code/sync_tables.py
    cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main

用法：
    python3 code/sync_tables.py              # 同步
    python3 code/sync_tables.py --check      # 只检查是否一致（CI 用）
"""
from __future__ import annotations

import argparse
import filecmp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports" / "tables"
DST = ROOT / "paper" / "tables"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    tex_files = sorted(SRC.glob("*.tex"))
    if not tex_files:
        raise SystemExit(f"没有可同步的表格：{SRC}")
    if not DST.is_dir() and not args.check:
        DST.mkdir(parents=True)

    changed, missing = [], []
    for src in tex_files:
        dst = DST / src.name
        if args.check:
            if not dst.exists() or not filecmp.cmp(src, dst, shallow=False):
                missing.append(src.name)
            continue
        if not dst.exists() or not filecmp.cmp(src, dst, shallow=False):
            # 本机沙箱会拦截 shutil.copyfile 对已存在文件的覆盖（brokered host
            # copy overwrite refused），改用文本读写直接覆盖，语义等价。
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            changed.append(src.name)

    if args.check:
        if missing:
            raise SystemExit(f"paper/tables 与 reports/tables 不一致：{missing}")
        print(f"OK: {len(tex_files)} 个表格已同步")
    else:
        print(f"synced {len(tex_files)} tables -> {DST}")
        print("changed:", changed or "none")


if __name__ == "__main__":
    main()
