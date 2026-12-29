"""批量把 mkdir(..., exist_ok=True) 改写为"先判断再建"。

原因：本机沙箱的 mkdir 钩子不实现 exist_ok，目录已存在时直接抛
FileExistsError。所有脚本改用显式存在性判断后即可重复运行。

用法：python3 code/fix_mkdir.py [--dry]
"""

import re
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
CODE = WORK / "code"

PATTERNS = [
    # 形如 xxx.mkdir(parents=True, exist_ok=True)
    (re.compile(r"^(\s*)([\w\.\[\]/\(\) ]+?)\.mkdir\(parents=True, exist_ok=True\)\s*$"),
     r"\1if not \2.is_dir():\n\1    \2.mkdir(parents=True)"),
    # 形如 xxx.mkdir(exist_ok=True)
    (re.compile(r"^(\s*)([\w\.\[\]/\(\) ]+?)\.mkdir\(exist_ok=True\)\s*$"),
     r"\1if not \2.is_dir():\n\1    \2.mkdir()"),
    # 形如 xxx.mkdir(parents=True) 但可能已存在
    (re.compile(r"^(\s*)([\w\.\[\]/\(\) ]+?)\.mkdir\(parents=True\)\s*$"),
     r"\1if not \2.is_dir():\n\1    \2.mkdir(parents=True)"),
]


def main() -> int:
    dry = "--dry" in sys.argv
    changed = 0
    for path in sorted(CODE.rglob("*.py")):
        if path.name == Path(__file__).name:
            continue
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        out, hit = [], False
        for line in lines:
            stripped = line.rstrip("\n")
            repl = None
            for pat, sub in PATTERNS:
                if pat.match(stripped):
                    repl = pat.sub(sub, stripped) + "\n"
                    break
            if repl and repl != line:
                out.append(repl)
                hit = True
            else:
                out.append(line)
        if hit:
            changed += 1
            print(f"{'[dry] ' if dry else ''}fixed {path.relative_to(WORK)}")
            if not dry:
                path.write_text("".join(out), encoding="utf-8")
    print(f"\n共 {changed} 个文件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
