"""下载本地 LLM 基线模型（全本地约束下不能调商业 API）。

默认取 Qwen2.5-1.5B-Instruct：2.9 GB，M3 Max 上 MPS 推理可跑，
足以充当 zero/few-shot 对照；论文里如实写明规模与位置。

用法：python3 code/fetch_llm.py [repo]
"""

import os
import pathlib
import socket
import sys
import tempfile
import urllib.request

WORK = pathlib.Path(__file__).resolve().parents[1]
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir(parents=True)
os.environ["TMPDIR"] = str(TMP)
tempfile.tempdir = str(TMP)
socket.setdefaulttimeout(600)

BASE = "https://hf-mirror.com/{repo}/resolve/main/{path}"
FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
]


def main() -> int:
    repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct"
    target = WORK / "models" / repo.replace("/", "__")
    target.mkdir(parents=True)
    for name in FILES:
        dst = target / name
        if dst.exists() and dst.stat().st_size > 1024:
            print(f"  skip {name:24s} {dst.stat().st_size / 1048576:8.1f} MB")
            continue
        url = BASE.format(repo=repo, path=name)
        try:
            with urllib.request.urlopen(url) as r:
                data = r.read()
            dst.write_bytes(data)
            print(f"  ok   {name:24s} {len(data) / 1048576:8.1f} MB")
        except Exception as exc:
            print(f"  FAIL {name:24s} {type(exc).__name__}: {str(exc)[:80]}")
    total = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"\n{target.name}: {total / 1048576:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
