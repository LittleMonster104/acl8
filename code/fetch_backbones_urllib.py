"""用 urllib 直接从 hf-mirror 拉取主干权重，完全不经过 hf_hub 的缓存机制。

原因：hf_hub 在 ~/.cache/huggingface/hub/.../refs 下写 *.tmp 再 rename，
本机沙箱禁止删除任何文件，rename 后清理会抛 PermissionError。
而 urllib 直连 file-by-file 不需要中间文件，已用于下载 parquet 数据。

用法：python3 code/fetch_backbones_urllib.py [repo ...]
输出到 models/<owner__name>/
"""

import os
import pathlib
import socket
import sys
import tempfile
import urllib.request

WORK = pathlib.Path(__file__).resolve().parent.parent
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir()
os.environ["TMPDIR"] = str(TMP)
tempfile.tempdir = str(TMP)
socket.setdefaulttimeout(180)

BASE = "https://hf-mirror.com/{repo}/resolve/main/{path}"

FILES = {
    "roberta-base": [
        "config.json",
        "model.safetensors",
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ],
    "allenai/scibert_scivocab_uncased": [
        "config.json",
        "vocab.txt",
        "pytorch_model.bin",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ],
    "distilbert-base-uncased": [
        "config.json",
        "model.safetensors",
        "vocab.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ],
    "roberta-large": [
        "config.json",
        "model.safetensors",
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ],
    "roberta-large-mnli": [
        "config.json",
        "model.safetensors",
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ],
}


def fetch(repo: str) -> None:
    target = WORK / "models" / repo.replace("/", "__")
    if not target.is_dir():
        target.mkdir(parents=True)
    for name in FILES.get(repo, []):
        dst = target / name
        if dst.exists() and dst.stat().st_size > 0:
            print(f"  skip {name}")
            continue
        url = BASE.format(repo=repo, path=name)
        try:
            with urllib.request.urlopen(url) as resp, dst.open("wb") as fh:
                total = 0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    total += len(chunk)
            print(f"  ok   {name:28s} {total / 1024:8.1f} KB")
        except Exception as exc:
            print(f"  FAIL {name:28s} {type(exc).__name__}: {str(exc)[:90]}")


if __name__ == "__main__":
    repos = sys.argv[1:] or list(FILES)
    for r in repos:
        print(f"\n== {r}")
        fetch(r)
    print("\n完成，目录:")
    for d in sorted((WORK / "models").glob("*")):
        n = len(list(d.iterdir()))
        print(f"  {d.name:45s} {n} files")
