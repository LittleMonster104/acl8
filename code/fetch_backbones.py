"""把候选主干下载到项目内 models/，避开 ~/.cache 缓存机制的原子重命名失败。

缓存模式会先写 *.incomplete 再 rename，本机沙箱禁止删除这些中间文件，
导致 from_pretrained 直接下载时抛 PermissionError。snapshot_download 用
local_dir 直接落到目标目录，可绕开该问题。

用法：python3 code/fetch_backbones.py [repo ...]
"""

import os
import pathlib
import sys
import tempfile
import time

WORK = pathlib.Path(__file__).resolve().parent.parent
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir()
os.environ["TMPDIR"] = str(TMP)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
tempfile.tempdir = str(TMP)

import warnings

warnings.filterwarnings("ignore")

from huggingface_hub import snapshot_download

DEFAULT = ["roberta-base", "allenai/scibert_scivocab_uncased"]

PATTERNS = [
    "*.json",
    "*.txt",
    "*.model",
    "*.safetensors",
    "*.bin",
    "*.spm",
]
IGNORE = ["*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite", "*.gguf"]


def fetch(repo: str) -> None:
    target = WORK / "models" / repo.replace("/", "__")
    if target.exists() and any(target.glob("config.json")):
        size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
        print(f"SKIP  {repo:40s} 已存在 {size / 1048576:.0f} MB")
        return
    t0 = time.time()
    try:
        snapshot_download(
            repo,
            local_dir=str(target),
            allow_patterns=PATTERNS,
            ignore_patterns=IGNORE,
        )
        size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
        files = sorted(p.name for p in target.iterdir() if p.is_file())
        print(f"OK    {repo:40s} {size / 1048576:6.0f} MB  {time.time() - t0:5.0f}s  {files}")
    except Exception as exc:
        print(f"FAIL  {repo:40s} {type(exc).__name__}: {str(exc)[:140]}")


if __name__ == "__main__":
    repos = sys.argv[1:] or DEFAULT
    for r in repos:
        fetch(r)
