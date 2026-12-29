"""探测本地可用的 LLM 基线候选（用于 zero/few-shot 对照）。

全本地约束下不能调用商业 API，因此基线只能用小型 instruct 模型。
本脚本只探测镜像上文件是否可得并给出体积，不下载权重。

用法：python3 code/probe_llm.py
"""

import json
import socket
import urllib.error
import urllib.request

socket.setdefaulttimeout(30)
BASE = "https://hf-mirror.com/{repo}/resolve/main/{path}"

CANDIDATES = [
    ("Qwen/Qwen2.5-1.5B-Instruct", ["config.json", "model.safetensors", "tokenizer.json"]),
    ("Qwen/Qwen2.5-0.5B-Instruct", ["config.json", "model.safetensors", "tokenizer.json"]),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", ["config.json", "model.safetensors", "tokenizer.json"]),
    ("google/flan-t5-base", ["config.json", "model.safetensors", "spiece.model"]),
]


def head_size(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as r:
        size = int(r.headers.get("Content-Length") or 0)
        return size, r.headers.get("Content-Type", "")


def main() -> int:
    for repo, files in CANDIDATES:
        print(f"\n== {repo}")
        ok = True
        for f in files:
            url = BASE.format(repo=repo, path=f)
            try:
                size, _ = head_size(url)
                print(f"  ok   {f:22s} {size / 1048576:9.1f} MB")
            except urllib.error.HTTPError as e:
                ok = False
                print(f"  {e.code}  {f:22s} 不可得")
            except Exception as e:
                ok = False
                print(f"  FAIL {f:22s} {type(e).__name__}")
        print(f"  → {'可用' if ok else '不完整'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
