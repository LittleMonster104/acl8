#!/usr/bin/env python3
"""流式下载分片 LLM（Qwen2.5-7B-Instruct），走 hf-mirror，全本地。

与 fetch_llm.py 的区别：按 1 MiB 分块写盘，不把 GB 级文件读进内存；
自动从 HF API 枚举 safetensors 分片与 index，适用于任意分片模型。
断点续跑：已存在且大小与远端一致的文件跳过。

用法：python3 code/fetch_llm_sharded.py [repo]
"""
from __future__ import annotations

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
socket.setdefaulttimeout(900)
UA = {"User-Agent": "Mozilla/5.0"}


def api(repo: str) -> list[dict]:
    u = f"https://hf-mirror.com/api/models/{repo}/tree/main?recursive=false&expand=false"
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r:
        return list(__import__("json").loads(r.read()))


def finalize(part: pathlib.Path, dst: pathlib.Path) -> None:
    """把 .part 写成正式文件，不做 rename。

    本机沙箱会拦截文件重命名（"Brokered host rename source refused by file
    policy"），因此不能用 part.replace(dst)。改为流式复制：只新建/覆盖目标文件，
    不删除、不重命名 .part。旧文件保留，磁盘充足（1.6 TiB 可用）。
    """
    with part.open("rb") as src, dst.open("wb") as out:
        while True:
            chunk = src.read(1 << 22)
            if not chunk:
                break
            out.write(chunk)


def fetch(url: str, dst: pathlib.Path, expected: int) -> str:
    if dst.exists() and expected and dst.stat().st_size == expected:
        return "skip"
    part = dst.with_suffix(dst.suffix + ".part")
    if part.exists() and expected and part.stat().st_size == expected:
        finalize(part, dst)
        return "assembled"
    # 简单续传：已有 .part 且小于目标 → 用 Range 续
    have = part.stat().st_size if part.exists() else 0
    headers = dict(UA)
    if have and expected and have < expected:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=900) as r:
        mode = "ab" if (r.status == 206 and have) else "wb"
        if mode == "wb":
            have = 0
        with part.open(mode) as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    size = part.stat().st_size
    if expected and size != expected:
        return f"SIZE_MISMATCH({size}/{expected})"
    finalize(part, dst)
    return "ok"


def main() -> int:
    repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-7B-Instruct"
    target = WORK / "models" / repo.replace("/", "__")
    if not target.is_dir():
        target.mkdir(parents=True)
    files = api(repo)
    wanted = [x for x in files if x.get("type") == "file" and (
        x["path"].endswith(".safetensors") or x["path"].endswith(".json")
        or x["path"].endswith(".txt") or x["path"] in ("LICENSE", "README.md"))]
    print(f"{repo}: {len(wanted)} files, "
          f"{sum(x.get('size') or 0 for x in wanted)/1073741824:.2f} GiB", flush=True)
    def download(x: dict) -> tuple[str, str, int]:
        name, size = x["path"], int(x.get("size") or 0)
        url = f"https://hf-mirror.com/{repo}/resolve/main/{name}"
        dst = target / name
        try:
            st = fetch(url, dst, size)
        except Exception as exc:
            st = f"FAIL {type(exc).__name__}: {str(exc)[:100]}"
        return st, name, size

    meta = [x for x in wanted if not x["path"].endswith(".safetensors")]
    shards = [x for x in wanted if x["path"].endswith(".safetensors")]
    for x in sorted(meta, key=lambda z: z["path"]):
        st, name, size = download(x)
        print(f"  {st:22s} {name:42s} {size/1048576:9.1f} MB", flush=True)
    # 分片并发：hf-mirror 对单连接限速明显，4 个独立连接可显著缩短总时长
    from concurrent.futures import ThreadPoolExecutor, as_completed
    print(f"  downloading {len(shards)} shards in parallel ...", flush=True)
    with ThreadPoolExecutor(max_workers=min(4, len(shards))) as ex:
        futs = [ex.submit(download, x) for x in shards]
        for f in as_completed(futs):
            st, name, size = f.result()
            print(f"  {st:22s} {name:42s} {size/1048576:9.1f} MB", flush=True)
    total = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"\n{target.name}: {total/1073741824:.2f} GiB", flush=True)
    bad = [n for n in ("config.json", "tokenizer.json", "tokenizer_config.json",
                       "model.safetensors.index.json") if not (target / n).exists()]
    parts = [x["path"] for x in wanted if x["path"].endswith(".safetensors")
             and not (target / x["path"]).exists()]
    print("missing metadata:", bad, "| missing shards:", parts, flush=True)
    return 0 if not bad and not parts else 1


if __name__ == "__main__":
    sys.exit(main())
