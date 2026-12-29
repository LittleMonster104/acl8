"""从项目内 models/ 本地目录加载各主干，验证前向反向与单步耗时。

用法：python3 code/probe_local_backbones.py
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(TMP)

import warnings

warnings.filterwarnings("ignore")


def check(path: pathlib.Path) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rec = {"name": path.name}
    try:
        tok = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSequenceClassification.from_pretrained(str(path), num_labels=5)
        rec["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
        rec["vocab"] = tok.vocab_size
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        model = model.to(dev)
        batch = tok(
            ["[Q] why does it happen? [R] friction opposes motion [A] rub them together"] * 8,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(dev)
        model(**batch, labels=torch.zeros(8, dtype=torch.long, device=dev)).loss.backward()
        model.zero_grad(set_to_none=True)
        t0 = time.time()
        for _ in range(3):
            out = model(**batch, labels=torch.zeros(8, dtype=torch.long, device=dev))
            out.loss.backward()
            model.zero_grad(set_to_none=True)
        rec.update(ok=True, step_s=round((time.time() - t0) / 3, 4), dev=dev)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:150]}"
    return rec


def main() -> int:
    root = WORK / "models"
    dirs = [d for d in sorted(root.glob("*")) if d.is_dir() and (d / "config.json").exists()]
    # 缓存里的 bert 也列上，方便对比
    b = pathlib.Path.home() / ".cache/huggingface/hub/models--bert-base-uncased/snapshots"
    snaps = [p for p in b.glob("*") if (p / "config.json").exists()] if b.exists() else []
    dirs += snaps[:1]

    print(f"{'model':42s} {'ok':3s} {'params':>7s} {'s/step':>7s} {'vocab':>7s}")
    print("-" * 72)
    usable = []
    for d in dirs:
        r = check(d)
        print(
            f"{r['name'][:42]:42s} {'YES' if r.get('ok') else 'no ':3s} "
            f"{r.get('params_m', '-'):>7} {r.get('step_s', '-'):>7} {r.get('vocab', '-'):>7}"
        )
        if r.get("ok"):
            usable.append({"path": str(d), "name": r["name"], "step_s": r["step_s"]})
        else:
            print(f"    ↳ {r['error']}")
    print("\n可用:", [u["name"] for u in usable])
    return 0


if __name__ == "__main__":
    sys.exit(main())
