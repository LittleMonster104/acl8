#!/usr/bin/env python3
"""探查本机 7B 参数高效微调链路是否可行（W5 / 用户选项 B 的第一步）。

检查项
  1. Qwen2.5-7B-Instruct 的结构（层数、q_proj/v_proj 是否可注入）
  2. fp16 基座在 MPS 上的前向 + 反向是否可行、耗时与显存
  3. 冻结基座 + 末层 LoRA 旁路时，梯度是否只落在可训练参数上
  4. 输出 reports/lora_probe.json 供后续脚本判断技术路线

注意：不修改基座权重、不写临时文件到系统目录（沙箱会拦截）。
"""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")
WORK = pathlib.Path(__file__).resolve().parents[1]
T = WORK / ".tmp"
if not T.is_dir():
    T.mkdir()
os.environ["TMPDIR"] = str(T)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
tempfile.tempdir = str(T)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

P = WORK / "models" / "Qwen__Qwen2.5-7B-Instruct"
OUT = WORK / "reports" / "lora_probe.json"


def main() -> int:
    cfg = json.loads((P / "config.json").read_text())
    res: dict = {"model": str(P), "config": {
        k: cfg.get(k) for k in ["hidden_size", "num_hidden_layers",
                                "num_attention_heads", "num_key_value_heads",
                                "intermediate_size", "torch_dtype"]}}

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(P), dtype=torch.float16, low_cpu_mem_usage=True)
    res["load_cpu_seconds"] = round(time.time() - t0, 1)

    qn = [n for n, _ in model.named_modules() if n.endswith("q_proj")]
    vn = [n for n, _ in model.named_modules() if n.endswith("v_proj")]
    res["n_q_proj"], res["n_v_proj"] = len(qn), len(vn)
    res["q_proj_first"], res["q_proj_last"] = qn[:2], qn[-2:]

    t0 = time.time()
    model = model.to("mps")
    res["to_mps_seconds"] = round(time.time() - t0, 1)

    tok = AutoTokenizer.from_pretrained(str(P))
    tok.padding_side = "left"
    txt = tok.apply_chat_template(
        [{"role": "user", "content": "Classify this answer. Category:"}],
        tokenize=False, add_generation_prompt=True)
    enc = tok([txt, txt], return_tensors="pt", padding=True).to("mps")

    for q in model.parameters():
        q.requires_grad_(False)
    last_q = [m for n, m in model.named_modules() if n.endswith("q_proj")][-1]
    scale = torch.nn.Parameter(torch.ones(1, device="mps", dtype=torch.float16))
    handle = last_q.register_forward_hook(lambda mod, inp, out: out * scale)

    t0 = time.time()
    try:
        out = model(**enc, use_cache=False)
        loss = out.logits[:, -1, :].float().square().mean()
        loss.backward()
        res["fwd_bwd_seconds"] = round(time.time() - t0, 1)
        res["fwd_bwd_ok"] = True
        res["trainable_grad_ok"] = bool(scale.grad is not None and
                                        torch.isfinite(scale.grad).all())
        res["loss"] = round(float(loss), 3)
        res["mps_allocated_gb"] = round(
            torch.mps.current_allocated_memory() / 2 ** 30, 2)
    except Exception as exc:                      # noqa: BLE001
        res["fwd_bwd_ok"] = False
        res["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        handle.remove()

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    res["frozen_base_params"] = n_train   # 应等于 0（scale 不在 model.parameters 内）
    res["verdict"] = ("lora_feasible" if res.get("fwd_bwd_ok") and
                      res.get("trainable_grad_ok") else "not_feasible")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0 if res["verdict"] == "lora_feasible" else 1


if __name__ == "__main__":
    raise SystemExit(main())
