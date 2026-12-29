"""手写 LoRA（无 peft 依赖）：训练与评估共用，保证注入方式完全一致。

只用 forward hook 在 q_proj / v_proj 输出上加 B@A@x；基座参数全部冻结，
A/B 为 fp32 可训练参数，计算时 cast 回基座 dtype。适配器只存小 .pt，
不调用 HF save_pretrained（本机沙箱拦截其临时文件删除）。
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def _layer_idx(name: str) -> int:
    # model.layers.7.self_attn.q_proj
    return int(name.split(".")[2])


class LoRAAdapter(nn.Module):
    def __init__(self, model: nn.Module, rank: int = 8, alpha: float = 16.0,
                 layers: list[int] | None = None, targets: tuple[str, ...] = ("q_proj", "v_proj")):
        super().__init__()
        self.rank, self.alpha = rank, alpha
        self.scale = alpha / rank
        self.layers = sorted(layers) if layers is not None else None
        self.targets = targets
        self.handles: list = []
        self.specs: list[tuple[str, int, int]] = []
        for name, mod in model.named_modules():
            if not any(name.endswith("." + t) for t in targets):
                continue
            idx = _layer_idx(name)
            if self.layers is not None and idx not in self.layers:
                continue
            in_f, out_f = mod.in_features, mod.out_features
            key = name.replace(".", "_")
            A = nn.Parameter(torch.empty(rank, in_f))
            B = nn.Parameter(torch.empty(out_f, rank))
            nn.init.kaiming_uniform_(A, a=5 ** 0.5)
            nn.init.zeros_(B)
            setattr(self, "A_" + key, A)
            setattr(self, "B_" + key, B)
            self.specs.append((name, in_f, out_f))
            self.handles.append(mod.register_forward_hook(self._hook(A, B)))
        if not self.specs:
            raise RuntimeError("没有找到可注入的 q_proj/v_proj，检查 transformers 版本")

    def _hook(self, A: nn.Parameter, B: nn.Parameter):
        def hook(mod, inp, out):
            x = inp[0]
            delta = (x.float() @ A.T @ B.T) * self.scale
            return out + delta.to(out.dtype)
        return hook

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def meta(self) -> dict:
        return {"rank": self.rank, "alpha": self.alpha,
                "layers": self.layers, "targets": list(self.targets),
                "n_injected": len(self.specs)}

    def save(self, path: Path) -> None:
        if not path.parent.is_dir():
            path.parent.mkdir(parents=True)
        blob = {"meta": self.meta(),
                "state": {k: v.detach().cpu() for k, v in self.state_dict().items()}}
        torch.save(blob, str(path))

    @classmethod
    def load(cls, model: nn.Module, path: Path, device: str) -> "LoRAAdapter":
        blob = torch.load(str(path), map_location="cpu", weights_only=False)
        m = blob["meta"]
        ad = cls(model, rank=m["rank"], alpha=m["alpha"],
                 layers=m["layers"], targets=tuple(m["targets"]))
        ad.load_state_dict(blob["state"])
        return ad.to(device)
