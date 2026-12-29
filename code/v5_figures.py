r"""Generate Figure 1 for the v5 paper from already-verified report data.

No experiment is run here: every coordinate is read from reports/*.json or
transcribed from reports/reliability_tradeoff.md with the source noted inline.

Output: paper/figures/fig1_reliability.pdf (vector, embedded TrueType fonts).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
})

seeds = json.loads((REPORTS / "conformal_seeds.json").read_text(encoding="utf-8"))
w3 = json.loads((REPORTS / "w3_scales.json").read_text(encoding="utf-8"))

# (setting, system, marginal coverage, budgeted coverage, mean |C|)
# source: reports/reliability_tradeoff.md, table "W3 补充诊断"
TRADEOFF = [
    ("Beetle / UA", "RoB-base", 0.9062, 0.9162, 1.8515),
    ("Beetle / UA", "Qwen-1.5B", 0.8884, 0.6264, 3.5467),
    ("Beetle / UA", "Qwen-7B", 0.8929, 0.5740, 4.0478),
    ("Beetle / UQ", "RoB-base", 0.8869, 0.8596, 2.1324),
    ("Beetle / UQ", "Qwen-1.5B", 0.8962, 0.5763, 3.5690),
    ("Beetle / UQ", "Qwen-7B", 0.8974, 0.5336, 4.2515),
    ("SciEntsBank / UQ", "RoB-base", 0.8850, 0.7749, 2.6767),
    ("SciEntsBank / UQ", "Qwen-1.5B", 0.9250, 0.4911, 4.5771),
    ("SciEntsBank / UQ", "Qwen-7B", 0.8881, 0.6153, 3.8145),
]

COLORS = {"base": "#2166ac", "large-MNLI": "#b2182b",
          "RoB-base": "#2166ac", "Qwen-1.5B": "#7fbf7b", "Qwen-7B": "#e08214"}

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), gridspec_kw={"wspace": 0.32})

# ---- Panel (a): coverage under question-level shift -----------------------
ax = axes[0]
settings = ["beetle/ua", "beetle/uq"]
xlabels = ["Beetle / UA\nseen questions", "Beetle / UQ\nunseen questions"]
x = np.arange(len(settings))
w = 0.32
for i, (sysname, label, off, col) in enumerate([
    ("base", "RoBERTa-base", -w / 2, "#2166ac"),
    ("large-mnli", "large-MNLI", w / 2, "#b2182b"),
]):
    means, sds = [], []
    for s in settings:
        d = seeds["summary"][f"{s}/{sysname}"]["coverage"]
        means.append(d["mean"])
        sds.append(d["sd"])
    ax.bar(x + off, means, w, yerr=sds, capsize=3,
           color=col, alpha=0.92, label=label,
           error_kw={"elinewidth": 0.8})
ax.axhline(0.90, color="#444444", linestyle="--", linewidth=0.9)
ax.text(1.46, 0.936, "dashed = target 0.90", fontsize=7,
        color="#444444", ha="right")
ax.set_xticks(x)
ax.set_xticklabels(xlabels)
ax.set_ylim(0.79, 0.945)
ax.set_ylabel("Marginal coverage ($\\alpha=0.10$)")
ax.set_title("(a) Paired reliability difference appears under shift", loc="left")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
ax.grid(axis="y", linewidth=0.3, alpha=0.4)
ax.set_axisbelow(True)

# ---- Panel (b): marginal vs budgeted coverage ----------------------------
ax = axes[1]
groups = ["Beetle / UA", "Beetle / UQ", "SciEntsBank / UQ"]
systems = ["RoB-base", "Qwen-1.5B", "Qwen-7B"]
gx = np.arange(len(groups))
bw = 0.13
for j, sysname in enumerate(systems):
    rows = [r for r in TRADEOFF if r[1] == sysname]
    marg = [r[2] for r in rows]
    budg = [r[3] for r in rows]
    pos = gx + (j - 1) * 0.30
    ax.bar(pos - bw / 2, marg, bw, color=COLORS[sysname], alpha=0.95)
    ax.bar(pos + bw / 2, budg, bw, color=COLORS[sysname], alpha=0.35,
           hatch="///", edgecolor="white", linewidth=0.4)
    for k, r in enumerate(rows):
        if r[2] > 0.92 or (groups[k] == "Beetle / UQ" and sysname == "Qwen-7B"):
            ax.annotate(f"{r[2]:.3f}", (pos[k] - bw / 2, r[2]),
                        textcoords="offset points", xytext=(0, 2),
                        ha="center", fontsize=6.2, color="#333333")
ax.axhline(0.90, color="#444444", linestyle="--", linewidth=0.9)
ax.set_xticks(gx)
ax.set_xticklabels(["Beetle / UA", "Beetle / UQ", "SciEntsBank / UQ"])
ax.set_ylim(0.45, 0.98)
ax.set_ylabel("Coverage")
ax.set_title("(b) Solid = marginal, hatched = at $|C|\\leq 2$", loc="left")
ax.grid(axis="y", linewidth=0.3, alpha=0.4)
ax.set_axisbelow(True)
handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[s], alpha=0.95, label=s)
    for s in systems
]
handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white",
                             edgecolor="#888888", hatch="///",
                             label="budgeted coverage"))
ax.legend(handles=handles, frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, -0.20), ncol=2,
          handlelength=1.1, columnspacing=0.8)

fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.34)
dest = OUT / "fig1_reliability.pdf"
fig.savefig(dest, format="pdf", dpi=300)
preview = REPORTS / "fig1_preview.png"
preview.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(preview, format="png", dpi=160)
print(f"wrote {dest} and preview {preview}")
