r"""Generate the two overview figures for the v5 paper, in conference style.

Figure 1 (Introduction): motivating example, standard protocol and its two
failure modes. Figure 2 (method): architecture of the audit protocol, with
score computation, prediction sets, two reporting paths, inference and output.

Every number is copied from already-verified artifacts:
  reports/conformal_seeds.json (0.8281, 5/5 seeds),
  reports/conformal_baseline.json (i.i.d. 0.896 to 0.909),
  reports/reliability_tradeoff.md (0.8974, 4.25 of 5, 0.5336 vs 0.8596).
No experiment is run here. Output is vector PDF with embedded TrueType fonts.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
PREVIEWS = ROOT / "reports"

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "font.family": "serif",
    "font.size": 7.5,
    "mathtext.fontset": "cm",
})

INK = "#222222"
EDGE = "#333333"
MUTED = "#666666"
NAIVE = "#9c2f2f"
AUDIT = "#1f4e79"
HAIR = "#999999"


def frame(ax, x, y, w, h, edge=EDGE, lw=0.6, face="#ffffff", dashed=False):
    ax.add_patch(Rectangle(
        (x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw,
        linestyle="--" if dashed else "-",
    ))


def txt(ax, x, y, s, size=7.0, color=INK, ha="center", va="center"):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va)


def arrow(ax, x1, y1, x2, y2, color=EDGE, lw=0.7, style="-|>"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=6.5,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0,
    ))


def rule(ax, x1, x2, y, color=HAIR, lw=0.5):
    ax.plot([x1, x2], [y, y], color=color, linewidth=lw)


# ---------------------------------------------------------------------------
# Figure 1: motivating example
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(7.0, 2.45))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

ax.plot([0.495, 0.495], [0.08, 0.93], color=HAIR, linewidth=0.5,
        linestyle=":")
txt(ax, 0.02, 0.945, "(a) Standard i.i.d. protocol", size=8.5, ha="left",
    va="top", color=INK)
txt(ax, 0.02, 0.875, "exchangeability assumed", size=6.8, ha="left",
    va="top", color=MUTED)

bw, bh, by = 0.125, 0.155, 0.585
for i, (title, sub) in enumerate([
    ("i.i.d. split", "$D_{cal},D_{test}$ same pool"),
    ("CP sets", "$s=1-\\hat p(y|x),\\ \\hat q$"),
    ("marginal cov", "$\\mathrm{cov}=0.896$ to $0.909$"),
]):
    x = 0.025 + i * 0.148
    frame(ax, x, by, bw, bh)
    txt(ax, x + bw / 2, by + bh - 0.038, title, size=7.3)
    txt(ax, x + bw / 2, by + 0.045, sub, size=6.3, color=MUTED)
    if i < 2:
        arrow(ax, x + bw + 0.002, by + bh / 2, x + 0.146, by + bh / 2)

txt(ax, 0.24, 0.505, "all six settings land within $0.004$ of the $0.90$ target",
    size=6.9, color=MUTED)
arrow(ax, 0.24, 0.575, 0.24, 0.525)

frame(ax, 0.085, 0.375, 0.31, 0.115, edge=NAIVE, lw=0.7)
txt(ax, 0.24, 0.433, "read as a reliability claim", size=7.3, color=NAIVE)

txt(ax, 0.24, 0.285,
    "$\\Pr\\{Y\\in C(X)\\}\\geq 1-\\alpha$ holds under exchangeability",
    size=6.8, color=INK)
txt(ax, 0.24, 0.195, "but says nothing about set informativeness",
    size=6.8, color=MUTED)
rule(ax, 0.03, 0.45, 0.13, color=HAIR)
txt(ax, 0.24, 0.095,
    "a system returning $C(x)=\\mathcal{Y}$ has $\\mathrm{cov}=1$",
    size=6.9, color=NAIVE)

txt(ax, 0.525, 0.945, "(b) Two failure modes", size=8.5, ha="left",
    va="top", color=INK)

txt(ax, 0.525, 0.845, "F1  Question-level shift", size=7.6, ha="left",
    color=NAIVE)
txt(ax, 0.525, 0.765,
    "$D_{cal}^{src}\\rightarrow D_{test}^{UQ}$:  $\\mathrm{cov}=0.8281$ "
    "(5/5 seeds below target)", size=7.0, ha="left")
txt(ax, 0.525, 0.695,
    "standard split: paired $\\Delta\\mathrm{cov}=0.0000$",
    size=7.0, ha="left")
rule(ax, 0.525, 0.975, 0.635, color=HAIR)

txt(ax, 0.525, 0.565, "F2  Set informativeness", size=7.6, ha="left",
    color=NAIVE)
txt(ax, 0.525, 0.485,
    "zero-shot 7B:  $|C|=4.25$,  $\\mathrm{cov}=0.8974$ ranks first",
    size=7.0, ha="left")
txt(ax, 0.525, 0.415,
    "at $|C|\\leq 2$:  $\\mathrm{cov}_B=0.5336$ vs $0.8596$ (RoBERTa)",
    size=7.0, ha="left")
txt(ax, 0.525, 0.345,
    "all three shifted settings reverse; control does not (seed means)",
    size=7.0, ha="left", color=MUTED)
rule(ax, 0.525, 0.975, 0.285, color=HAIR)

txt(ax, 0.525, 0.195,
    "Neither is visible under i.i.d. calibration (Proposition 1).",
    size=7.0, ha="left", color=INK)
txt(ax, 0.525, 0.115,
    "The audit reports $\\mathrm{cov}$ jointly with efficiency and "
    "$\\mathrm{cov}_B$.", size=7.0, ha="left", color=AUDIT)

dest1 = OUT / "fig0_problem.pdf"
fig.savefig(dest1, format="pdf", dpi=300)
fig.savefig(PREVIEWS / "fig_overview_preview.png", format="png", dpi=190)
plt.close(fig)
print("wrote", dest1)

# ---------------------------------------------------------------------------
# Figure 2: architecture of the audit protocol
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(7.0, 3.05))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

cols = [(0.02, 0.205), (0.265, 0.205), (0.515, 0.225), (0.765, 0.215)]
for (x, w), label in zip(cols, ["Inputs", "Calibration and sets",
                                 "Reporting", "Inference and decision"]):
    txt(ax, x, 0.965, label, size=7.8, ha="left", va="top", color=INK)
    rule(ax, x, x + w, 0.925, color=EDGE, lw=0.6)

x1, w1 = cols[0]
for y, h, title, sub in [
    (0.68, 0.145, "Public corpora", "Beetle, SciEntsBank, MNLI"),
    (0.475, 0.145, "Official splits", "UA (seen), UQ, UD (unseen)"),
    (0.27, 0.145, "Saved probabilities", "$\\hat p(y|x)$, 5 seeds"),
]:
    frame(ax, x1, y, w1, h)
    txt(ax, x1 + w1 / 2, y + h - 0.040, title, size=7.1)
    txt(ax, x1 + w1 / 2, y + 0.042, sub, size=6.3, color=MUTED)
arrow(ax, x1 + w1 + 0.002, 0.342, cols[1][0] - 0.004, 0.342)

x2, w2 = cols[1]
for y, h, title, sub in [
    (0.68, 0.145, "Question-disjoint dev", "$D_{cal}$, 10% of source"),
    (0.475, 0.145, "Nonconformity scores", "LAC $1-\\hat p$ or APS"),
    (0.27, 0.145, "Quantile and sets",
     "$\\hat q$, $C(x)=\\{y:s\\leq\\hat q\\}$"),
]:
    frame(ax, x2, y, w2, h)
    txt(ax, x2 + w2 / 2, y + h - 0.040, title, size=7.1)
    txt(ax, x2 + w2 / 2, y + 0.042, sub, size=6.3, color=MUTED)
arrow(ax, x2 + w2 / 2, 0.68, x2 + w2 / 2, 0.625)
arrow(ax, x2 + w2 / 2, 0.475, x2 + w2 / 2, 0.420)

branch_x = x2 + w2 + 0.002
ax.plot([branch_x, 0.495], [0.342, 0.342], color=EDGE, linewidth=0.7)
arrow(ax, 0.495, 0.342, 0.495, 0.775, color=NAIVE)
arrow(ax, 0.495, 0.342, 0.495, 0.545, color=AUDIT)
arrow(ax, 0.497, 0.775, cols[2][0] - 0.004, 0.775, color=NAIVE)

x3, w3 = cols[2]
frame(ax, x3, 0.705, w3, 0.135, edge=NAIVE, lw=0.7)
txt(ax, x3 + w3 / 2, 0.795, "Marginal $\\mathrm{cov}$ only", size=7.1,
    color=NAIVE)
txt(ax, x3 + w3 / 2, 0.740, "reliability claim", size=6.6, color=NAIVE)
txt(ax, x3 + w3 + 0.012, 0.775, "Prop. 1", size=6.4, color=NAIVE, ha="left")

frame(ax, x3 - 0.012, 0.145, w3 + 0.024, 0.400, edge=HAIR, lw=0.6,
      face="#fafafa", dashed=True)
txt(ax, x3 + w3 / 2, 0.520, "Audit reporting vector", size=7.2,
    color=AUDIT)
for j, s in enumerate([
    "Efficiency: $|C|$, singleton, all-class",
    "Calibration: ECE, maxprob $-$ acc",
    "Class / question conditional cov",
    "$\\mathrm{cov}_B=\\max_t\\,\\mathrm{cov}(C_t)$, $|C_t|\\leq B$",
]):
    yy = 0.455 - j * 0.073
    frame(ax, x3, yy - 0.028, w3, 0.057, edge="#7a8fa3", lw=0.5)
    txt(ax, x3 + w3 / 2, yy, s, size=6.4, color=INK)

arrow(ax, x3 + w3 + 0.014, 0.342, cols[3][0] - 0.004, 0.342, color=AUDIT)

x4, w4 = cols[3]
for y, h, title, sub in [
    (0.475, 0.155, "Paired inference", "bootstrap, Holm, DEFF"),
    (0.245, 0.155, "Decision", "vector, frontier, verdict"),
]:
    frame(ax, x4, y, w4, h, edge=AUDIT, lw=0.7)
    txt(ax, x4 + w4 / 2, y + h - 0.043, title, size=7.1, color=AUDIT)
    txt(ax, x4 + w4 / 2, y + 0.045, sub, size=6.3, color=INK)
arrow(ax, x4 + w4 / 2, 0.475, x4 + w4 / 2, 0.405, color=AUDIT)

txt(ax, 0.02, 0.125,
    "Mechanism-scoped controls and oracle references delimit the tested",
    size=6.7, ha="left", color=MUTED)
txt(ax, 0.02, 0.080,
    "unlabelled post-hoc repairs; no universal impossibility bound is claimed.",
    size=6.7, ha="left", color=MUTED)
rule(ax, 0.02, 0.98, 0.045, color=HAIR)

dest2 = OUT / "fig2_framework.pdf"
fig.savefig(dest2, format="pdf", dpi=300)
fig.savefig(PREVIEWS / "fig_framework_preview.png", format="png", dpi=190)
plt.close(fig)
print("wrote", dest2)
