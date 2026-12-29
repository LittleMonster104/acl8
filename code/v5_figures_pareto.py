r"""Figure 4: reliability-accuracy Pareto front under two reporting criteria.

Panel (a) uses marginal coverage; its non-dominated set admits a zero-shot LLM
whose prediction sets are nearly the full label set. Panel (b) replaces
coverage with the fixed-budget criterion, and the frontier contains only the
compact fine-tuned encoder. Both panels use the nine points already published
in Table~\ref{tab:tradeoff} (reports/reliability_tradeoff.json, restricted to
the three settings that appear in the paper). No new number is computed from
raw predictions; the frontier is a reordering of the tabulated points.

Conference style: white ground, hairline rules, serif type, mathtext, two
accent colours at most. Output: paper/figures/fig3_pareto.pdf plus a PNG preview.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
COMPACT = "#1f4e79"   # fine-tuned encoder, compact sets
DEGENERATE = "#9c2f2f"  # zero-shot LLM, near-all-class sets
HAIR = "#999999"

SETTINGS = [
    ("beetle/test_ua", "Beetle UA", "o"),
    ("beetle/test_uq", "Beetle UQ", "s"),
    ("scientsbank/test_uq", "SciEntsBank UQ", "D"),
    ("scientsbank/test_ud", "SciEntsBank UD", "^"),
]
SYSTEMS = [
    ("roberta-base", "RoB-base", COMPACT),
    ("Qwen2.5-1.5B-Instruct", "1.5B", DEGENERATE),
    ("Qwen2.5-7B-Instruct", "7B", DEGENERATE),
]


def ud_points() -> dict:
    """Rows of the third shifted setting, read from the SciEntsBank/UD check."""
    p7 = ROOT / "reports" / "scientsbank_ud_llm.json"
    p1 = ROOT / "reports" / "scientsbank_ud_llm_1p5B.json"
    if not (p7.exists() and p1.exists()):
        return {}
    d7, d1 = json.loads(p7.read_text()), json.loads(p1.read_text())
    ps = d7["encoder_baseline_roberta_ud"]["per_seed"]
    em = d7["encoder_baseline_roberta_ud"]["mean"]
    out = {"roberta-base": {
        "macro_f1": sum(r["macro_f1"] for r in ps) / len(ps),
        "coverage": em["coverage"], "budget_cov": em["cov_b"],
        "set_size": em["set_size"]}}
    for d, name in [(d1, "Qwen2.5-1.5B-Instruct"), (d7, "Qwen2.5-7B-Instruct")]:
        m = d["zero_shot_llm"]
        out[name] = {"macro_f1": m["macro_f1"], "coverage": m["coverage"],
                     "budget_cov": m["cov_b"], "set_size": m["set_size"]}
    return out


def load_points() -> list[dict]:
    d = json.loads((ROOT / "reports" / "reliability_tradeoff.json").read_text())
    rows = d["rows"]
    ud = ud_points()
    pts = []
    for setting, setting_label, marker in SETTINGS:
        for system, system_label, color in SYSTEMS:
            key = f"{setting}|{system}"
            if key in rows:
                v = rows[key]
            elif setting == "scientsbank/test_ud" and system in ud:
                v = ud[system]
            else:
                raise KeyError(f"missing tabulated point: {key}")
            pts.append({
                "setting": setting_label, "marker": marker,
                "system": system_label, "color": color,
                "f1": v["macro_f1"], "cov": v["coverage"],
                "covB": v["budget_cov"], "size": v["set_size"],
                "key": key,
            })
    return pts


def frontier(pts: list[dict], ykey: str) -> list[dict]:
    """Non-dominated points when both F1 and the y metric are maximised."""
    ordered = sorted(pts, key=lambda p: (-p["f1"], -p[ykey]))
    out, best = [], float("-inf")
    for p in ordered:
        if p[ykey] > best:
            out.append(p)
            best = p[ykey]
    return out


def draw_panel(ax, pts, ykey, ylabel, title, target=None):
    for _, label, _ in SETTINGS:
        group = sorted([p for p in pts if p["setting"] == label],
                       key=lambda p: p["f1"])
        ax.plot([p["f1"] for p in group], [p[ykey] for p in group],
                color=HAIR, linewidth=0.45, linestyle=":", zorder=1)
    for p in pts:
        ax.scatter(p["f1"], p[ykey], s=25, marker=p["marker"],
                   facecolor=p["color"] if p["color"] == COMPACT else "white",
                   edgecolor=p["color"], linewidth=0.9, zorder=3)

    fr = frontier(pts, ykey)
    fx = [p["f1"] for p in fr]
    fy = [p[ykey] for p in fr]
    if len(fr) > 1:
        ax.step(sorted(fx, reverse=True),
                [p[ykey] for p in sorted(fr, key=lambda q: -q["f1"])],
                where="post", color=COMPACT, linewidth=1.0,
                linestyle="--", zorder=2)
        ax.plot(fx, fy, "o", color=COMPACT, markersize=3.2, zorder=4)
    else:
        ax.scatter(fx, fy, s=62, facecolor="none", edgecolor=COMPACT,
                   linewidth=1.0, linestyle="--", zorder=4)

    if target is not None:
        ax.axhline(target, color=MUTED, linewidth=0.6, linestyle="--", zorder=0)
        ax.text(0.985, 0.055, "target 0.90", transform=ax.transAxes,
                fontsize=6.4, color=MUTED, va="bottom", ha="right",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})

    ax.set_xlabel("macro-F1")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=8.0, color=INK, pad=4)
    ax.tick_params(axis="both", length=2.5, width=0.5, labelsize=6.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color(EDGE)
    ax.grid(False)
    return fr


def main() -> None:
    pts = load_points()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))

    fr_a = draw_panel(axes[0], pts, "cov",
                      "marginal coverage",
                      "(a) Frontier under the standard criterion",
                      target=0.90)
    fr_b = draw_panel(axes[1], pts, "covB",
                      r"budgeted coverage $\mathrm{cov}_B$",
                      "(b) Frontier at equal informativeness")

    # annotate the two systems that change their status
    key_a = "scientsbank/test_uq|Qwen2.5-1.5B-Instruct"
    a = next(p for p in pts if p["key"] == key_a)
    bbox = {"facecolor": "white", "edgecolor": "none", "pad": 0.6}
    axes[0].annotate("1.5B", (a["f1"], a["cov"]),
                     xytext=(9, -20), textcoords="offset points",
                     fontsize=6.2, color=DEGENERATE, ha="left", bbox=bbox)
    axes[1].annotate("1.5B", (a["f1"], a["covB"]),
                     xytext=(6, 7), textcoords="offset points",
                     fontsize=6.2, color=DEGENERATE, bbox=bbox)
    best = max(pts, key=lambda p: p["f1"])
    axes[1].annotate("RoB-base", (best["f1"], best["covB"]),
                     xytext=(-5, -12), textcoords="offset points",
                     fontsize=6.2, color=COMPACT, ha="right", bbox=bbox)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="none", markersize=4,
                   markerfacecolor=COMPACT, markeredgecolor=COMPACT,
                   label="fine-tuned encoder (compact sets)"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=4,
                   markerfacecolor="white", markeredgecolor=DEGENERATE,
                   label="zero-shot LLM (near-all-class sets)"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=3,
                   markerfacecolor="white", markeredgecolor=MUTED,
                   label="UA"),
        plt.Line2D([], [], marker="s", linestyle="none", markersize=3,
                   markerfacecolor="white", markeredgecolor=MUTED,
                   label="UQ"),
        plt.Line2D([], [], marker="D", linestyle="none", markersize=3,
                   markerfacecolor="white", markeredgecolor=MUTED,
                   label="SciEntsBank UQ"),
        plt.Line2D([], [], marker="^", linestyle="none", markersize=3,
                   markerfacecolor="white", markeredgecolor=MUTED,
                   label="SciEntsBank UD"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=6.2, handletextpad=0.35, columnspacing=1.0,
               bbox_to_anchor=(0.5, -0.03))

    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.28,
                        wspace=0.28)
    dest = OUT / "fig3_pareto.pdf"
    fig.savefig(dest, format="pdf", dpi=300)
    fig.savefig(PREVIEWS / "fig_pareto_preview.png", dpi=170)
    print(f"wrote {dest}")
    print("frontier (a):", [(p["setting"], p["system"]) for p in fr_a])
    print("frontier (b):", [(p["setting"], p["system"]) for p in fr_b])


if __name__ == "__main__":
    main()
