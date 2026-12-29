r"""v4 主表数字与表格的唯一生成入口（禁止手填数字）。

输入（全部为已落盘产物，队列跑完后执行）：
  reports/v4_main.jsonl        run_main_v4.py 的所有 run（含 UA/UQ/SciEntsBank/SciBERT）
  reports/p0_recheck.jsonl     P0 的 SciEntsBank UA CE / 分解监督 5 seeds
  reports/intermediate.jsonl   MNLI 中间微调 real / shuf 的 SRA 结果
  experiments/<name>/preds.npz 逐样本预测，用于答案级配对 bootstrap

输出：
  reports/tables/v4_main.tex       各设定 × 各系统的 5-seed 均值±sd（F1 / swap）
  reports/tables/v4_paired.tex     相对 base 的逐 seed 配对 ΔF1 与跨 seed 95% CI
  reports/tables/v4_noise.tex      每个配置的 seed 级 sd / 极差（噪声下限）
  reports/v4_numbers.json          写作时引用的唯一数字来源

统计口径见 PROTOCOL.md §5：答案级配对 bootstrap 与跨 seed t-CI 都必须给，
且差值小于基线 seed 级 sd 时不得表述为增益。

用法：
    python3 code/v4_numbers.py                 # 生成（容忍部分 run 未出齐）
    python3 code/v4_numbers.py --n-boot 2000  # 快速自检
    python3 code/sync_tables.py               # 随后同步到 paper/tables/
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eval.metrics import holm_adjust, paired_bootstrap_delta  # noqa: E402

REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
EXPS = ROOT / "experiments"

SYSTEM_ORDER = ["base", "large", "large-mnli", "scibert"]
SETTINGS = [
    ("beetle", "test_ua", "Beetle / UA"),
    ("beetle", "test_uq", "Beetle / UQ"),
    ("scientsbank", "test_ua", "SciEntsBank / UA"),
    ("scientsbank", "test_uq", "SciEntsBank / UQ"),
    ("scientsbank", "test_ud", "SciEntsBank / UD"),
]
SEEDS = list(range(5))


def load_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[r["name"]] = r                 # 同名取最后一条（--force 重跑）
    return out


def summarize(vals) -> dict:
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return {"n": 0}
    return {
        "n": int(len(v)),
        "mean": round(float(v.mean()), 4),
        "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
        "min": round(float(v.min()), 4),
        "max": round(float(v.max()), 4),
        "range": round(float(v.max() - v.min()), 4),
        "per_seed": [round(float(x), 4) for x in v],
    }


def t_ci(vals: np.ndarray) -> list[float]:
    n = len(vals)
    if n < 2:
        return [float("nan"), float("nan")]
    try:
        from scipy.stats import t as tdist
        crit = float(tdist.ppf(0.975, n - 1))
    except Exception:
        crit = 1.96
    se = float(vals.std(ddof=1)) / math.sqrt(n)
    m = float(vals.mean())
    return [round(m - crit * se, 4), round(m + crit * se, 4)]


def run_name(corpus: str, split: str, system: str, seed: int) -> str:
    short = {"test_ua": "ua", "test_uq": "uq", "test_ud": "ud"}[split]
    return f"v4-{corpus}-{short}-{system}-s{seed}"


def preds_for(name: str, runs: dict[str, dict]) -> tuple[np.ndarray, np.ndarray] | None:
    if name not in runs:
        return None
    p = EXPS / name / "preds.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return d["y_true"], d["pred"]


def paired_vs_base(corpus: str, split: str, system: str, runs: dict[str, dict],
                   n_boot: int) -> dict | None:
    """同一 seed 下 system − base 的配对 ΔF1；同时给答案级与跨 seed 两层区间。"""
    deltas, boot_cis, pvals, n_paired = [], [], [], 0
    for s in SEEDS:
        a, b = run_name(corpus, split, "base", s), run_name(corpus, split, system, s)
        pa, pb = preds_for(a, runs), preds_for(b, runs)
        if pa is None or pb is None or not np.array_equal(pa[0], pb[0]):
            continue
        r = paired_bootstrap_delta(pa[0], pa[1], pb[1],
                                   metric="macro_f1_5", n_boot=n_boot, seed=s)
        deltas.append(r["delta"])
        boot_cis.append(r["ci95"])
        pvals.append(r["p_boot"])
        n_paired += 1
    # 单 seed / 双 seed 的答案级 bootstrap p 只是"这一个模型在这一批答案上"的
    # 显著性，不能当成系统级结论；PROTOCOL.md §5 要求至少 3 个配对 seed 才进
    # Holm 校正与配对表，否则会把未跑完的中间状态误写成显著结果。
    if n_paired < 3:
        return None
    d = np.asarray(deltas, dtype=float)
    return {
        "system": system, "corpus": corpus, "split": split,
        "n_paired": n_paired,
        "mean_delta": round(float(d.mean()), 4),
        "sd_delta": round(float(d.std(ddof=1)), 4) if len(d) > 1 else None,
        "ci95_seed_t": t_ci(d),
        "positive_seeds": int((d > 0).sum()),
        "per_seed_delta": [round(float(x), 4) for x in d],
        "answer_level_ci": boot_cis,
        "p_boot_median": round(float(np.median(pvals)), 4),
    }


def collect(runs: dict[str, dict], n_boot: int) -> dict:
    out: dict = {"settings": {}, "paired": [], "holm": [], "noise": {}}
    for corpus, split, label in SETTINGS:
        systems = {}
        for sysname in SYSTEM_ORDER + ["mnli-real", "mnli-shuf"]:
            rows = [runs.get(run_name(corpus, split, sysname, s)) for s in SEEDS]
            rows = [r for r in rows if r]
            systems[sysname] = {
                "f1": summarize([r.get("macro_f1_5") for r in rows]),
                "swap": summarize([r.get("inc_con_swap_rate") for r in rows]),
                "dev": summarize([r.get("dev_macro_f1_5") for r in rows]),
            }
        # SciEntsBank/UA 的 CE 基线来自 P0（同口径 max_len=144/6epoch/MPS）
        if (corpus, split) == ("scientsbank", "test_ua") and not systems["base"]["f1"]["n"]:
            p0 = load_jsonl(REPORTS / "p0_recheck.jsonl")
            ce = [p0[f"p0-sb-ua-ce-s{s}"] for s in SEEDS
                  if f"p0-sb-ua-ce-s{s}" in p0]
            systems["base"]["f1"] = summarize([r.get("macro_f1_5") for r in ce])
            systems["base"]["swap"] = summarize([r.get("inc_con_swap_rate") for r in ce])
            systems["base"]["dev"] = summarize([r.get("dev_macro_f1_5") for r in ce])
            systems["base"]["source"] = "p0_recheck.jsonl"
        out["settings"][label] = systems

        base_sd = systems["base"]["f1"].get("sd")
        for sysname in ["large", "large-mnli", "scibert"]:
            if sysname == "base" or not systems[sysname]["f1"]["n"]:
                continue
            pr = paired_vs_base(corpus, split, sysname, runs, n_boot)
            if pr:
                pr["noise_sd"] = base_sd
                pr["exceeds_noise"] = (abs(pr["mean_delta"]) > base_sd
                                       if base_sd else None)
                out["paired"].append(pr)

    ps = [p["p_boot_median"] for p in out["paired"]]
    adj = holm_adjust(ps)
    for p, a in zip(out["paired"], adj):
        p["p_holm"] = a
        # 三重判据：跨 seed t-CI 下界 > 0、差值超过基线 seed 级噪声、
        # Holm 校正后答案级配对 bootstrap 显著。三者缺一不得写成"增益"。
        lo = p["ci95_seed_t"][0]
        p["significant"] = bool(
            not math.isnan(lo) and lo > 0
            and abs(p["mean_delta"]) > (p.get("noise_sd") or 0.0)
            and a < 0.05
        )
    out["holm"] = {f"{p['corpus']}/{p['split']}/{p['system']}": p["p_holm"]
                   for p in out["paired"]}

    for label, systems in out["settings"].items():
        for sysname, vals in systems.items():
            if isinstance(vals, dict) and vals.get("f1", {}).get("n"):
                out["noise"][f"{label}|{sysname}"] = vals["f1"]
    return out


def render_main(data: dict) -> str:
    lines = [
        "% generated by code/v4_numbers.py -- DO NOT EDIT",
        "\\begin{table*}[t]", "  \\centering", "  \\small",
        "  \\begin{tabular}{ll" + "c" * len(SYSTEM_ORDER) + "}",
        "  \\toprule",
        "  Setting & System & " + " & ".join(SYSTEM_ORDER) + " \\\\",
        "  \\midrule",
    ]
    for _, _, label in SETTINGS:
        systems = data["settings"][label]
        for metric, name in [("f1", "macro-F1"), ("swap", "inc/con swap")]:
            cells = []
            for s in SYSTEM_ORDER:
                st = systems[s][metric]
                if not st.get("n"):
                    cells.append("--")
                elif st["n"] == 1:
                    cells.append(f"{st['mean']:.3f}\\textsuperscript{{\\dag}}")
                else:
                    # 少于 5 seeds 的格子必须标记，避免"five-seed"的暗示失真
                    mark = "\\textsuperscript{\\dag}" if st["n"] < 5 else ""
                    cells.append(f"{st['mean']:.3f}$\\pm${st['sd']:.3f}{mark}")
            lines.append(f"  {label} & {name} & " + " & ".join(cells) + " \\\\")
        lines.append("  \\midrule")
    if lines[-1] == "  \\midrule":
        lines.pop()
    lines += ["  \\bottomrule", "  \\end{tabular}",
              "  \\caption{Mean $\\pm$ sd over available seeds on the official "
              "splits. All systems share identical optimisation, input length "
              "and model selection; only the backbone differs. "
              "$^\\dag$ marks cells with fewer than five seeds (exact $n$ and "
              "per-seed values are in the appendix); single-seed cells show a "
              "point estimate only and are never used for claims.}",
              "  \\label{tab:v4-main}", "\\end{table*}", ""]
    return "\n".join(lines)


def render_paired(data: dict) -> str:
    lines = [
        "% generated by code/v4_numbers.py -- DO NOT EDIT",
        "\\begin{table}[t]", "  \\centering", "  \\small",
        "  \\begin{tabular}{llccc}", "  \\toprule",
        "  Setting & System & $\\Delta$F1 & 95\\% CI (across seeds) & "
        "$p_{\\mathrm{Holm}}$ \\\\", "  \\midrule",
    ]
    for p in data["paired"]:
        ci = p["ci95_seed_t"]
        cistr = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if not math.isnan(ci[0]) else "--"
        mark = "*" if p.get("significant") else ""
        lines.append(f"  {p['corpus']}/{p['split'][-2:]} & {p['system']} & "
                     f"{p['mean_delta']:+.3f}{mark} & {cistr} & {p.get('p_holm', 1):.3f} \\\\")
    lines += ["  \\bottomrule", "  \\end{tabular}",
              "  \\caption{Paired per-seed differences against the RoBERTa-base "
              "baseline (only configurations with $\\geq3$ paired seeds). CI is "
              "a $t$-interval over seeds; answer-level paired bootstrap CIs are "
              "reported in the appendix. $^*$ marks effects whose CI excludes "
              "zero, whose magnitude exceeds the baseline seed-level sd, and "
              "which survive Holm correction; all other differences are noise.}",
              "  \\label{tab:v4-paired}", "\\end{table}", ""]
    return "\n".join(lines)


def render_noise(data: dict) -> str:
    lines = [
        "% generated by code/v4_numbers.py -- DO NOT EDIT",
        "\\begin{table}[t]", "  \\centering", "  \\small",
        "  \\begin{tabular}{lcccc}", "  \\toprule",
        "  Configuration & $n$ & mean & sd & range \\\\", "  \\midrule",
    ]
    for k, v in data["noise"].items():
        if v.get("n", 0) < 2:
            continue
        lines.append(f"  \\texttt{{{k}}} & {v['n']} & {v['mean']:.3f} & "
                     f"{v['sd']:.3f} & {v['range']:.3f} \\\\")
    lines += ["  \\bottomrule", "  \\end{tabular}",
              "  \\caption{Seed-level variability of 5-way macro-F1. "
              "The baseline sd is the noise floor used for all comparisons.}",
              "  \\label{tab:v4-noise}", "\\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    runs = load_jsonl(REPORTS / "v4_main.jsonl")
    inter = load_jsonl(REPORTS / "intermediate.jsonl")
    # 中间微调 run 的名字与 v4 不同，映射成统一 system 名以便进主表
    for name, r in inter.items():
        split = r.get("split", "test_ua")
        corpus = r.get("corpus", "beetle")
        short = {"test_ua": "ua", "test_uq": "uq"}[split]
        seed = r.get("seed")
        variant = "mnli-real" if r.get("variant") == "real" else "mnli-shuf"
        runs[run_name(corpus, split, variant, seed)] = r

    data = collect(runs, args.n_boot)
    if not TABLES.is_dir():
        TABLES.mkdir(parents=True)
    (TABLES / "v4_main.tex").write_text(render_main(data), encoding="utf-8")
    (TABLES / "v4_paired.tex").write_text(render_paired(data), encoding="utf-8")
    (TABLES / "v4_noise.tex").write_text(render_noise(data), encoding="utf-8")
    (REPORTS / "v4_numbers.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    n = sum(1 for _, _, label in SETTINGS
            for s in SYSTEM_ORDER if data["settings"][label][s]["f1"].get("n"))
    print(f"runs={len(runs)} filled_cells={n}/{len(SETTINGS) * len(SYSTEM_ORDER)} "
          f"paired={len(data['paired'])} -> reports/tables/v4_*.tex, "
          f"reports/v4_numbers.json")


if __name__ == "__main__":
    main()
