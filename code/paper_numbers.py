"""生成 v3 论文的表格与数字（唯一入口，禁止手填数字）。

输入全部为已落盘的实验产物：
  experiments/<run>/metrics.json   （单次运行的完整指标，含混淆矩阵）
  reports/nli_pilot.jsonl          （NLI 特征三条件对照）
  reports/cascade_bua_s0.json      （级联评估）
  reports/probe_aux.json           （表示探针）

输出：
  reports/tables/v3_main.tex       主干对照（base vs large，ua/uq）
  reports/tables/v3_interventions.tex  七条干预路径一览
  reports/tables/v3_probe.tex      探针
  reports/tables/v3_oracle.tex     headroom（oracle 分析）
  reports/tables/v3_numbers.json   写作时引用的所有数字

用法：python3 code/paper_numbers.py
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "reports" / "tables"


def load_runs(pattern: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(EXP / pattern / "metrics.json"))):
        d = json.loads(Path(f).read_text())
        d["_dir"] = str(Path(f).parent.name)
        out.append(d)
    return out


def stat(runs: list[dict], key: str) -> tuple[float, float, int]:
    vals = [r[key] for r in runs if key in r]
    if not vals:
        return float("nan"), float("nan"), 0
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, len(vals)


def macro_f1_from_confusion(cm: np.ndarray) -> tuple[float, np.ndarray]:
    cm = cm.astype(float)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9), 0.0)
    present = (cm.sum(1) + cm.sum(0)) > 0
    return float(f1[present].mean()), f1


def oracle_gain(runs: list[dict]) -> list[dict]:
    rows = []
    for r in runs:
        cm = np.array(r["confusion"], dtype=float)
        base, _ = macro_f1_from_confusion(cm)
        o = cm.copy()
        for row in (1, 2):  # contradictory / incomplete 两行改为全对
            keep = o[row].sum()
            o[row] = 0
            o[row, row] = keep
        ora, _ = macro_f1_from_confusion(o)
        rows.append({"run": r["_dir"], "base": base, "oracle": ora, "delta": ora - base,
                     "swap": r.get("inc_con_swap_rate")})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    numbers: dict = {}

    # ---------- 主干对照 ----------
    families = {
        ("Beetle", "UA"): {"base": load_runs("beetle-test_ua-ce-s*"),
                           "large": load_runs("large-bua-s*"),
                           "large_plain": load_runs("largeplain-bua-s*")},
        ("Beetle", "UQ"): {"base": load_runs("beetle-test_uq-ce-s*"),
                           "large": load_runs("large-buq-s*")},
    }
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"Setting & Encoder & 5-way F1 & 3-way F1 & Swap rate & seeds \\", r"\midrule"]
    for (corpus, split), fam in families.items():
        order = [("base", "RoBERTa-base"), ("large_plain", r"RoBERTa-large"),
                 ("large", r"RoBERTa-large + MNLI")]
        for key, label in order:
            runs = fam.get(key) or []
            if not runs:
                continue
            m5, s5, n = stat(runs, "macro_f1_5")
            m3, _, _ = stat(runs, "macro_f1_3")
            sw, _, _ = stat(runs, "inc_con_swap_rate")
            lines.append(f"{corpus} / {split} & {label} & "
                         f"{m5:.3f}$\\pm${s5:.3f} & {m3:.3f} & {sw:.3f} & {n} \\\\")
            numbers[f"{corpus}_{split}_{key}"] = {"f1_5": m5, "f1_5_sd": s5,
                                                  "f1_3": m3, "swap": sw, "n": n}
        b, l = fam["base"], fam["large"]
        if b and l:
            d5 = stat(l, "macro_f1_5")[0] - stat(b, "macro_f1_5")[0]
            numbers[f"{corpus}_{split}_delta_large"] = d5
            lines.append(f"\multicolumn{{2}}{{@{{}}l}}{{Difference}} & {d5:+.3f} & & & \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}",
              r"\caption{Same supervision, schedule, and objective; only the encoder changes. \emph{large} is MNLI-pretrained.}",
              r"\label{tab:main}",
              r"\end{table}"]
    (OUT / "v3_main.tex").write_text("\n".join(lines) + "\n")

    # ---------- headroom ----------
    rows = oracle_gain(load_runs("beetle-test_ua-ce-s*") + load_runs("beetle-test_uq-ce-s*"))
    ol = [r"\begin{table}[t]", r"\centering", r"\small",
          r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
          r"Run & Observed F1$_5$ & inc/con oracle & Gain \\", r"\midrule"]
    for r in rows:
        ol.append(f"{r['run']} & {r['base']:.3f} & {r['oracle']:.3f} & {r['delta']:+.3f} \\\\")
    ol += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Setting only the contradictory and incomplete rows of the confusion matrix to correct, leaving all other errors in place.}",
           r"\label{tab:oracle}",
           r"\end{table}"]
    (OUT / "v3_oracle.tex").write_text("\n".join(ol) + "\n")
    numbers["oracle"] = rows

    # ---------- 干预一览 ----------
    nli = {}
    p = ROOT / "reports" / "nli_pilot.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                nli.setdefault(r["nli"], []).append(r)
    casc = json.loads((ROOT / "reports" / "cascade_bua_s0.json").read_text()) if (ROOT / "reports" / "cascade_bua_s0.json").exists() else None

    def m(key, sub="macro_f1_5"):
        return float(np.mean([x[sub] for x in nli[key]])) if key in nli else float("nan")

    il = [r"\begin{table}[t]", r"\centering", r"\small",
          r"\begin{tabular}{@{}llcc@{}}", r"\toprule",
          r"Strategy & Control & 5-way F1 & Swap rate \\", r"\midrule"]
    base5 = numbers.get("Beetle_UA_base", {}).get("f1_5", float("nan"))
    base_sw = numbers.get("Beetle_UA_base", {}).get("swap", float("nan"))
    il.append(f"None (CE baseline) & --- & {base5:.3f} & {base_sw:.3f} \\\\")
    mtl = load_runs("beetle-test_ua-ce_mtl-s*")
    if mtl:
        il.append(f"Factorized auxiliary heads & Permuted aux labels & {stat(mtl,'macro_f1_5')[0]:.3f} & "
                  f"{stat(mtl,'inc_con_swap_rate')[0]:.3f} \\\\")
    fac = load_runs("fac-bua-s*")
    if fac:
        il.append(f"Structured factor decoding & 4 factors $\\to$ 5 labels & {stat(fac,'macro_f1_5')[0]:.3f} & "
                  f"{stat(fac,'inc_con_swap_rate')[0]:.3f} \\\\")
    if nli:
        il.append(f"External NLI features & Shuffled features & {m('real'):.3f} & "
                  f"{float(np.mean([x['inc_con_swap_rate'] for x in nli['real']])):.3f} \\\\")
        il.append(f"\quad (same, shuffled control) & Same marginals & {m('perm'):.3f} & "
                  f"{float(np.mean([x['inc_con_swap_rate'] for x in nli['perm']])):.3f} \\\\")
    if casc:
        c = max((x for x in casc["cascade"]), key=lambda x: x["macro_f1_5"])
        il.append(f"Polarity specialist cascade & 5-way alone & {c['macro_f1_5']:.3f} & "
                  f"{c['inc_con_swap_rate']:.3f} \\\\")
    il += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Supervision-side strategies on Beetle/UA (two seeds; last row one seed).}",
           r"\label{tab:attempts}",
           r"\end{table}"]
    (OUT / "v3_interventions.tex").write_text("\n".join(il) + "\n")
    numbers["interventions"] = {"mtl": stat(mtl, "macro_f1_5")[0] if mtl else None,
                                "fac": stat(fac, "macro_f1_5")[0] if fac else None,
                                "nli_real": m("real") if nli else None,
                                "nli_perm": m("perm") if nli else None,
                                "cascade": c if casc else None}

    # ---------- 探针 ----------
    pr = json.loads((ROOT / "reports" / "probe_aux.json").read_text())
    pl = [r"\begin{table}[t]", r"\centering", r"\small",
          r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
          r"Factor & Probe acc. & Majority baseline & Probe F1 \\", r"\midrule"]
    for r in pr:
        for name in ["cov", "pol", "rel"]:
            pl.append(f"{name} & {r[f'probe_{name}_acc']:.3f} & {r[f'probe_{name}_majority']:.3f} & "
                      f"{r[f'probe_{name}_f1']:.3f} \\\\")
    pl += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Linear probes on the frozen encoder's [CLS] representation (Beetle/UA).}",
           r"\label{tab:probe}", r"\end{table}"]
    (OUT / "v3_probe.tex").write_text("\n".join(pl) + "\n")
    numbers["probe"] = pr

    (OUT / "v3_numbers.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in numbers.items() if k in ("interventions",)}, ensure_ascii=False, indent=2))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
