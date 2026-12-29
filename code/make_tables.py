"""把实验产物汇成论文表格（LaTeX + Markdown），禁止手填数字。

输入全部来自：
- experiments/20261107-tfidf-ladder/metrics.json   （S0 / S1 经典基线，5 个设定）
- reports/suite_main.jsonl                          （N1 / N2，多 seed）
- reports/suite_ablation.jsonl                      （A1 / A2 / A3）
- reports/suite_cpu_check.jsonl                     （CPU 确定性复核，若存在）

输出：
- reports/tables/main_table.tex / .md
- reports/tables/ablation_table.tex / .md
- reports/tables/all_numbers.json                  （写作时引用数字的唯一来源）

用法： python3 code/make_tables.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "tables"

SETTINGS = [
    ("beetle", "test_ua"),
    ("beetle", "test_uq"),
    ("scientsbank", "test_ua"),
    ("scientsbank", "test_uq"),
    ("scientsbank", "test_ud"),
]
SET_LABEL = {
    ("beetle", "test_ua"): "Beetle / UA",
    ("beetle", "test_uq"): "Beetle / UQ",
    ("scientsbank", "test_ua"): "SciEntsBank / UA",
    ("scientsbank", "test_uq"): "SciEntsBank / UQ",
    ("scientsbank", "test_ud"): "SciEntsBank / UD",
}
METRICS = ["macro_f1_5", "macro_f1_3", "accuracy_2", "inc_con_swap_rate"]


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def agg(rows: list[dict], key_fields: tuple[str, ...]) -> dict[tuple, dict]:
    """按 key_fields 分组，对 METRICS 求 mean/std，同时记录 seed 数与极差。"""
    g: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in key_fields)].append(r)
    out = {}
    for k, rs in g.items():
        d = {"n_seeds": len(rs), "seeds": sorted(r["seed"] for r in rs)}
        for m in METRICS:
            vals = [r[m] for r in rs if r.get(m) is not None]
            if not vals:
                continue
            d[m] = float(np.mean(vals))
            d[m + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            d[m + "_range"] = float(max(vals) - min(vals))
        out[k] = d
    return out


def fmt(mean: float | None, sd: float | None, digits: int = 3) -> str:
    if mean is None:
        return "--"
    if sd is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}$\\pm${sd:.{digits}f}"


EXPS_DIR = ROOT / "experiments"


def _confusion_shift(exps: Path, numbers: dict) -> None:
    """把两个系统的混淆矩阵按 seed 求均值，给出 incomplete↔contradictory 的净位移。"""
    rows = []
    for corpus, split in SETTINGS:
        mats = {}
        for mode in ["ce", "ce_mtl"]:
            ms = []
            for d in sorted(exps.glob(f"{corpus}-{split}-{mode}-s*")):
                f = d / "metrics.json"
                if f.exists():
                    ms.append(np.array(json.loads(f.read_text())["confusion"], dtype=float))
            if ms:
                mats[mode] = np.mean(ms, axis=0)
        if len(mats) < 2:
            continue
        a, b = mats["ce"], mats["ce_mtl"]
        # 行=真值(1 contradictory, 2 incomplete)，列=预测
        rec = {
            "setting": f"{corpus}/{split}",
            "con_as_inc_N1": float(a[1, 2]), "con_as_inc_N2": float(b[1, 2]),
            "inc_as_con_N1": float(a[2, 1]), "inc_as_con_N2": float(b[2, 1]),
            "con_as_cor_N1": float(a[1, 0]), "con_as_cor_N2": float(b[0, 0]),
        }
        rows.append(rec)
    if rows:
        (OUT / "confusion_shift.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        md = ["| 设定 | con→inc (N1/N2) | inc→con (N1/N2) |", "|---|---|---|"]
        for r in rows:
            md.append(
                f"| {r['setting']} | {r['con_as_inc_N1']:.1f} / {r['con_as_inc_N2']:.1f} | "
                f"{r['inc_as_con_N1']:.1f} / {r['inc_as_con_N2']:.1f} |"
            )
        (OUT / "confusion_shift.md").write_text("\n".join(md) + "\n")
        numbers["confusion_shift"] = rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    classic = json.loads((ROOT / "experiments/20261107-tfidf-ladder/metrics.json").read_text())
    main_rows = load_jsonl(REPORTS / "suite_main.jsonl")
    abl_rows = load_jsonl(REPORTS / "suite_ablation.jsonl")
    cpu_rows = load_jsonl(REPORTS / "suite_cpu_check.jsonl")

    by_set_mode = agg(main_rows, ("corpus", "split", "mode"))
    numbers: dict = {"main": {}, "ablation": {}, "cpu": {}}

    # ---------------- 主表 ----------------
    lines_tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}l" + "c" * 4 + r"@{}}",
        r"\toprule",
        r" & Majority & TF-IDF+LR & RoBERTa (CE) & \textbf{+ Decomposed (ours)} \\",
        r"\midrule",
    ]
    md = ["| 设定 | Majority | TF-IDF+LR | RoBERTa+CE | +Decomposed | Δ (F1$_5$) |", "|---|---|---|---|---|---|"]
    for corpus, split in SETTINGS:
        ck = f"{corpus}/{split}"
        s0 = classic[ck]["S0_majority"]["macro_f1_5"]
        s1 = classic[ck]["S1_tfidf"]["macro_f1_5"]
        n1 = by_set_mode.get((corpus, split, "ce"))
        n2 = by_set_mode.get((corpus, split, "ce_mtl"))
        d1 = n1.get("macro_f1_5") if n1 else None
        d2 = n2.get("macro_f1_5") if n2 else None
        delta = (d2 - d1) if (d1 is not None and d2 is not None) else None
        cells = [
            f"{s0:.3f}",
            f"{s1:.3f}",
            fmt(d1, n1.get("macro_f1_5_sd") if n1 else None),
            fmt(d2, n2.get("macro_f1_5_sd") if n2 else None),
        ]
        lines_tex.append(SET_LABEL[(corpus, split)] + " & " + " & ".join(cells) + r" \\")
        md.append(
            f"| {SET_LABEL[(corpus, split)]} | {s0:.3f} | {s1:.3f} | "
            f"{fmt(d1, None, 3)} | {fmt(d2, None, 3)} | "
            f"{('+%.3f' % delta) if delta is not None else '--'} |"
        )
        numbers["main"][ck] = {
            "S0": s0, "S1": s1,
            "N1": {k: v for k, v in (n1 or {}).items()},
            "N2": {k: v for k, v in (n2 or {}).items()},
            "delta_f1_5": delta,
        }
    lines_tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "main_table.tex").write_text("\n".join(lines_tex) + "\n")
    (OUT / "main_table.md").write_text("\n".join(md) + "\n")

    # ---------------- 互换率表 ----------------
    md2 = ["| 设定 | N1 互换率 | N2 互换率 | 相对变化 |", "|---|---|---|---|"]
    for corpus, split in SETTINGS:
        n1 = by_set_mode.get((corpus, split, "ce"))
        n2 = by_set_mode.get((corpus, split, "ce_mtl"))
        if not (n1 and n2):
            continue
        a, b = n1["inc_con_swap_rate"], n2["inc_con_swap_rate"]
        rel = (b - a) / a * 100 if a else float("nan")
        md2.append(f"| {SET_LABEL[(corpus, split)]} | {a:.4f} | {b:.4f} | {rel:+.1f}% |")
        numbers["main"][f"{corpus}/{split}"]["swap_rel"] = rel
    (OUT / "swap_table.md").write_text("\n".join(md2) + "\n")

    # ---------------- 消融 ----------------
    by_abl = agg(abl_rows, ("corpus", "split", "aux"))
    md3 = ["| 设定 | 配置 | 5-way F1 | 互换率 |", "|---|---|---|---|"]
    for corpus, split in [("beetle", "test_ua"), ("scientsbank", "test_ua")]:
        base = by_set_mode.get((corpus, split, "ce_mtl"))
        rows = [("full (=N2)", base)]
        rows += [(f"A-{a}", by_abl.get((corpus, split, a))) for a in ["random", "no_pol", "only_pol"]]
        for name, d in rows:
            if not d:
                continue
            md3.append(
                f"| {SET_LABEL[(corpus, split)]} | {name} | "
                f"{fmt(d['macro_f1_5'], d.get('macro_f1_5_sd'))} | {d['inc_con_swap_rate']:.4f} |"
            )
            numbers["ablation"][f"{corpus}/{split}/{name}"] = {
                k: v for k, v in d.items() if k in METRICS or k.endswith("_sd") or k == "n_seeds"
            }
    (OUT / "ablation_table.md").write_text("\n".join(md3) + "\n")

    # ---------------- CPU 复核 ----------------
    if cpu_rows:
        by_cpu = agg(cpu_rows, ("corpus", "split", "mode"))
        md4 = ["| 设定 | 系统 | 5-way F1 (CPU) | 互换率 |", "|---|---|---|---|"]
        for (corpus, split, mode), d in sorted(by_cpu.items()):
            md4.append(f"| {SET_LABEL.get((corpus, split), split)} | {mode} | {fmt(d['macro_f1_5'], d.get('macro_f1_5_sd'))} | {d['inc_con_swap_rate']:.4f} |")
            numbers["cpu"][f"{corpus}/{split}/{mode}"] = d
        (OUT / "cpu_check_table.md").write_text("\n".join(md4) + "\n")

    (OUT / "all_numbers.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=2))
    _confusion_shift(EXPS_DIR, numbers)
    print((OUT / "main_table.md").read_text())
    print((OUT / "swap_table.md").read_text())
    print((OUT / "ablation_table.md").read_text())
    if cpu_rows:
        print((OUT / "cpu_check_table.md").read_text())
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
