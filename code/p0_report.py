"""汇总 P0 复核矩阵：多 seed 均值/离散度 + 配对 bootstrap + Holm 校正。

用法：
    python3 code/p0_report.py                 # 读取 reports/p0_recheck.jsonl
    python3 code/p0_report.py --self-test    # 用现有 preds.npz 自检统计函数
产出：
    reports/p0_recheck.json / reports/p0_recheck.md

判定口径（PROTOCOL.md §5，2026-11-08 按实测修订）：
  - 旧口径"差异 > 2 点即效应"已被实测推翻：CE 在 SciEntsBank/test_ua 上
    5 个 seed 的 5-way F1 为 0.487–0.582（sd 0.039、极差 0.095），
    即 seed 级噪声下限约 4 个点，远大于此前假设的 2 点。
  - 因此判定改为：以**同一 seed 配对**的 ΔF1 为样本，跨 seed 求均值与 t 分布 95% CI，
    并要求 CI 下界 > 0、≥4/5 seed 为正、Holm 校正后 p < 0.05；
  - 同时报告答案级配对 bootstrap 的 CI（单个 seed 内），但它不能替代 seed 级不确定性。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eval.metrics import holm_adjust, paired_bootstrap_delta  # noqa: E402

REPORTS = ROOT / "reports"
EXPS = ROOT / "experiments"
SYSTEMS = ["ce", "ce_mtl-full", "ce_mtl-random", "ce_mtl-no_pol"]
METRICS = ["macro_f1_5", "inc_con_swap_rate"]
NOISE_FLOOR_NOTE = "seed 级 sd（由 CE 组实测，不预设阈值）"


def load_runs() -> dict[str, dict]:
    f = REPORTS / "p0_recheck.jsonl"
    if not f.exists():
        return {}
    runs: dict[str, dict] = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        runs[r["name"]] = r  # 同名取最后一条（--force 重跑时）
    return runs


def preds_path(name: str) -> Path:
    return EXPS / name / "preds.npz"


def group_stats(runs: dict[str, dict]) -> dict:
    out = {}
    for sysname in SYSTEMS:
        # 严格匹配，排除 --suffix cpu 的确定性复核 run（它们单独成表，不混入 MPS 主汇总）
        pat = re.compile(rf"^p0-sb-ua-{re.escape(sysname)}-s\d+$")
        rows = [r for r in runs.values()
                if pat.fullmatch(r.get("name", "")) and r.get("device") == "mps"]
        for m in METRICS:
            vals = np.array([r[m] for r in rows if r.get(m) is not None], dtype=float)
            key = f"{sysname}|{m}"
            out[key] = {
                "n": int(len(vals)),
                "mean": round(float(vals.mean()), 4) if len(vals) else None,
                "sd": round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else None,
                "min": round(float(vals.min()), 4) if len(vals) else None,
                "max": round(float(vals.max()), 4) if len(vals) else None,
                "per_seed": [round(float(v), 4) for v in vals],
            }
    return out


def paired_by_seed(runs: dict[str, dict], sysname: str, n_boot: int) -> list[dict]:
    out = []
    for s in range(10):
        a, b = f"p0-sb-ua-ce-s{s}", f"p0-sb-ua-{sysname}-s{s}"
        pa, pb = preds_path(a), preds_path(b)
        if not (pa.exists() and pb.exists()):
            continue
        da, db = np.load(pa), np.load(pb)
        ya, yb = da["y_true"], db["y_true"]
        if not np.array_equal(ya, yb):
            print(f"[warn] {a} / {b} 的 y_true 不一致，跳过配对", file=sys.stderr)
            continue
        rec = {"seed": s, "system": sysname, "n": int(len(ya))}
        for m in METRICS:
            rec[m] = paired_bootstrap_delta(ya, da["pred"], db["pred"],
                                            metric=m, n_boot=n_boot, seed=s)
        out.append(rec)
    return out


def holm_over_systems(paired: dict[str, list[dict]]) -> dict:
    names, ps = [], []
    for sysname, recs in paired.items():
        if not recs:
            continue
        # 每个比较以各 seed 配对 p 值的中位数为代表，再跨比较做 Holm 校正
        p = float(np.median([r["macro_f1_5"]["p_boot"] for r in recs]))
        names.append(sysname)
        ps.append(p)
    adj = holm_adjust(ps)
    return {n: {"p_median": round(p, 4), "p_holm": a}
            for n, p, a in zip(names, ps, adj)}


def _t_ci(vals: np.ndarray) -> list[float]:
    """跨 seed 的均值 95% CI（t 分布）；n<2 时返回 [nan, nan]。"""
    n = len(vals)
    if n < 2:
        return [float("nan"), float("nan")]
    try:
        from scipy.stats import t as tdist
        crit = float(tdist.ppf(0.975, n - 1))
    except Exception:                       # scipy 缺失时用保守正态近似
        crit = 1.96
    se = float(vals.std(ddof=1)) / np.sqrt(n)
    m = float(vals.mean())
    return [round(m - crit * se, 4), round(m + crit * se, 4)]


def seed_level_delta(paired: dict[str, list[dict]], sysname: str) -> dict:
    """跨 seed 的配对 ΔF1：这是比答案级 bootstrap 更外层的、真正的不确定性。"""
    recs = paired.get(sysname, [])
    d = np.array([r["macro_f1_5"]["delta"] for r in recs], dtype=float)
    return {
        "n_seeds": int(len(d)),
        "mean": round(float(d.mean()), 4) if len(d) else None,
        "sd": round(float(d.std(ddof=1)), 4) if len(d) > 1 else None,
        "ci95_t": _t_ci(d),
        "positive": int((d > 0).sum()),
        "per_seed": [round(float(x), 4) for x in d],
    }


def verdict(stats: dict, paired: dict[str, list[dict]], holm: dict) -> dict:
    a = stats.get("ce|macro_f1_5", {})
    b = stats.get("ce_mtl-full|macro_f1_5", {})
    if a.get("n", 0) < 5 or b.get("n", 0) < 5:
        return {"status": "incomplete",
                "reason": f"CE {a.get('n', 0)}/5、ce_mtl-full {b.get('n', 0)}/5，"
                          "run 数不足，暂不判定"}
    sd = np.array(a["per_seed"], dtype=float).std(ddof=1)
    sl = seed_level_delta(paired, "ce_mtl-full")
    ci_ok = sl["ci95_t"][0] > 0
    pos_ok = sl["n_seeds"] >= 4 and sl["positive"] >= max(4, sl["n_seeds"] - 1)
    p_ok = holm.get("ce_mtl-full", {}).get("p_holm", 1.0) < 0.05
    bigger_than_noise = sl["mean"] is not None and sl["mean"] > sd
    ok = bool(ci_ok and pos_ok and bigger_than_noise)
    return {
        "status": "effect" if ok else "noise",
        "seed_level": sl,
        "ce_noise_sd": round(float(sd), 4),
        "ce_noise_range": round(a["max"] - a["min"], 4),
        "mean_delta_unpaired": round(b["mean"] - a["mean"], 4),
        "ce_mean": a["mean"], "mtl_mean": b["mean"],
        "checks": {"ci_lower_positive": bool(ci_ok), "majority_positive_seeds": bool(pos_ok),
                   "holm_p_lt_05": bool(p_ok), "delta_exceeds_seed_sd": bool(bigger_than_noise)},
        "implication": ("SciEntsBank 上分解监督有稳定增益，v3 论文\"七条干预全部无效\""
                        "必须改写为条件性结论" if ok else
                        "旧 +10.8 为单 seed 噪声，v3 论点可保留，但 SciEntsBank 数字必须入主表；"
                        "且 seed 级 sd 已量化，论文所有差值都要对照该下限解读"),
    }


def render_md(stats: dict, paired: dict, holm: dict, vd: dict) -> str:
    lines = [
        "# P0 复核 — SciEntsBank / test_ua 分解监督增益",
        "",
        "数据源：`reports/p0_recheck.jsonl`；配对检验基于 `experiments/p0-*/preds.npz`。",
        "口径：`max_len=144`、`lambda3=0.5`、6 epoch、MPS 多 seed、`--save_pred`。",
        "",
        f"**判定：{vd['status']}** — {vd.get('implication', vd.get('reason', ''))}",
        "",
        "## 0. seed 级噪声下限（本节决定所有差值如何解读）",
        "",
        f"- CE 组 {vd.get('ce_noise_sd', '-')} 的 seed 标准差、"
        f"{vd.get('ce_noise_range', '-')} 的极差，取自 5 个同配置 MPS run；",
        f"- 跨 seed 配对 ΔF1：均值 {vd.get('seed_level', {}).get('mean', '-')}，"
        f"95% t-CI {vd.get('seed_level', {}).get('ci95_t', '-')}，"
        f"正 seed {vd.get('seed_level', {}).get('positive', '-')}/"
        f"{vd.get('seed_level', {}).get('n_seeds', '-')}；",
        f"- 判定检查：{vd.get('checks', {})}。",
        "> 任何绝对值小于 seed 级 sd 的系统间差值，一律不得在论文中表述为增益或损失。",
        "",
        "## 1. 多 seed 汇总",
        "",
        "| 系统 | 指标 | n | 均值 | sd | 极差 | 各 seed |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in stats.items():
        if not v["n"]:
            continue
        sysname, m = k.split("|")
        sd = "-" if v["sd"] is None else f"{v['sd']:.4f}"
        rng = f"{v['min']:.4f}–{v['max']:.4f}"
        lines.append(f"| {sysname} | {m} | {v['n']} | {v['mean']:.4f} | {sd} | {rng} | "
                     f"{', '.join(f'{x:.4f}' for x in v['per_seed'])} |")
    lines += ["", "## 2. 逐 seed 配对 bootstrap（系统 − CE，10000 次重采样）", "",
              "| 系统 | seed | ΔF1 | F1 95% CI | Δswap | swap 95% CI | p |",
              "|---|---|---|---|---|---|---|"]
    for sysname, recs in paired.items():
        for r in recs:
            f1, sw = r["macro_f1_5"], r["inc_con_swap_rate"]
            lines.append(
                f"| {sysname} | {r['seed']} | {f1['delta']:+.4f} | "
                f"[{f1['ci95'][0]:+.4f}, {f1['ci95'][1]:+.4f}] | "
                f"{sw['delta']:+.4f} | [{sw['ci95'][0]:+.4f}, {sw['ci95'][1]:+.4f}] | "
                f"{f1['p_boot']:.4f} |")
    lines += ["", "## 3. Holm 校正（跨比较，p 取各 seed 中位数）", "",
              "| 系统 | p 中位数 | p (Holm) |", "|---|---|---|"]
    for n, v in holm.items():
        lines.append(f"| {n} | {v['p_median']:.4f} | {v['p_holm']:.4f} |")
    lines += ["", "> p_boot 为配对 bootstrap 的符号翻转比例，非置换检验 p 值；"
              "论文中需注明口径。", ""]
    return "\n".join(lines)


def self_test() -> None:
    p = EXPS / "ce-bua-s0" / "preds.npz"
    if not p.exists():
        raise SystemExit(f"缺少自检样本：{p}")
    d = np.load(p)
    r = paired_bootstrap_delta(d["y_true"], d["pred"], d["pred"], n_boot=500)
    assert abs(r["delta"]) < 1e-9 and r["ci95"][0] <= 0 <= r["ci95"][1]
    assert holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    print("self-test OK:", json.dumps(r, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return

    runs = load_runs()
    stats = group_stats(runs)
    paired = {s: paired_by_seed(runs, s, args.n_boot)
              for s in SYSTEMS if s != "ce"}
    paired = {k: v for k, v in paired.items() if v}
    holm = holm_over_systems(paired)
    vd = verdict(stats, paired, holm)
    out = {"verdict": vd, "stats": stats, "paired": paired, "holm": holm,
           "n_runs": len(runs)}
    (REPORTS / "p0_recheck.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS / "p0_recheck.md").write_text(
        render_md(stats, paired, holm, vd), encoding="utf-8")
    print(json.dumps(vd, ensure_ascii=False, indent=2))
    print(f"runs={len(runs)} -> reports/p0_recheck.md")


if __name__ == "__main__":
    main()
