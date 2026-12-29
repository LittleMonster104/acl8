r"""同题标注样例上下文 pilot 的统计判定（禁止目测均值下结论）。

三层判定，全部用逐 seed 配对：
  1. labeled − none   有没有用（**同 max_len=192 的公平基线**）
  2. labeled − random 增益是否来自标签语义（最关键的对照）
  3. inc/con swap      是否朝预期方向下降

pilot 只有 2 seeds，跨 seed t-CI 必然极宽（t(1)=12.7），因此这里的结论只能是
"值得扩量到 5 seeds" 或 "不值得"，**不能当作论文级显著性**。
扩量后由 code/v4_numbers.py 的三重判据做最终裁定。
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from eval.metrics import paired_bootstrap_delta, holm_adjust  # noqa: E402

REPORTS = ROOT / "reports"
EXPS = ROOT / "experiments"
METRIC = "macro_f1_5"


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def preds(name: str):
    p = EXPS / name / "preds.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return d["y_true"], d["pred"]


def t_ci(v: np.ndarray) -> list[float]:
    if len(v) < 2:
        return [float("nan"), float("nan")]
    try:
        from scipy.stats import t as tdist
        crit = float(tdist.ppf(0.975, len(v) - 1))
    except Exception:
        crit = 1.96
    se = float(v.std(ddof=1)) / math.sqrt(len(v))
    return [round(float(v.mean()) - crit * se, 4),
            round(float(v.mean()) + crit * se, 4)]


def summarize(vals) -> dict:
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return {"n": 0}
    return {"n": len(v), "mean": round(float(v.mean()), 4),
            "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
            "per_seed": [round(float(x), 4) for x in v]}


def compare(rows: dict, mode_a: str, mode_b: str, split: str,
            n_boot: int) -> dict | None:
    deltas, cis, pvals, per_seed = [], [], [], []
    for seed in sorted({s for (m, s) in rows if m in (mode_a, mode_b)}):
        ra, rb = rows.get((mode_a, seed)), rows.get((mode_b, seed))
        if not ra or not rb:
            continue
        pa, pb = preds(ra["name"]), preds(rb["name"])
        if pa is None or pb is None or not np.array_equal(pa[0], pb[0]):
            continue
        r = paired_bootstrap_delta(pa[0], pa[1], pb[1], metric=METRIC,
                                   n_boot=n_boot, seed=seed)
        deltas.append(r["delta"])
        cis.append(r["ci95"])
        pvals.append(r["p_boot"])
        per_seed.append({"seed": seed, "delta": r["delta"], "ci95": r["ci95"],
                         "a_f1": r["a"], "b_f1": r["b"]})
    if not deltas:
        return None
    d = np.asarray(deltas, dtype=float)
    return {"a": mode_a, "b": mode_b, "n_paired": len(d),
            "mean_delta": round(float(d.mean()), 4),
            "ci95_seed_t": t_ci(d),
            "positive_seeds": int((d > 0).sum()),
            "n_answer_ci_positive": sum(1 for c in cis if c[0] > 0),
            "p_holm": holm_adjust(pvals), "per_seed": per_seed}


def swap_change(rows: dict, mode: str, seed: int) -> float | None:
    r = rows.get((mode, seed))
    return r.get("inc_con_swap_rate") if r else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    recs = read_jsonl(REPORTS / "context_pilot.jsonl")
    # 同名取最后一条（--force 重跑）
    rows = {}
    for r in recs:
        rows[(r["mode"], r["seed"])] = r
    modes = sorted({m for m, _ in rows})
    seeds = sorted({s for _, s in rows})

    stats = {m: {"f1": summarize([rows.get((m, s), {}).get("macro_f1_5")
                                 for s in seeds]),
                 "swap": summarize([rows.get((m, s), {}).get("inc_con_swap_rate")
                                    for s in seeds])}
             for m in modes}

    pairs = []
    for a, b in [("none", "labeled"), ("random", "labeled"),
                 ("only_correct", "labeled")]:
        if a in modes and b in modes:
            c = compare(rows, a, b, "ua", args.n_boot)
            if c:
                pairs.append(c)

    # pilot 判定：方向一致 + 幅度超过 none 的 seed 级 sd + 至少一个答案级 CI 为正
    none_sd = stats.get("none", {}).get("f1", {}).get("sd") or 0.0
    p_none = next((p for p in pairs if p["a"] == "none"), None)
    p_rand = next((p for p in pairs if p["a"] == "random"), None)
    ready = all(m in modes for m in ("none", "labeled", "random"))
    checks = {
        "both_controls_present": ready,
        "labeled_beats_none_all_seeds": bool(p_none and p_none["positive_seeds"] == p_none["n_paired"]),
        "labeled_beats_random_all_seeds": bool(p_rand and p_rand["positive_seeds"] == p_rand["n_paired"]),
        "delta_exceeds_none_noise": bool(p_none and p_none["mean_delta"] > none_sd),
        "answer_level_ci_support": bool(p_rand and p_rand["n_answer_ci_positive"] >= 1),
        "swap_direction": None,
    }
    if "labeled" in stats and "none" in stats:
        sl = stats["labeled"]["swap"].get("per_seed", [])
        sn = stats["none"]["swap"].get("per_seed", [])
        if sl and sn and len(sl) == len(sn):
            checks["swap_direction"] = bool(all(a < b for a, b in zip(sl, sn)))

    n_pass = sum(1 for k, v in checks.items() if v is True)
    if not ready:
        verdict = "incomplete"
        note = "对照臂未跑齐，不能判定。"
    elif n_pass >= 5:
        verdict = "worth_scaling"
        note = ("labeled 在同超参基线与随机样例对照下均方向一致地更优，"
                "值得扩到 5 seeds + UQ + SciEntsBank 做正式显著性检验。")
    else:
        verdict = "no_signal"
        note = ("未同时跑赢基线与随机样例对照，说明增益来自多喂文本或噪声，"
                "不构成信息增量；建议换臂而不是扩量。")

    lines = [
        "# 同题标注样例上下文 — pilot 判定", "",
        f"**判定：`{verdict}`** — {note}", "",
        f"配对 bootstrap {args.n_boot} 次；pilot seeds = {seeds}；"
        f"所有臂统一 max_len=192 / 6 epoch / bs16 / lr2e-5 / MPS。", "",
        "> ⚠️ 仅 2 seeds 时 t(1) 临界值 12.7，跨 seed CI 极宽；"
        "本判定只回答「值不值得扩量」，**不是论文级显著性**。", "",
        "## 1. 各臂描述统计", "",
        "| 臂 | macro-F1 (n, 均值±sd) | inc/con swap |",
        "|---|---|---|",
    ]
    for m in modes:
        f, s = stats[m]["f1"], stats[m]["swap"]
        sd = f"±{f['sd']:.4f}" if f.get("sd") is not None else ""
        lines.append(f"| {m} | n={f['n']} {f.get('mean', 0):.4f}{sd} "
                     f"({f.get('per_seed', [])}) | {s.get('mean', float('nan')):.4f} "
                     f"({s.get('per_seed', [])}) |")
    lines += ["", "## 2. 逐 seed 配对差", "",
              "| 对照 (b − a) | n | ΔF1 | 95% t-CI | 正 seed | 答案级 CI 为正 | p_Holm |",
              "|---|---|---|---|---|---|---|"]
    for p in pairs:
        ci = p["ci95_seed_t"]
        lines.append(f"| {p['b']} − {p['a']} | {p['n_paired']} | "
                     f"{p['mean_delta']:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                     f"{p['positive_seeds']}/{p['n_paired']} | "
                     f"{p['n_answer_ci_positive']}/{p['n_paired']} | "
                     f"{min(p['p_holm']):.3f} |")
    lines += ["", "## 3. 判定检查", ""]
    for k, v in checks.items():
        lines.append(f"- `{k}`: {v}")
    lines += ["", f"通过 {n_pass}/6 项。基线 seed 级 sd = {none_sd:.4f}。", "",
              "## 4. 下一动作", "",
              "- `worth_scaling` → 补 `only_correct` 臂、扩到 5 seeds，"
              "并加 UQ（题目不在训练池，检验是不是只靠题目记忆）与 SciEntsBank。",
              "- `no_signal` → 换下一臂（多参考答案 all_refs 分解），不要在此扩量。", ""]

    out = REPORTS / "context_pilot.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    (REPORTS / "context_pilot_verdict.json").write_text(
        json.dumps({"verdict": verdict, "note": note, "checks": checks,
                    "stats": stats, "pairs": pairs}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n".join(lines[:6]))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
