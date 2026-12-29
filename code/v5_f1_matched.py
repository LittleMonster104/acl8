"""容量匹配对照：同等 macro-F1 下，coverage 与效率诊断是否仍然背离。

要回答的质疑
------------
审稿人指出 \budg 与 macro-F1 的秩相关为 0.733、与 -|C| 为 0.988，因此"覆盖率
排错系统"可能只是"弱模型在排序指标上也弱"的同义反复。若成立，本文的
mis-ranking 主张就被降级为一个平凡的能力差距。

对照设计
--------
在 Beetle/UQ 上把 RoBERTa-base 的训练容量压到与零样本 7B 相同的 macro-F1
（约 0.35），用**完全相同**的 LAC 协议（题目隔离 10% dev 校准、alpha=0.10）
重算 coverage、|C| 与 \budg。若在同等准确率下两者的 \budg 仍相差很大，
则 \budg 反映的是集合退化而非能力；若两者趋同，则本文主张必须降级。

容量削减通过按题目隔离地保留训练题目比例实现（train_frac），校准集不变，
因此两臂的校准样本量差异仍在，这一点在报告里如实标注。

统计
----
对同一批测试行做题目整群 bootstrap（4000 次），给出 Δcoverage 与 \budg 的
百分位区间。为速度把所有阈值上的命中/集合大小矩阵预计算成 (n, T)，重采样
退化为两次矩阵向量乘。

用法
    python3 code/v5_f1_matched.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conformal_baseline as cb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
ALPHA = 0.10
BUDGET = 2.0
REPS = 4000
SEED = 0


def lac_rows(prob: np.ndarray, y: np.ndarray,
             dev_prob: np.ndarray, dev_y: np.ndarray) -> dict:
    """与 reliability_tradeoff.llm_rows 完全同口径的 LAC 评估。"""
    rng = np.random.default_rng(SEED)
    s_cal = cb.score_all(dev_prob, "lac", rng)[np.arange(len(dev_y)), dev_y]
    q = cb.qhat(s_cal, ALPHA)
    score = cb.score_all(prob, "lac", rng)
    sets = cb.predict_sets(score, q)
    sizes = sets.sum(1)
    pred = prob.argmax(1)
    return {
        "coverage": float(sets[np.arange(len(y)), y].mean()),
        "set_size": float(sizes.mean()),
        "full_rate": float((sizes == prob.shape[1]).mean()),
        "singleton": float((sizes == 1).mean()),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=list(range(prob.shape[1])),
                                   average="macro", zero_division=0)),
        "ece": float(cb.ece(prob, y)["ece"]),
        "qhat": float(q),
        "n": int(len(y)), "n_calib": int(len(dev_y)),
    }


def budget_tables(prob: np.ndarray, y: np.ndarray,
                  grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """在固定阈值网格上预计算 (n, T) 的命中矩阵与集合大小矩阵。"""
    sets = prob[:, None, :] >= grid[None, :, None]      # (n, T, K)
    hit = sets[np.arange(len(y))[:, None], np.arange(len(grid))[None, :],
               y[:, None]].astype(float)
    size = sets.sum(2).astype(float)
    return hit, size


def budget_from_tables(hit: np.ndarray, size: np.ndarray,
                       w: np.ndarray, budget: float) -> float:
    tot = w.sum()
    cov = (w @ hit) / tot
    mean_size = (w @ size) / tot
    ok = mean_size <= budget
    return float(cov[ok].max()) if ok.any() else 0.0


def budg_point(prob: np.ndarray, y: np.ndarray, budget: float = BUDGET) -> float:
    """单点 \budg，与 reliability_tradeoff.budget_coverage 一致。"""
    ts = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99),
                                   prob.max(1).round(3)]))
    best = 0.0
    for t in ts:
        s = prob >= t
        if s.sum(1).mean() > budget:
            continue
        best = max(best, float(s[np.arange(len(y)), y].mean()))
    return best


def covered(prob: np.ndarray, y: np.ndarray,
            dev_prob: np.ndarray, dev_y: np.ndarray) -> np.ndarray:
    """LAC 集合的命中指示向量，口径与 lac_rows 相同。"""
    rng = np.random.default_rng(SEED)
    s_cal = cb.score_all(dev_prob, "lac", rng)[np.arange(len(dev_y)), dev_y]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(prob, "lac", rng), q)
    return sets[np.arange(len(y)), y].astype(float)


def cluster_delta(a: dict, b: dict, budget: float = BUDGET) -> dict:
    """同一批测试行上的题目整群 bootstrap，返回 Δ = a - b 的区间。"""
    qa = np.asarray(a["question"]).astype(str)
    qb = np.asarray(b["question"]).astype(str)
    if not np.array_equal(qa, qb):
        raise ValueError("两臂的测试行顺序或题目不一致")
    uniq, inv = np.unique(qa, return_inverse=True)
    n = len(inv)
    grid = np.unique(np.concatenate([
        np.linspace(0.01, 0.99, 99),
        a["prob"].max(1).round(3), b["prob"].max(1).round(3)]))
    ha, sa = budget_tables(a["prob"], a["y"], grid)
    hb, sb = budget_tables(b["prob"], b["y"], grid)
    ca = covered(a["prob"], a["y"], a["dev_prob"], a["dev_y"])
    cbb = covered(b["prob"], b["y"], b["dev_prob"], b["dev_y"])

    d_cov = float(ca.mean() - cbb.mean())
    d_bud = budg_point(a["prob"], a["y"], budget) - budg_point(b["prob"], b["y"], budget)

    rng = np.random.default_rng(SEED)
    cov_s, bud_s = np.empty(REPS), np.empty(REPS)
    G = len(uniq)
    for r in range(REPS):
        pick = rng.integers(0, G, G)
        counts = np.bincount(pick, minlength=G)
        w = counts[inv].astype(float)
        cov_s[r] = (w @ ca) / w.sum() - (w @ cbb) / w.sum()
        bud_s[r] = (budget_from_tables(ha, sa, w, budget)
                    - budget_from_tables(hb, sb, w, budget))

    def ci(x: np.ndarray) -> list[float]:
        lo, hi = np.percentile(x, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "delta_coverage": round(d_cov, 4), "coverage_ci": ci(cov_s),
        "delta_budg": round(d_bud, 4), "budg_ci": ci(bud_s),
        "clusters": int(G),
        "p_budg_le_0": round(float((bud_s <= 0).mean()), 4),
    }


def load_arm(path: Path) -> dict:
    z = np.load(path / "preds.npz", allow_pickle=False)
    return {
        "prob": z["prob"].astype(float), "y": z["y_true"].astype(int),
        "dev_prob": z["dev_prob"].astype(float),
        "dev_y": z["dev_y_true"].astype(int),
        "question": z["question"],
    }


SETTINGS = {
    "beetle/test_uq": {
        "RoBERTa-base, all train questions": "v4-beetle-uq-base-s[0-4]",
        "RoBERTa-base, 2/3 train questions": "cap-beetle-uq-f065-s[0-4]",
        "RoBERTa-base, 1/2 train questions": "cap-beetle-uq-f050-s[0-4]",
        "Qwen2.5-7B (zero-shot)": "llmprob-Qwen2.5-7B-Instruct-beetle-test_uq",
    },
    "scientsbank/test_uq": {
        "RoBERTa-base, all train questions": "v4-scientsbank-uq-base-s[0-2]",
        "Qwen2.5-7B (zero-shot)": "llmprob-Qwen2.5-7B-Instruct-scientsbank-test_uq",
    },
}


def expand(pattern: str) -> list[Path]:
    """支持 s0 与 [0-4] 两种目录写法。"""
    if "[" not in pattern:
        p = EXPS / pattern
        return [p] if (p / "preds.npz").exists() else []
    head, rest = pattern.split("[", 1)
    rng_part, tail = rest.split("]", 1)
    lo, hi = (int(x) for x in rng_part.split("-"))
    return [EXPS / f"{head}{i}{tail}" for i in range(lo, hi + 1)
            if (EXPS / f"{head}{i}{tail}" / "preds.npz").exists()]


def summarise(pattern: str) -> dict:
    dirs = expand(pattern)
    rows = []
    for d in dirs:
        a = load_arm(d)
        r = lac_rows(a["prob"], a["y"], a["dev_prob"], a["dev_y"])
        r["budg"] = round(float(budg_point(a["prob"], a["y"])), 4)
        r["dir"] = d.name
        rows.append(r)
    if not rows:
        return {}
    keys = ["coverage", "set_size", "full_rate", "singleton", "accuracy",
            "macro_f1", "ece", "budg"]
    out = {"n_seeds": len(rows), "dirs": [r["dir"] for r in rows],
           "n": rows[0]["n"], "n_calib": rows[0]["n_calib"],
           "qhat": round(float(np.mean([r["qhat"] for r in rows])), 6)}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = round(float(v.mean()), 4)
        out[k + "_sd"] = round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0
    out["per_seed"] = [{k: r[k] for k in ["dir"] + keys} for r in rows]
    return out


def main() -> None:
    report = {"alpha": ALPHA, "budget": BUDGET, "reps": REPS, "settings": {}}

    for name, arms in SETTINGS.items():
        setting = {}
        for label, pat in arms.items():
            s = summarise(pat)
            if s:
                setting[label] = s
        if setting:
            report["settings"][name] = setting

    pairs = []
    for name, setting in report["settings"].items():
        llm_label = next((k for k in setting if "7B" in k), None)
        if not llm_label:
            continue
        llm = setting[llm_label]
        for k, v in setting.items():
            if k == llm_label:
                continue
            a, b = load_arm(EXPS / v["dirs"][0]), load_arm(EXPS / llm["dirs"][0])
            if not np.array_equal(np.asarray(a["question"]).astype(str),
                                  np.asarray(b["question"]).astype(str)):
                continue
            d = cluster_delta(a, b)
            d.update({"setting": name, "arm": k,
                      "f1_arm": v["macro_f1"], "f1_arm_sd": v["macro_f1_sd"],
                      "f1_llm": llm["macro_f1"],
                      "budg_arm": v["budg"], "budg_llm": llm["budg"],
                      "cov_arm": v["coverage"], "cov_llm": llm["coverage"],
                      "size_arm": v["set_size"], "size_llm": llm["set_size"],
                      "full_arm": v["full_rate"], "full_llm": llm["full_rate"]})
            pairs.append(d)
    report["paired"] = pairs

    (REPORTS / "f1_matched.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 容量匹配对照：同等 macro-F1 下的 coverage 与效率诊断", "",
             f"alpha={ALPHA}, budget={BUDGET}, reps={REPS}", ""]
    for name, setting in report["settings"].items():
        lines += [f"## {name}", "",
                  "| 系统 | seeds | macro-F1 | coverage | \\|C\\| | 全集率 | budg | ECE |",
                  "|---|---|---|---|---|---|---|---|"]
        for k, v in setting.items():
            f1 = f"{v['macro_f1']:.4f}"
            if v["n_seeds"] > 1:
                f1 = f"{v['macro_f1']:.4f} $\\pm$ {v['macro_f1_sd']:.4f}"
            lines.append(
                f"| {k} | {v['n_seeds']} | {f1} | {v['coverage']:.4f} | "
                f"{v['set_size']:.2f} | {v['full_rate']:.3f} | {v['budg']:.4f} | "
                f"{v['ece']:.4f} |")
        lines.append("")
    if pairs:
        lines += ["## 配对（题目整群 bootstrap）", "",
                  "| 设定 | 臂 | ΔF1 | Δcoverage [95% CI] | Δbudg [95% CI] |",
                  "|---|---|---|---|---|"]
        for d in pairs:
            lines.append(
                f"| {d['setting']} | {d['arm']} | {d['f1_arm'] - d['f1_llm']:+.4f} | "
                f"{d['delta_coverage']:+.4f} [{d['coverage_ci'][0]:+.4f}, "
                f"{d['coverage_ci'][1]:+.4f}] | {d['delta_budg']:+.4f} "
                f"[{d['budg_ci'][0]:+.4f}, {d['budg_ci'][1]:+.4f}] |")
        lines.append("")
    (REPORTS / "f1_matched.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
