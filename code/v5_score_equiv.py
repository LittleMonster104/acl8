"""Score-function check: is the near-all-class behaviour an artefact of 1 - p?

The paper's LAC score is ``s = 1 - p(y|x)``.  With a calibrated quantile near 1
the working threshold is ``1 - qhat``, which for the 7B arm is about 1.8e-6, a
quantity at the edge of float32 resolution.  A natural objection is that the
near-all-class sets are a numerical artefact of that parameterisation and would
disappear under a log score.

This script settles it directly.  Because ``-log p`` is a strictly increasing
transform of ``p``, the two scores induce the same order statistics, so the
conformal quantile maps exactly and the prediction sets must coincide.  We
verify that on saved probabilities, report the number of differing label
assignments, and give the equivalent threshold in log space so the magnitude is
readable.

Outputs ``reports/score_equiv.json`` and prints a short table.

Usage
    python3 code/v5_score_equiv.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conformal_baseline as cb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
ALPHA = 0.10
SEED = 0

ARMS = {
    "Beetle UQ / 7B zero-shot": "llmprob-Qwen2.5-7B-Instruct-beetle-test_uq",
    "Beetle UQ / 1.5B zero-shot": "llmprob-Qwen2.5-1.5B-Instruct-beetle-test_uq",
    "Beetle UQ / RoBERTa-base": "v4-beetle-uq-base-s0",
}


def load(name: str) -> dict:
    z = np.load(EXPS / name / "preds.npz", allow_pickle=False)
    return {"prob": z["prob"].astype(np.float64), "y": z["y_true"].astype(int),
            "dev_prob": z["dev_prob"].astype(np.float64),
            "dev_y": z["dev_y_true"].astype(int)}


def sets_for(prob, y, dev_prob, dev_y, kind: str) -> tuple[np.ndarray, float]:
    """LAC sets under s = 1 - p or s = -log p, same quantile rule."""
    if kind == "one_minus_p":
        f = lambda p: 1.0 - p            # noqa: E731
    else:
        f = lambda p: -np.log(np.clip(p, 1e-45, 1.0))   # noqa: E731
    s_cal = f(dev_prob)[np.arange(len(dev_y)), dev_y]
    q = cb.qhat(s_cal, ALPHA)
    s = f(prob)
    return s <= q + 1e-12, q


def main() -> None:
    out = {}
    lines = ["# 分数函数检查：1-p 与 -log p", "",
             f"alpha={ALPHA}", "",
             "| 系统 | 覆盖率(1-p) | 覆盖率(-log p) | 集合差异标签数 | 阈值 1-q̂ | 阈值 exp(-q̂') |",
             "|---|---|---|---|---|---|"]
    for name, d in ARMS.items():
        a = load(d)
        s1, q1 = sets_for(a["prob"], a["y"], a["dev_prob"], a["dev_y"], "one_minus_p")
        s2, q2 = sets_for(a["prob"], a["y"], a["dev_prob"], a["dev_y"], "neg_log")
        cov1 = float(s1[np.arange(len(a["y"])), a["y"]].mean())
        cov2 = float(s2[np.arange(len(a["y"])), a["y"]].mean())
        diff = int((s1 != s2).sum())
        out[name] = {
            "coverage_one_minus_p": round(cov1, 6),
            "coverage_neg_log_p": round(cov2, 6),
            "differing_label_slots": diff,
            "total_label_slots": int(s1.size),
            "qhat_one_minus_p": round(float(q1), 8),
            "qhat_neg_log_p": round(float(q2), 8),
            "threshold_prob": f"{1 - q1:.3e}",
            "threshold_log": f"{np.exp(-q2):.3e}",
            "mean_set_size": round(float(s1.sum(1).mean()), 3),
        }
        lines.append(
            f"| {name} | {cov1:.4f} | {cov2:.4f} | {diff} / {s1.size} | "
            f"{1 - q1:.3e} | {np.exp(-q2):.3e} |")

    REPORTS.joinpath("score_equiv.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORTS.joinpath("score_equiv.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
