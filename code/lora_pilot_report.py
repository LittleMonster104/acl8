#!/usr/bin/env python3
"""W5 pilot 判定：3 臂 × 2 设定，写死 4 项判据，只回答「值不值得扩到 3 seeds」。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import conformal_baseline as cb  # noqa: E402
from reliability_tradeoff import budget_coverage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
ARMS = ["ce_lora", "svs_lora", "random_soft_lora"]
SPLITS = [("beetle", "test_ua"), ("beetle", "test_uq")]
ALPHA = 0.10


def metrics(z) -> dict:
    p, y = z["prob"].astype(float), z["y_true"].astype(int)
    dp, dy = z["dev_prob"].astype(float), z["dev_y_true"].astype(int)
    rng = np.random.default_rng(0)
    s_cal = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(p, "lac", rng), q)
    m = np.isin(y, [1, 2])
    # 强制二选一：inc/con 子集上把 argmax 映射为 1 或 2
    b = np.where(p[m].argmax(1) == 1, 1, 2)
    return {
        "f1_5": round(float(f1_score(y, p.argmax(1), labels=list(range(5)),
                                     average="macro", zero_division=0)), 4),
        "f1_inccon": round(float(f1_score(y[m], b, labels=[1, 2],
                                          average="macro", zero_division=0)), 4),
        "accuracy": round(float((y == p.argmax(1)).mean()), 4),
        "coverage": round(float(sets[np.arange(len(y)), y].mean()), 4),
        "set_size": round(float(sets.sum(1).mean()), 4),
        "ece": round(float(cb.ece(p, y)["ece"]), 4),
        "budget_cov": round(float(budget_coverage(p, y, 2.0)), 4),
        "mean_maxprob": round(float(p.max(1).mean()), 4),
    }


def main() -> int:
    out: dict = {"alpha": ALPHA, "settings": {}, "verdict": {}}
    for corpus, split in SPLITS:
        row = {}
        for arm in ARMS:
            name = f"{arm}-beetle-s0"   # 训练语料固定 beetle，tag 由 run_lora_pilot.py 传入
            p = EXPS / f"llmprob-Qwen2.5-7B-Instruct-{corpus}-{split}-{name}" / "preds.npz"
            if not p.exists():
                continue
            row[arm] = metrics(np.load(p, allow_pickle=False))
        out["settings"][f"{corpus}/{split}"] = row

    k = "beetle/test_uq"
    r = out["settings"].get(k, {})
    have = set(r)
    checks = {}
    if {"ce_lora", "svs_lora", "random_soft_lora"} <= have:
        s, c, rr = r["svs_lora"], r["ce_lora"], r["random_soft_lora"]
        checks = {
            "P1_svs_beats_ce_inccon": bool(s["f1_inccon"] >= c["f1_inccon"] + 0.01),
            "P2_svs_beats_random": bool(s["f1_inccon"] >= rr["f1_inccon"] + 0.01),
            "P3_f1_no_drop": bool(s["f1_5"] >= c["f1_5"] - 0.01),
            "P4_reliability_no_worse": bool(s["ece"] <= c["ece"] + 0.01 or
                                            s["budget_cov"] >= c["budget_cov"] - 0.01),
        }
    out["verdict"] = {
        "status": "signal" if checks and all(checks.values()) else
                  ("no_signal" if checks else "incomplete"),
        "checks": checks, "n_pass": sum(checks.values()),
        "note": ("三臂 pilot 有信号，扩到 3 seeds 正式验证（W5_lora_plan.md §5 的 M1–M6）"
                 if checks and all(checks.values()) else
                 "按写死判据无信号或数据未齐；不扩量，回到 A/C 取舍"
                 if checks else "pilot 尚未跑齐，稍后重跑本报告"),
    }
    (REPORTS / "lora_pilot_verdict.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W5 LoRA 三臂 pilot 判定", "",
         f"α={ALPHA}；1 seed（{', '.join(ARMS)}）；dev 校准→test。", "",
         f"**判定：`{out['verdict']['status']}`**（{out['verdict']['n_pass']}/4） — "
         f"{out['verdict']['note']}", "",
         "| 设定 | 臂 | F1(5) | F1(inc/con) | acc | 覆盖 | 集合 | ECE | 预算覆盖 | maxp |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for key, row in out["settings"].items():
        for arm in ARMS:
            if arm not in row:
                continue
            v = row[arm]
            L.append(f"| {key} | {arm} | {v['f1_5']:.4f} | {v['f1_inccon']:.4f} | "
                     f"{v['accuracy']:.4f} | {v['coverage']:.4f} | {v['set_size']:.3f} | "
                     f"{v['ece']:.4f} | {v['budget_cov']:.4f} | {v['mean_maxprob']:.4f} |")
    L += ["", "## 写死判据（1 seed，仅决定是否扩量）", ""]
    for kk, vv in checks.items():
        L.append(f"- {'✅' if vv else '❌'} `{kk}`")
    L += ["", "注：pilot 只有 1 seed，不做显著性检验；正式判定见 "
          "`reports/W5_lora_plan.md §5` 的 M1–M6（需 3 seeds + 配对 bootstrap + Holm）。", ""]
    (REPORTS / "lora_pilot_verdict.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(out["verdict"], ensure_ascii=False, indent=2))
    for key, row in out["settings"].items():
        for arm in ARMS:
            if arm in row:
                v = row[arm]
                print(f"  {key:20s} {arm:18s} F1={v['f1_5']:.4f} "
                      f"inc/con={v['f1_inccon']:.4f} ECE={v['ece']:.4f}")
    print(f"-> {REPORTS/'lora_pilot_verdict.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
