#!/usr/bin/env python3
"""Evaluate every saved SAG prompt variant against the fixed encoder means."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import conformal_baseline as cb
import v5_budget_oof as bo
import v5_f1_matched as fm

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
EXPS = ROOT / "experiments"
ALPHA = 0.10
MODELS = {"1.5B": "Qwen2.5-1.5B-Instruct", "7B": "Qwen2.5-7B-Instruct"}
SETTINGS = [("beetle", "uq", 5), ("scientsbank", "ud", 3)]


def metrics(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    p = z["prob"].astype(float)
    y = z["y_true"].astype(int)
    dp = z["dev_prob"].astype(float)
    dy = z["dev_y_true"].astype(int)
    rng = np.random.default_rng(0)
    sc = cb.score_all(dp, "lac", rng)[np.arange(len(dy)), dy]
    q = cb.qhat(sc, ALPHA)
    sets = cb.predict_sets(cb.score_all(p, "lac", rng), q)
    size = sets.sum(axis=1)
    return {"coverage": float(sets[np.arange(len(y)), y].mean()),
            "set_size": float(size.mean()), "all_class": float((size == 5).mean()),
            "ece": float(cb.ece(p, y)["ece"]),
            "macro_f1": float(f1_score(y, p.argmax(1), labels=list(range(5)),
                                       average="macro", zero_division=0)),
            "budg": fm.budg_point(p, y)}


def main() -> None:
    report = {"protocol": "reports/prompt_robustness_protocol.json",
              "settings": {}, "prompts": 3}
    for corpus, sp, n_seeds in SETTINGS:
        label = "Beetle UQ" if corpus == "beetle" else "SciEntsBank UD"
        enc = [bo.load_system("RoB-base", corpus, sp, s) for s in range(n_seeds)]
        enc_cov = float(np.mean([a["cov"] for a in enc]))
        enc_budg = []
        for a in enc:
            z = np.load(ROOT / a["path"], allow_pickle=True)
            enc_budg.append(fm.budg_point(z["prob"].astype(float), z["y_true"].astype(int)))
        enc_budg = float(np.mean(enc_budg))
        rows = []
        for model, short in MODELS.items():
            for style in range(3):
                path = EXPS / f"prompt-{short}-{corpus}-test_{sp}-p{style}" / "preds.npz"
                m = metrics(path)
                m.update({"model": model, "style": style,
                          "pairwise_reversal": bool(m["coverage"] > enc_cov and m["budg"] < enc_budg)})
                rows.append(m)
        tops = []
        for style in range(3):
            rr = [r for r in rows if r["style"] == style]
            cov = {"RoB-base": enc_cov, **{r["model"]: r["coverage"] for r in rr}}
            budg = {"RoB-base": enc_budg, **{r["model"]: r["budg"] for r in rr}}
            tops.append({"style": style, "top_coverage": max(cov, key=cov.get),
                         "top_budg": max(budg, key=budg.get),
                         "reversal": max(cov, key=cov.get) != max(budg, key=budg.get)})
        report["settings"][label] = {"encoder": {"coverage": enc_cov, "budg": enc_budg},
                                     "rows": rows, "top1_by_prompt": tops,
                                     "reversal_count": sum(r["pairwise_reversal"] for r in rows),
                                     "n_model_prompts": len(rows),
                                     "top1_reversal_count": sum(t["reversal"] for t in tops)}
    (REPORTS / "prompt_robustness.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# SAG prompt sensitivity", "",
             "All three prompts, both LLMs and both shifted settings are retained; "
             "no prompt is selected for the main claim.", "",
             "| Setting | Model | Prompt | Coverage | |C| | All-class | ECE | budg | Pairwise reversal |",
             "|---|---|---|---|---|---|---|---|---|"]
    for label, block in report["settings"].items():
        for r in block["rows"]:
            lines.append(f"| {label} | {r['model']} | {r['style']} | {r['coverage']:.4f} | "
                         f"{r['set_size']:.3f} | {r['all_class']:.3f} | {r['ece']:.3f} | "
                         f"{r['budg']:.4f} | {r['pairwise_reversal']} |")
        lines.append(f"| {label} | summary | 3 prompts | | | | | | "
                     f"pairwise {block['reversal_count']}/{block['n_model_prompts']}; "
                     f"top-1 {block['top1_reversal_count']}/3 |")
    (REPORTS / "prompt_robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: {"pairwise": v["reversal_count"], "top1": v["top1_reversal_count"]}
                      for k, v in report["settings"].items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
