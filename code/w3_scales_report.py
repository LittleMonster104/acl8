#!/usr/bin/env python3
"""W3 三规模汇总：RoBERTa / Qwen-1.5B / Qwen-7B 的覆盖退化对比。

输入
  experiments/llmprob-*/preds.npz   （llm_probs.py 产出，5 类概率 + dev 校准集）
  reports/conformal_seeds.json      （RoBERTa 5-seed 基线）
产出
  reports/w3_scales.md / .json
  reports/tables/w3_scales.tex      （供 paper/tables/ 同步）

判定（写死）
  headline_holds_at_llm_scale ⇔ 在 Beetle/UQ（核心题目级偏移设定）上，
  7B 的 dev 校准覆盖低于 1.5B 与 RoBERTa-base，且 7B 的 ECE 高于两者。
  否则判 not_monotonic，如实说明发现只在微调编码器上成立。

注意：LLM 为 zero-shot（未在 SRA 上训练），RoBERTa 为微调模型，
两者 F1 不在同一起跑线；但 CP 各自校准，覆盖保证的比较仍有效。
LLM 校准集是从公开 train 抽 300 条，RoBERTa 用训练时切出的 dev（287 条），
同为源分布但不同批次 —— 报告中显式注明。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT / "experiments"
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
import conformal_baseline as cb  # noqa: E402

ALPHA = 0.10
SETTINGS = [("beetle", "test_ua"), ("beetle", "test_uq"),
            ("scientsbank", "test_uq")]
SCALES = ["roberta-base", "Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct"]


def from_llm(p: Path) -> dict | None:
    f = p / "preds.npz"
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=False)
    prob, y = d["prob"].astype(float), d["y_true"].astype(int)
    dp, dy = d["dev_prob"].astype(float), d["dev_y_true"].astype(int)
    s_cal = cb.score_all(dp, "lac", np.random.default_rng(0))[np.arange(len(dy)), dy]
    q = cb.qhat(s_cal, ALPHA)
    sets = cb.predict_sets(cb.score_all(prob, "lac", np.random.default_rng(0)), q)
    ev = cb.evaluate(sets, y)
    cal = cb.ece(prob, y)
    return {"coverage": ev["coverage"], "set_size": ev["mean_set_size"],
            "singleton": ev["singleton_rate"], "inc_con_both": ev["inc_con_both_rate"],
            "ece": cal["ece"], "accuracy": cal["accuracy"],
            "mean_conf": cal["mean_conf"],
            "f1": round(float(f1_score(y, prob.argmax(1), labels=list(range(5)),
                                       average="macro", zero_division=0)), 4),
            "n": int(len(y)), "n_calib": int(len(dy))}


def roberta_baseline() -> dict:
    """从 conformal_seeds.json 取 5-seed 均值。"""
    f = REPORTS / "conformal_seeds.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text())
    # macro-F1 从 v4_numbers.json 取（5-seed 统一口径），
    # conformal_seeds.json 里只有 accuracy，不能混作 F1。
    v4 = json.loads((REPORTS / "v4_numbers.json").read_text())
    label2key = {"Beetle / UA": ("beetle", "test_ua"),
                 "Beetle / UQ": ("beetle", "test_uq"),
                 "SciEntsBank / UA": ("scientsbank", "test_ua"),
                 "SciEntsBank / UQ": ("scientsbank", "test_uq"),
                 "SciEntsBank / UD": ("scientsbank", "test_ud")}
    f1_map = {label2key[k]: v["base"]["f1"]["mean"]
              for k, v in v4["settings"].items() if k in label2key}
    out = {}
    for key, a in d.get("summary", {}).items():
        parts = key.split("/")
        if len(parts) != 3 or parts[2] != "base":
            continue
        corpus, split = parts[0], parts[1]
        map_split = {"ua": "test_ua", "uq": "test_uq", "ud": "test_ud"}
        k2 = (corpus, map_split.get(split, split))
        out[k2] = {
            "coverage": a["coverage"]["mean"],
            "ece": a["ece"]["mean"],
            "f1": round(f1_map.get(k2, float("nan")), 4),
            "accuracy": a["accuracy"]["mean"],
            "set_size": a["set_size"]["mean"],
            "singleton": a["singleton"]["mean"],
            "n_seeds": a["coverage"]["n"],
            "source": "5-seed mean (conformal_seeds.json / v4_numbers.json)",
        }
    return out


def main() -> None:
    llm = {}
    for d in sorted(EXPS.glob("llmprob-*")):
        if d.name.endswith("-smoke"):
            continue
        parts = d.name.split("-")
        # llmprob-Qwen2.5-1.5B-Instruct-beetle-test_ua
        for sc in SCALES[1:]:
            if sc in d.name:
                tail = d.name.split(sc + "-", 1)[-1]
                corpus, split = tail.rsplit("-", 1)
                r = from_llm(d)
                if r:
                    llm[(sc, corpus, split)] = r
                break
    rb = roberta_baseline()

    out = {"alpha": ALPHA, "settings": {}, "verdict": {},
           "note": "LLM zero-shot vs RoBERTa fine-tuned；校准集同源不同批，见文件头"}
    for corpus, split in SETTINGS:
        row = {}
        for sc in SCALES:
            if sc == "roberta-base":
                v = rb.get((corpus, split))
                if v:
                    row[sc] = {k: v[k] for k in
                               ["coverage", "ece", "f1", "set_size", "singleton",
                                "accuracy", "n_seeds"]}
                    row[sc]["metric_note"] = "5-seed 均值；F1 取 v4_numbers.json"
            else:
                v = llm.get((sc, corpus, split))
                if v:
                    row[sc] = {k: v[k] for k in
                               ["coverage", "ece", "f1", "set_size", "singleton",
                                "inc_con_both", "accuracy", "n"]}
        out["settings"][f"{corpus}/{split}"] = row

    # 判定：Beetle/UQ 上覆盖是否随规模下降、ECE 是否上升
    k = "beetle/test_uq"
    row = out["settings"].get(k, {})
    have = [s for s in SCALES if s in row]
    cov = {s: row[s]["coverage"] for s in have}
    ece = {s: row[s]["ece"] for s in have}
    big = "Qwen2.5-7B-Instruct"
    ok = (big in cov and len(cov) >= 2
          and all(cov[big] < cov[s] for s in cov if s != big)
          and all(ece[big] > ece[s] for s in ece if s != big))
    out["verdict"] = {
        "status": "headline_holds_at_llm_scale" if ok else "not_monotonic",
        "n_scales_available": len(have),
        "coverage": cov, "ece": ece,
        "note": ("「越强/越大 → 部署覆盖越差」在 LLM 规模上成立，"
                 "发现可推广到通用 LLM，这是 Main 相的关键支撑" if ok else
                 "三规模未呈单调关系；不得宣称「越强/越大 → 部署覆盖越差」已推广到 "
                 "LLM。实测表明 zero-shot LLM 的覆盖达标由近乎全类的预测集买来"
                 "（集合 3.5–4.6/5、单元素率 <1.4%），属指标陷阱而非可靠性；"
                 "详见 reports/reliability_tradeoff.md。头条发现仍限定在微调编码器。"),
    }

    (REPORTS / "w3_scales.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W3 三规模覆盖退化对比", "",
         f"α={ALPHA}；dev（源分布）校准 → test；目标覆盖 0.90。", "",
         f"**判定：`{out['verdict']['status']}`** — {out['verdict']['note']}", "",
         "> LLM 为 zero-shot、RoBERTa 为微调，F1 不在同一起跑线；"
         "CP 各自校准故覆盖可比较。LLM 校准集 = 公开 train 抽 300 条，"
         "RoBERTa 校准集 = 训练时切出 dev（287 条），同源不同批。", "",
         "| 设定 | 规模 | macro-F1 | 覆盖 | 集合大小 | ECE | 单元素率 | inc&con 同集 | n |",
         "|---|---|---|---|---|---|---|---|---|"]
    for key, row in out["settings"].items():
        for sc in SCALES:
            if sc not in row:
                continue
            v = row[sc]
            L.append(f"| {key} | {sc} | {v['f1']} | {v['coverage']} | "
                     f"{v.get('set_size','--')} | {v['ece']} | "
                     f"{v.get('singleton','--')} | {v.get('inc_con_both','--')} | "
                     f"{v.get('n', v.get('n_seeds','--'))} |")
    L += ["", "## 判定依据", "",
          f"- Beetle/UQ 覆盖：{cov}", f"- Beetle/UQ ECE：{ece}", "",
          "## 限制", "",
          "- macro-F1：RoBERTa 为 `v4_numbers.json` 的 5-seed 均值，"
          "LLM 为单次 zero-shot，两者能力不在同一起跑线。",
          "- 只有 3 个设定有 LLM 概率；SciEntsBank/UD 未跑（4,562 条，成本高）。",
          "- 🔴 **覆盖数字不可单独解读**：LLM 的 q̂≈1、集合大小 3.5–4.6（共 5 类）、"
          "单元素率 <1.4%，覆盖达标由近乎全类的集合买来。完整诊断与固定预算覆盖见 "
          "`reports/reliability_tradeoff.md`；该补充诊断不翻转本文件的 `not_monotonic` 判定。", ""]
    (REPORTS / "w3_scales.md").write_text("\n".join(L), encoding="utf-8")

    # LaTeX 表
    if not TABLES.exists():
        TABLES.mkdir(parents=True)
    t = ["\\begin{table}[t]", "  \\centering", "  \\small",
         "  \\begin{tabular}{llrrrrr}", "    \\toprule",
         "    Setting & Scale & macro-F1 & Coverage & $|C|$ & ECE & Singleton \\\\",
         "    \\midrule"]
    for key, row in out["settings"].items():
        for sc in SCALES:
            if sc not in row:
                continue
            v = row[sc]
            t.append(f"    {key} & {sc} & {v['f1']} & {v['coverage']} & "
                     f"{v.get('set_size','--')} & {v['ece']} & "
                     f"{v.get('singleton','--')} \\\\")
    t += ["    \\bottomrule", "  \\end{tabular}",
          "  \\caption{Coverage under question-level shift across model scales. "
          "LLM systems are zero-shot; RoBERTa is fine-tuned. All systems are "
          "calibrated on source-distribution data (see \\S\\ref{sec:setup}). "
          "Near-target coverage of the LLMs comes from near-degenerate prediction "
          "sets ($|C|\\approx 4$ of 5); see Table~\\ref{tab:tradeoff}.}",
          "  \\label{tab:w3scales}", "\\end{table}", ""]
    (TABLES / "w3_scales.tex").write_text("\n".join(t), encoding="utf-8")

    print(json.dumps(out["verdict"], ensure_ascii=False, indent=2))
    for key, row in out["settings"].items():
        for sc in SCALES:
            if sc in row:
                v = row[sc]
                print(f"  {key:24s} {sc:26s} cov={v['coverage']:.4f} "
                      f"ece={v['ece']:.4f} f1={v['f1']}")
    print(f"\n-> {REPORTS/'w3_scales.md'}")
    print(f"-> {TABLES/'w3_scales.tex'}")


if __name__ == "__main__":
    main()
