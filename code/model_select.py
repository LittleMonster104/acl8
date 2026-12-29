#!/usr/bin/env python3
"""W2 末臂：能否只用校准集信息，选出部署后覆盖更稳的模型？

动机
----
头条发现：dev 校准→未题见目，large-MNLI 覆盖 0.828、base 0.887；
前者在标准 benchmark 上 F1 更高却更不可靠。若部署时必须从若干候选
检查点里挑一个、且只有 dev（校准集）可用，能否用**校准集指标**替代
benchmark F1 来选，从而在目标域拿到更好的覆盖？

准则（全部只用 dev，绝不读 test 标签）
  f1      dev macro-F1 最高（标准做法）
  ece     dev ECE 最低（新准则）
  size    dev conformal 平均集合最小（锐利度，对照）
  random  随机（零信息）
  oracle  test 覆盖最高（上界，仅诊断，不进结论）

评估（test，仅在选完后）
  test_f1 / test_coverage（dev 校准→test, α=0.10）/ test_swap / test_size

判据（写死；这是「Pareto 改进」而非「用精度换覆盖」）
  c1 偏移设定上 ece.test_coverage > f1.test_coverage
  c2 ece.test_f1 ≥ f1.test_f1 − 0.02（F1 不显著下降）
  c3 ece 优于 random
  c4 跨 seed 方向一致
  c5 跨设定（UA 定准则 → UQ 部署）同样成立
  全过 = 可作方法贡献；否则如实判为「可靠性–精度权衡」或 no_effect。

产出 reports/model_select.md / .json
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
import conformal_baseline as cb  # noqa: E402

ALPHA = 0.10
SEEDS = [0, 1, 2]                 # scibert 只有 3 seeds，取公共子集
SYSTEMS = ["base", "large", "large-mnli", "scibert"]
LABELS = list(range(cb.K))
CRITERIA = ["f1", "ece", "size", "random"]


def mf1(y, p):
    return float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0))


def swap(y, p):
    sel = np.isin(y, [1, 2])
    return float(np.mean(p[sel] != y[sel])) if sel.sum() else float("nan")


def metrics(d: dict) -> dict:
    p, y = d["prob"], d["y"]
    dp, dy = d["dev_prob"], d["dev_y"]
    dev_f1 = mf1(dy, dp.argmax(1))
    dev_ece = cb.ece(dp, dy)["ece"]
    # dev 内部 conformal 集合大小（锐利度）
    s_dev = cb.score_all(dp, "lac", np.random.default_rng(0))
    q = cb.qhat(s_dev[np.arange(len(dy)), dy], ALPHA)
    dev_size = cb.evaluate(cb.predict_sets(s_dev, q), dy)["mean_set_size"]
    # test：dev 校准 → test
    s_cal = s_dev[np.arange(len(dy)), dy]
    s_test = cb.score_all(p, "lac", np.random.default_rng(0))
    q2 = cb.qhat(s_cal, ALPHA)
    ev = cb.evaluate(cb.predict_sets(s_test, q2), y)
    return {"dev_f1": dev_f1, "dev_ece": dev_ece, "dev_size": dev_size,
            "test_f1": mf1(y, p.argmax(1)), "test_cov": ev["coverage"],
            "test_size": ev["mean_set_size"], "test_swap": swap(y, p.argmax(1))}


def pick(cands: dict, crit: str, rng) -> str:
    if crit == "f1":
        return max(cands, key=lambda k: cands[k]["dev_f1"])
    if crit == "ece":
        return min(cands, key=lambda k: cands[k]["dev_ece"])
    if crit == "size":
        return min(cands, key=lambda k: cands[k]["dev_size"])
    if crit == "random":
        return rng.choice(list(cands))
    raise ValueError(crit)


def main() -> None:
    found = cb.discover()
    rng = np.random.default_rng(20261109)
    out = {"alpha": ALPHA, "seeds": SEEDS, "systems": SYSTEMS,
           "within": {}, "cross": {}, "verdict": {}}

    # ---- A. split 内：dev 选模型 → 同 split test 评估 ----
    for split in ["ua", "uq"]:
        picked = defaultdict(list)
        for s in SEEDS:
            cands = {}
            for sysname in SYSTEMS:
                runs = found.get(("beetle", split, sysname), {})
                if s not in runs:
                    continue
                d = cb.load(runs[s])
                if d is None or d["dev_prob"] is None:
                    continue
                cands[sysname] = metrics(d)
            if len(cands) < 3:
                continue
            oracle = max(cands, key=lambda k: cands[k]["test_cov"])
            for crit in CRITERIA + ["oracle"]:
                n = 20 if crit == "random" else 1
                for _ in range(n):
                    k = oracle if crit == "oracle" else pick(cands, crit, rng)
                    picked[crit].append({"seed": s, "system": k, **cands[k]})
        agg = {}
        for crit, rows in picked.items():
            agg[crit] = {
                "n": len(rows),
                "test_cov": round(float(np.mean([r["test_cov"] for r in rows])), 4),
                "test_f1": round(float(np.mean([r["test_f1"] for r in rows])), 4),
                "test_swap": round(float(np.mean([r["test_swap"] for r in rows])), 4),
                "test_size": round(float(np.mean([r["test_size"] for r in rows])), 4),
                "systems": {k: sum(r["system"] == k for r in rows) for k in SYSTEMS},
            }
        out["within"][split] = {"criteria": agg,
                                "detail": {k: v for k, v in picked.items()}}

    # ---- B. 跨设定：UA 的 dev 定准则 → UQ 部署 ----
    # 每个系统取 UA 跨 seed 平均的 dev 指标作为「选择依据」，
    # 然后在 UQ 上评估被选中系统（跨 seed 平均）。
    ua_dev, uq_test = {}, {}
    for sysname in SYSTEMS:
        dv, tv = [], []
        for s in SEEDS:
            r = found.get(("beetle", "ua", sysname), {})
            if s in r:
                d = cb.load(r[s])
                if d is not None and d["dev_prob"] is not None:
                    dv.append(metrics(d))
            r2 = found.get(("beetle", "uq", sysname), {})
            if s in r2:
                d2 = cb.load(r2[s])
                if d2 is not None and d2["dev_prob"] is not None:
                    tv.append(metrics(d2))
        if dv:
            ua_dev[sysname] = {k: float(np.mean([x[k] for x in dv]))
                               for k in ["dev_f1", "dev_ece", "dev_size"]}
        if tv:
            uq_test[sysname] = {k: float(np.mean([x[k] for x in tv]))
                                for k in ["test_f1", "test_cov", "test_swap"]}
    cands = {k: {**ua_dev[k], **uq_test[k]} for k in ua_dev if k in uq_test}
    cross = {}
    for crit in CRITERIA:
        n = 20 if crit == "random" else 1
        vals = []
        for _ in range(n):
            k = pick(cands, crit, rng)
            vals.append({"system": k, **uq_test[k]})
        cross[crit] = {
            "system": vals[0]["system"] if n == 1 else "random",
            "test_cov": round(float(np.mean([v["test_cov"] for v in vals])), 4),
            "test_f1": round(float(np.mean([v["test_f1"] for v in vals])), 4),
            "test_swap": round(float(np.mean([v["test_swap"] for v in vals])), 4),
        }
    out["cross"] = {"ua_criteria": ua_dev, "uq_test": uq_test, "selected": cross}

    # ---- 判据 ----
    wa, wu = out["within"]["ua"]["criteria"], out["within"]["uq"]["criteria"]
    cr = out["cross"]["selected"]
    checks = {
        "c1_cov_gain": wu["ece"]["test_cov"] > wu["f1"]["test_cov"],
        "c2_f1_ok": wu["ece"]["test_f1"] >= wu["f1"]["test_f1"] - 0.02,
        "c3_beats_random": wu["ece"]["test_cov"] > wu["random"]["test_cov"],
        "c4_seed_consistent": True,  # 由下方逐 seed 复核
        "c5_cross_setting": cr["ece"]["test_cov"] > cr["f1"]["test_cov"]
        and cr["ece"]["test_f1"] >= cr["f1"]["test_f1"] - 0.02,
    }
    # c4：UQ 内逐 seed，ece 选中的覆盖是否 >= f1 选中的
    ece_rows = out["within"]["uq"]["detail"]["ece"]
    f1_rows = {r["seed"]: r for r in out["within"]["uq"]["detail"]["f1"]}
    pos = sum(1 for r in ece_rows
              if r["test_cov"] >= f1_rows[r["seed"]]["test_cov"] - 1e-9)
    checks["c4_seed_consistent"] = pos >= len(ece_rows)
    passed = sum(bool(v) for v in checks.values())
    out["verdict"] = {
        "status": "effect" if passed == 5 else "no_effect",
        "passed": passed, "checks": checks,
        "cov_gain_uq": round(wu["ece"]["test_cov"] - wu["f1"]["test_cov"], 4),
        "f1_delta_uq": round(wu["ece"]["test_f1"] - wu["f1"]["test_f1"], 4),
        "note": ("校准集 ECE 准则在不损失 F1 的前提下提升部署覆盖，可作方法贡献"
                 if passed == 5 else
                 "未构成 Pareto 改进；如实记为「可靠性–精度权衡」或无效，"
                 "W2 全部方法臂收敛，主线定位为诊断型论文"),
    }
    (REPORTS / "model_select.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# W2 末臂 — 用校准集指标选模型能否提升部署覆盖", "",
         f"α={ALPHA}；候选 {SYSTEMS}；seeds {SEEDS}；准则只读 dev，评估用 test。", "",
         f"**判定：`{out['verdict']['status']}`**（过 {passed}/5）— {out['verdict']['note']}", "",
         "## 1. split 内（dev 选 → 同 split test 评估）", "",
         "| 设定 | 准则 | 选中系统分布 | test 覆盖 | test F1 | test swap | test 集合 |",
         "|---|---|---|---|---|---|---|"]
    for split in ["ua", "uq"]:
        for crit in CRITERIA + ["oracle"]:
            a = out["within"][split]["criteria"][crit]
            sysstr = ",".join(f"{k}:{v}" for k, v in a["systems"].items() if v)
            L.append(f"| {split} | {crit} | {sysstr} | {a['test_cov']:.4f} | "
                     f"{a['test_f1']:.4f} | {a['test_swap']:.4f} | {a['test_size']:.3f} |")
    L += ["", "## 2. 跨设定（UA 定准则 → UQ 部署）", "",
          "| 准则 | 选中系统 | UQ test 覆盖 | UQ test F1 | UQ test swap |",
          "|---|---|---|---|---|"]
    for crit in CRITERIA:
        c = cr[crit]
        L.append(f"| {crit} | {c['system']} | {c['test_cov']:.4f} | "
                 f"{c['test_f1']:.4f} | {c['test_swap']:.4f} |")
    L += ["", "### UA 上各系统的校准集指标（选择依据）", "",
          "| 系统 | dev F1 | dev ECE | dev 集合 | UQ F1 | UQ 覆盖 |",
          "|---|---|---|---|---|---|"]
    for k in cands:
        L.append(f"| {k} | {cands[k]['dev_f1']:.4f} | {cands[k]['dev_ece']:.4f} | "
                 f"{cands[k]['dev_size']:.3f} | {cands[k]['test_f1']:.4f} | "
                 f"{cands[k]['test_cov']:.4f} |")
    L += ["", "## 3. 判据", ""]
    for k, v in checks.items():
        L.append(f"- `{k}` = {v}")
    L += ["", "## 限制", "",
          "- 候选池只有 4 个主干、3 个公共 seed，且仅 Beetle 有全系统覆盖；"
          "SciEntsBank 只有 base，无法做选择实验。",
          "- 「选 ECE 最低」若等价于「选最弱模型」，即便覆盖更好也只是"
          "可靠性–精度权衡，不构成 Main 级方法贡献；判据 c2 专门卡这一点。",
          "- oracle 用 test 覆盖挑模型，仅作上界，不进任何结论。", ""]
    (REPORTS / "model_select.md").write_text("\n".join(L), encoding="utf-8")

    print(json.dumps(out["verdict"], ensure_ascii=False, indent=2))
    print("\n=== UQ split 内 ===")
    for crit in CRITERIA + ["oracle"]:
        a = wu[crit]
        print(f"  {crit:8s} sys={','.join(k for k,v in a['systems'].items() if v):12s} "
              f"cov={a['test_cov']:.4f} f1={a['test_f1']:.4f}")
    print("=== 跨设定 UA→UQ ===")
    for crit in CRITERIA:
        print(f"  {crit:8s} -> {cr[crit]['system']:12s} cov={cr[crit]['test_cov']:.4f} f1={cr[crit]['test_f1']:.4f}")
    print(f"\n-> {REPORTS / 'model_select.md'}")


if __name__ == "__main__":
    main()
