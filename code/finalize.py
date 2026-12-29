r"""队列跑完后的自动收尾：最终表格、step5 因果判定、附录、总结报告。

由 code/watch_finalize.py 在 reports/queue_mps.log 出现 "[queue mps] all done"
后调用；也可手动执行（幂等，重复运行覆盖同名产物）。

不做的事：不启动任何训练、不修改 paper/main.tex 正文（论文重写需人工按最终
结论决定）、不删除任何实验产物。

产出：
  reports/tables/v4_*.tex            最终主表 / 配对表 / 噪声表
  reports/tables/appendix_*.tex      逐 seed、超参、混淆矩阵附录表
  paper/tables/                     同步后的投稿包表格
  reports/intermediate_verdict.md    MNLI real vs shuffle-labels 的因果判定
  reports/FINAL_REPORT.md            全稿最终结论与定位建议
  reports/finalize_summary.json      供快速汇报的机器可读摘要
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eval.metrics import holm_adjust, paired_bootstrap_delta  # noqa: E402

REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
EXPS = ROOT / "experiments"
PY = sys.executable

LABELS = ["correct", "contradictory", "incomplete", "irrelevant", "non_domain"]


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def run(script: str, *args: str, fallback: list[str] | None = None) -> bool:
    cmd = [PY, str(ROOT / "code" / script), *args]
    print(f"[finalize] RUN {' '.join(script.split('/')[-1:] + list(args))}", flush=True)
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    ok = p.returncode == 0
    print(f"[finalize] rc={p.returncode} {(p.stdout or '')[-400:]}", flush=True)
    if not ok:
        print((p.stderr or "")[-800:], flush=True)
        if fallback:
            cmd = [PY, str(ROOT / "code" / script), *fallback]
            p2 = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            print(f"[finalize] fallback rc={p2.returncode} {(p2.stdout or '')[-300:]}",
                  flush=True)
            ok = p2.returncode == 0
    return ok


def preds(name: str):
    p = EXPS / name / "preds.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return d["y_true"], d["pred"]


def paired(name_a: str, name_b: str, n_boot: int, seed: int) -> dict | None:
    """b − a 的答案级配对 bootstrap（同一重采样索引作用于两系统）。"""
    a, b = preds(name_a), preds(name_b)
    if a is None or b is None or not np.array_equal(a[0], b[0]):
        return None
    return paired_bootstrap_delta(a[0], a[1], b[1],
                                  metric="macro_f1_5", n_boot=n_boot, seed=seed)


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


# ---------------------------------------------------------------- step5 判定
def collect_pairs(by: dict, split: str, kind: str, n_boot: int,
                  base_sd: float) -> dict:
    """逐 seed 配对：kind='shuf' 给 real−shuf，kind='base' 给 real−base。

    real−shuf 检验"MNLI 标签语义是否携带信息"；real−base 检验"中间微调是否
    真的带来方法增益"。两者不可混为一谈：shuffle-labels 是人为破坏表示的对照，
    赢它只能说明对照有效，不能算方法贡献。
    """
    deltas, cis, pvals, per_seed = [], [], [], []
    short = "ua" if split == "test_ua" else "uq"
    for seed in range(5):
        pair = by.get((split, seed), {})
        if "real" not in pair:
            continue
        if kind == "shuf":
            if "shuf" not in pair:
                continue
            name_a = pair["shuf"]["name"]
            f1_a = pair["shuf"].get("macro_f1_5")
        else:
            name_a = f"v4-beetle-{short}-base-s{seed}"
            mf = EXPS / name_a / "metrics.json"
            if not mf.exists():
                continue
            f1_a = json.loads(mf.read_text(encoding="utf-8")).get("macro_f1_5")
        r = paired(name_a, pair["real"]["name"], n_boot, seed)
        if not r:
            continue
        deltas.append(r["delta"])
        cis.append(r["ci95"])
        pvals.append(r["p_boot"])
        per_seed.append({"seed": seed, "a_f1": f1_a,
                         "real_f1": pair["real"].get("macro_f1_5"),
                         "delta": r["delta"], "ci95": r["ci95"],
                         "p_boot": r["p_boot"]})
    d = np.asarray(deltas, dtype=float)
    if not len(d):
        return {"status": "no_data", "n_paired": 0, "per_seed": []}
    ci = t_ci(d)
    p_holm = holm_adjust(pvals)
    n_pos_ci = sum(1 for c in cis if c[0] > 0)
    # 严格显著：跨 seed t-CI 不跨 0、多数 seed 答案级 CI 不跨 0、
    # Holm 后中位 p 显著、且幅度超过基线 seed 级噪声。
    sig = bool(ci[0] > 0
               and n_pos_ci >= max(2, len(cis) - 1)
               and float(np.median(p_holm)) < 0.05
               and abs(float(d.mean())) > base_sd)
    return {
        "status": "ok", "n_paired": len(d),
        "mean_delta": round(float(d.mean()), 4),
        "ci95_seed_t": ci,
        "positive_seeds": int((d > 0).sum()),
        "p_holm": p_holm,
        "base_noise_sd": base_sd,
        "per_seed": per_seed,
        "significant": sig,
        # 方向一致性单独记录：n=2 时 t-CI 必然极宽，不能只看显著性
        "direction_consistent": bool((d > 0).all()),
    }


def intermediate_verdict(n_boot: int) -> dict:
    """三层判定：标签语义有信息吗？方法真的有增益吗？合起来能当贡献吗？"""
    rows = read_jsonl(REPORTS / "intermediate.jsonl")
    by = defaultdict(dict)
    for r in rows:
        by[(r.get("split"), r.get("seed"))][r.get("variant")] = r

    # 基线 seed 级噪声，用于判断 real−base 的幅度是否有意义
    noise = {}
    np_path = REPORTS / "v4_numbers.json"
    if np_path.exists():
        nd = json.loads(np_path.read_text(encoding="utf-8"))
        for label, split in [("Beetle / UA", "test_ua"), ("Beetle / UQ", "test_uq")]:
            noise[split] = nd.get("settings", {}).get(label, {}).get(
                "base", {}).get("f1", {}).get("sd", 0.0) or 0.0

    out: dict = {"n_runs": len(rows), "splits": {}, "note": ""}
    for split in ["test_ua", "test_uq"]:
        sd = float(noise.get(split, 0.0))
        sh = collect_pairs(by, split, "shuf", n_boot, sd)
        bs = collect_pairs(by, split, "base", n_boot, sd)
        if sh["n_paired"] == 0:
            out["splits"][split] = {"status": "no_data", "vs_shuf": sh, "vs_base": bs}
            continue
        semantic = bool(sh["direction_consistent"] and sh["n_paired"] >= 2)
        # 方法增益：必须显著优于**未做中间微调的 base**，而不是优于 shuf
        gain = bool(bs.get("status") == "ok" and bs["significant"])
        status = "effect" if (semantic and gain) else (
            "diagnostic_only" if semantic else "no_effect")
        out["splits"][split] = {
            "status": status,
            "semantic_signal": semantic,
            "method_gain": gain,
            "n_paired": sh["n_paired"],
            "mean_delta": sh["mean_delta"],          # 兼容 final_report 的 real−shuf 列
            "ci95_seed_t": sh["ci95_seed_t"],
            "positive_seeds": sh["positive_seeds"],
            "p_holm": sh["p_holm"],
            "per_seed": sh["per_seed"],
            "significant": gain,
            "vs_shuf": sh, "vs_base": bs,
        }

    statuses = [s.get("status") for s in out["splits"].values()]
    if not statuses or all(s == "no_data" for s in statuses):
        out["overall"] = "no_data"
        out["note"] = "step5 未产出任何可配对的 real/shuf run，检查队列 step5 日志。"
    elif all(s == "effect" for s in statuses if s != "no_data"):
        out["overall"] = "effect"
        out["note"] = ("MNLI 中间微调既稳定优于打乱标签对照、又显著超过未做微调的 "
                       "base：knowledge-limited 由观察升级为可操作因果结论，"
                       "可作为全稿正面贡献。")
    elif "diagnostic_only" in statuses:
        out["overall"] = "diagnostic_only"
        out["note"] = (
            "MNLI 标签语义确实携带信息（real 稳定优于 shuffle-labels），但把这份知识"
            "注入 RoBERTa-base 并未超过不做中间微调的基线（real ≈ base）。"
            "shuffle-labels 是人为破坏表示的对照，赢它只能证明对照有效，"
            "**不能包装成方法增益**。该结果是有价值的诊断证据，不是贡献；"
            "全稿仍无可用正面结果，需重定位为评测协议 + 诊断性负结果。")
    else:
        out["overall"] = "no_effect"
        out["note"] = ("real 未稳定优于 shuffle-labels，标签语义对照也未成立；"
                       "全稿零正面结果，需重新评估 Main 命中率。")
    return out


def _pair_row(split: str, p: dict) -> str:
    if p.get("status") != "ok":
        return f"| {split} | 0 | -- | -- | -- | -- | 无数据 |"
    ci = p["ci95_seed_t"]
    return (f"| {split} | {p['n_paired']} | {p['mean_delta']:+.4f} | "
            f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | "
            f"{p['positive_seeds']}/{p['n_paired']} | "
            f"{float(np.median(p['p_holm'])):.3f} | "
            f"{'yes' if p['significant'] else 'no'} |")


def render_intermediate_md(v: dict) -> str:
    lines = [
        "# step5 — MNLI 中间微调：标签语义对照与方法增益判定", "",
        f"**总判定：`{v['overall']}`** — {v['note']}", "",
        f"数据来源：`reports/intermediate.jsonl`（{v['n_runs']} 条）+ v4 base 的 preds。", "",
        "> 口径说明：`real − shuf` 检验 MNLI **标签语义**是否携带信息；"
        "`real − base` 检验中间微调**是否带来方法增益**。"
        "shuffle-labels 是人为破坏表示的对照，赢它不等于方法有效。"
        "只有后者显著，才能把结果写成正面贡献。", "",
        "## 1. real − shuffle-labels（对照是否有效）", "",
        "| 设定 | n | ΔF1 | 95% t-CI (跨 seed) | 正 seed | p_Holm 中位 | 严格显著 |",
        "|---|---|---|---|---|---|---|",
    ]
    for split, s in v["splits"].items():
        lines.append(_pair_row(split, s.get("vs_shuf", {})))
    lines += ["", "## 2. real − base（方法是否真的有用，关键）", "",
              "| 设定 | n | ΔF1 | 95% t-CI (跨 seed) | 正 seed | p_Holm 中位 | 严格显著 |",
              "|---|---|---|---|---|---|---|"]
    for split, s in v["splits"].items():
        lines.append(_pair_row(split, s.get("vs_base", {})))
    lines += ["", "## 3. 逐 seed 明细", "",
              "| 设定 | 对照 | seed | 对照 F1 | real F1 | Δ | 答案级 95% CI |",
              "|---|---|---|---|---|---|---|"]
    for split, s in v["splits"].items():
        for kind in ["vs_shuf", "vs_base"]:
            p = s.get(kind, {})
            for r in p.get("per_seed", []):
                lines.append(
                    f"| {split} | {kind} | {r['seed']} | {r['a_f1']:.4f} | "
                    f"{r['real_f1']:.4f} | {r['delta']:+.4f} | "
                    f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] |")
    lines += ["", "严格显著判据：跨 seed t-CI 下界 > 0 ∧ 多数 seed 答案级 CI 不跨 0 ∧ "
              "Holm 后中位 p < 0.05 ∧ |Δ| 超过 base 的 seed 级 sd。"
              "本步仅 2 seeds，t(1) 临界值 12.7，跨 seed CI 必然很宽，"
              "因此方向一致性与答案级 CI 一并列示，不得只报 p 值。", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- 附录表格
def render_seed_table(rows: list[dict]) -> str:
    lines = [
        "% generated by code/finalize.py : DO NOT EDIT",
        "\\begin{table*}[t]", "  \\centering", "  \\small",
        "  \\begin{tabular}{llcccc}", "  \\toprule",
        "  Run & Backbone & seed & dev F1 & test macro-F1 & inc/con swap \\\\",
        "  \\midrule",
    ]
    for r in sorted(rows, key=lambda x: x.get("name", "")):
        if "macro_f1_5" not in r:
            continue
        name = r.get("name", "").replace("_", "\\_")
        lines.append(
            f"  \\texttt{{{name}}} & {r.get('model', '--')} & {r.get('seed', '--')} & "
            f"{r.get('dev_macro_f1_5', float('nan')):.3f} & {r['macro_f1_5']:.3f} & "
            f"{r.get('inc_con_swap_rate', float('nan')):.3f} \\\\")
    lines += ["  \\bottomrule", "  \\end{tabular}",
              "  \\caption{Per-seed results for every v4 run. Deviations from the "
              "shared protocol are listed in the hyperparameter table below.}",
              "  \\label{tab:app-seeds}", "\\end{table*}", ""]
    return "\n".join(lines)


def render_hparam_table(rows: list[dict]) -> str:
    combos: dict[tuple, list[str]] = defaultdict(list)
    for n in sorted({r.get("name") for r in rows if r.get("name")}):
        p = EXPS / n / "metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        key = tuple(str(m.get(k)) for k in
                    ["max_len", "epochs", "bs", "lr", "device", "deterministic", "dev_frac"])
        combos[key].append(n)
    lines = [
        "% generated by code/finalize.py : DO NOT EDIT",
        "\\begin{table*}[t]", "  \\centering", "  \\small",
        "  \\begin{tabular}{ccccccc l}", "  \\toprule",
        "  max\\_len & epochs & batch & lr & device & deterministic & dev frac & $n$ runs \\\\",
        "  \\midrule",
    ]
    for k, names in sorted(combos.items(), key=lambda x: -len(x[1])):
        lines.append("  " + " & ".join(x.replace("_", "\\_") for x in k)
                     + f" & {len(names)} \\\\")
    lines += ["  \\bottomrule", "  \\end{tabular}",
              "  \\caption{Unique hyperparameter combinations across all v4 runs, "
              "read directly from the per-run \\texttt{metrics.json} files.}",
              "  \\label{tab:app-hparams}", "\\end{table*}", ""]
    return "\n".join(lines)


def render_confusion(name: str, caption: str, label: str) -> str:
    p = EXPS / name / "preds.npz"
    if not p.exists():
        return f"% {name}: no preds.npz\n"
    d = np.load(p)
    y, yh = d["y_true"], d["pred"]
    cm = np.zeros((5, 5), dtype=int)
    for a, b in zip(y, yh):
        if 0 <= a < 5 and 0 <= b < 5:
            cm[int(a), int(b)] += 1
    lines = [
        "% generated by code/finalize.py : DO NOT EDIT",
        "\\begin{table}[t]", "  \\centering", "  \\small",
        "  \\begin{tabular}{l" + "r" * 5 + "}", "  \\toprule",
        "  true $\\backslash$ pred & " + " & ".join(
            f"\\textsc{{{x[:4]}}}" for x in LABELS) + " \\\\", "  \\midrule",
    ]
    for i, lab in enumerate(LABELS):
        lines.append(f"  \\textsc{{{lab}}} & " + " & ".join(str(v) for v in cm[i]) + " \\\\")
    lines += ["  \\bottomrule", "  \\end{tabular}",
              f"  \\caption{{{caption}}}", f"  \\label{{{label}}}",
              "\\end{table}", ""]
    return "\n".join(lines)


def build_appendix(rows: list[dict]) -> list[str]:
    if not TABLES.is_dir():
        TABLES.mkdir(parents=True)
    made = []
    specs = [
        ("appendix_seeds.tex", render_seed_table(rows)),
        ("appendix_hparams.tex", render_hparam_table(rows)),
        ("appendix_confusion_base.tex", render_confusion(
            "v4-beetle-ua-base-s0",
            "Five-way confusion matrix, RoBERTa-base, Beetle/UA, seed 0. "
            "The incomplete/contradictory block is the focus of this paper.",
            "tab:app-cm-base")),
        ("appendix_confusion_mnli.tex", render_confusion(
            "v4-beetle-ua-large-mnli-s0",
            "Five-way confusion matrix, RoBERTa-large-MNLI, Beetle/UA, seed 0.",
            "tab:app-cm-mnli")),
    ]
    for name, text in specs:
        (TABLES / name).write_text(text, encoding="utf-8")
        made.append(name)
    return made


# ---------------------------------------------------------------- 最终报告
def final_report(v: dict, numbers: dict, appendix: list[str]) -> str:
    main = numbers.get("settings", {})
    paired = numbers.get("paired", [])
    n_sig = sum(1 for p in paired if p.get("significant"))
    lines = [
        "# FINAL REPORT — v4 全队列结果（自动生成）", "",
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", "",
        "## 1. 一句话结论", "",
        f"- 主干对照：{len(paired)} 组配对比较中 **{n_sig} 组**通过三重显著判据。",
        f"- step5 因果对照：**`{v['overall']}`** — {v['note']}", "",
        "## 2. 主表（均值 ± sd）", "",
        "| 设定 | 系统 | macro-F1 | inc/con swap | n |", "|---|---|---|---|---|",
    ]
    for label, systems in main.items():
        for sysname, vals in systems.items():
            f1 = vals.get("f1", {}) if isinstance(vals, dict) else {}
            if not f1.get("n"):
                continue
            sw = vals.get("swap", {})
            sd = f1.get("sd")
            lines.append(
                f"| {label} | {sysname} | {f1['mean']:.4f}"
                + (f" ± {sd:.4f}" if sd is not None else "")
                + f" | {sw.get('mean', float('nan')):.4f} | {f1['n']} |")
    lines += ["", "## 3. 配对比较（相对 base）", "",
              "| 设定 | 系统 | ΔF1 | 95% CI | p_Holm | 显著 |", "|---|---|---|---|---|---|"]
    for p in paired:
        ci = p["ci95_seed_t"]
        lines.append(
            f"| {p['corpus']}/{p['split']} | {p['system']} | {p['mean_delta']:+.4f} | "
            f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | {p.get('p_holm', 1):.3f} | "
            f"{'yes' if p.get('significant') else 'no'} |")
    def fmt(p: dict) -> str:
        if p.get("status") != "ok":
            return "--"
        ci = p["ci95_seed_t"]
        return f"{p['mean_delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"

    step5 = ["| 设定 | real − shuf | real − base | 语义信号 | 方法增益 | 判定 |",
             "|---|---|---|---|---|---|"]
    for split, s in v.get("splits", {}).items():
        if s.get("status") == "no_data":
            step5.append(f"| {split} | -- | -- | -- | -- | 无数据 |")
        else:
            step5.append(
                f"| {split} | {fmt(s.get('vs_shuf', {}))} | {fmt(s.get('vs_base', {}))} | "
                f"{'yes' if s.get('semantic_signal') else 'no'} | "
                f"{'yes' if s.get('method_gain') else 'no'} | {s['status']} |")
    lines += ["", "## 4. step5 明细（两个对照不可混同）", "",
              *step5, "",
              "只有 `real − base` 显著才算方法贡献；赢 `shuffle-labels` 只证明对照有效。"
              "逐 seed 与答案级 CI 见 `reports/intermediate_verdict.md`。", "",
              "## 5. 附录与投稿包", "",
              "自动生成：" + ", ".join(f"`reports/tables/{x}`" for x in appendix), "",
              "表格已由 `code/sync_tables.py` 同步到 `paper/tables/`。", "",
              "## 6. 待人工决定", "",
              "1. 按本报告重写 `paper/main.tex` 摘要 / Intro / Results / Conclusion"
              "（当前仍是 v3 的 +4.3 旧稿，顶部有禁用标注）。",
              "2. 是否重跑 `v4-beetle-ua-large-s3`（训练崩坏，dev F1 0.3044）。",
              "3. 是否补跑本地 Qwen2.5-1.5B 基线（配置已齐，冒烟未验证）。",
              "4. TeX 编译与 8 页验证、Responsible NLP checklist、匿名代码包。", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    t0 = time.time()
    print("[finalize] start", flush=True)
    rows = read_jsonl(REPORTS / "v4_main.jsonl")

    # 1) 最终表格；若高重采样数被系统杀掉，自动降级
    ok = run("v4_numbers.py", "--n-boot", str(args.n_boot),
             fallback=["--n-boot", "2000"])
    run("sync_tables.py")

    numbers_path = REPORTS / "v4_numbers.json"
    numbers = json.loads(numbers_path.read_text(encoding="utf-8")) if numbers_path.exists() else {}

    # 2) step5 因果判定
    try:
        v = intermediate_verdict(args.n_boot)
    except Exception as e:                       # 收尾脚本不能因单个环节崩掉
        v = {"overall": "error", "note": f"{type(e).__name__}: {e}",
             "splits": {}, "n_runs": 0}
        print(f"[finalize][WARN] intermediate_verdict failed: {e}", flush=True)
    (REPORTS / "intermediate_verdict.md").write_text(
        render_intermediate_md(v), encoding="utf-8")
    (REPORTS / "intermediate_verdict.json").write_text(
        json.dumps(v, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3) 附录
    try:
        appendix = build_appendix(rows)
        run("sync_tables.py")
    except Exception as e:
        appendix = []
        print(f"[finalize][WARN] appendix failed: {e}", flush=True)

    # 4) 报告与机器可读摘要
    (REPORTS / "FINAL_REPORT.md").write_text(
        final_report(v, numbers, appendix), encoding="utf-8")
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "tables_ok": ok,
        "v4_runs": len(rows),
        "paired_comparisons": len(numbers.get("paired", [])),
        "significant_comparisons": sum(1 for p in numbers.get("paired", [])
                                       if p.get("significant")),
        "step5_overall": v["overall"],
        "step5_note": v["note"],
        "appendix_files": appendix,
        "outputs": ["reports/FINAL_REPORT.md", "reports/intermediate_verdict.md",
                    "reports/tables/v4_main.tex", "reports/tables/v4_paired.tex"],
    }
    (REPORTS / "finalize_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[finalize] DONE " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
