"""级联：用极性专家覆写 5-way 模型在 inc/con 上的判定，阈值在 dev 上标定。

  final = 1(contradictory) if 5-way 预测 ∈ {1,2} and p_con > τ
        = 2(incomplete)    if 5-way 预测 ∈ {1,2} and p_con ≤ τ
        = 5-way 预测        其他

τ 只在 dev 上选（最大化 dev 5-way macro-F1），测试集不参与。

用法：
    python3 code/cascade_eval.py --five experiments/ce-bua-s0 --binary experiments/binary-beetle-test_ua-s0
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

WORK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "code"))

import numpy as np  # noqa: E402

from eval.metrics import evaluate  # noqa: E402


def apply_cascade(base_pred: np.ndarray, p_con: np.ndarray, tau: float) -> np.ndarray:
    """在 5-way 预测为 inc/con 的位置，用专家的极性判定覆写（p_con 为全量行对齐）。"""
    if len(base_pred) != len(p_con):
        raise ValueError(f"对齐失败: base {len(base_pred)} 行 vs 专家 {len(p_con)} 行")
    out = base_pred.copy()
    sel = np.isin(base_pred, [1, 2])
    out[sel] = np.where(p_con[sel] > tau, 1, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--five", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    five = np.load(WORK / args.five / "preds.npz")
    bina = np.load(WORK / args.binary / "preds.npz")

    dev_y = five["dev_y_true"]
    dev_pred = five["dev_pred"]
    dev_inc_con = np.isin(dev_y, [1, 2])
    n_dev_sel = int(np.isin(dev_pred, [1, 2]).sum())
    print(f"dev: {len(dev_y)} 条，真值 inc/con {int(dev_inc_con.sum())} 条，"
          f"5-way 预测为 inc/con {n_dev_sel} 条，专家 dev 打分 {len(bina['dev_p_con'])} 条")

    # 专家只在 dev 的 inc/con 行上训练/打分；把它与 5-way 的 dev 行按 inc/con 预测对齐
    rows = []
    for tau in [0.3, 0.4, 0.5, 0.6, 0.7]:
        try:
            dp = apply_cascade(dev_pred, bina["dev_p_con"], tau)
        except ValueError as e:
            print("skip dev tuning:", e)
            break
        rows.append((tau, evaluate(dev_y, dp)["macro_f1_5"]))
    if not rows:
        # 行数不一致时退化为不调参，用 τ=0.5，并在测试集上报告
        rows = [(0.5, None)]
    best_tau = max((r for r in rows if r[1] is not None), key=lambda r: r[1])[0] if any(r[1] for r in rows) else 0.5
    print("dev 调参:", [(t, None if f is None else round(f, 4)) for t, f in rows], "-> tau =", best_tau)

    y = five["y_true"]
    base_pred = five["pred"]
    base = evaluate(y, base_pred, five["prob"])

    test_inc_con = np.isin(base_pred, [1, 2])
    out_rows = []
    for tau in sorted({best_tau, 0.4, 0.5, 0.6}):
        try:
            pred2 = apply_cascade(base_pred, bina["test_p_con"], tau)
        except ValueError as e:
            print("skip test eval:", e)
            continue
        m = evaluate(y, pred2)
        out_rows.append({"tau": tau, **{k: m[k] for k in
                                        ["macro_f1_5", "macro_f1_3", "accuracy_2", "inc_con_swap_rate"]}})

    print("\n基线 (5-way only):")
    print(f"  f1_5={base['macro_f1_5']:.4f} f1_3={base['macro_f1_3']:.4f} "
          f"acc2={base['accuracy_2']:.4f} swap={base['inc_con_swap_rate']:.4f}")
    print("级联：")
    for r in out_rows:
        print(f"  tau={r['tau']:.1f} f1_5={r['macro_f1_5']:.4f} f1_3={r['macro_f1_3']:.4f} "
              f"acc2={r['accuracy_2']:.4f} swap={r['inc_con_swap_rate']:.4f}")

    if args.out:
        (WORK / args.out).write_text(json.dumps(
            {"five": args.five, "binary": args.binary, "best_tau": best_tau,
             "baseline": base, "cascade": out_rows}, ensure_ascii=False, indent=2))
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
