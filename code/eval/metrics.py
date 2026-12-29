"""评价指标：5-way / 3-way / 2-way，逐类 F1、混淆矩阵、ECE、bootstrap 置信区间。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from cgap.data import LABEL_3WAY, LABELS

PRESENT = list(range(5))


def _macro(y_true, y_pred, labels):
    labels = [l for l in labels if l in set(y_true) | set(y_pred)]
    if not labels:
        return float("nan")
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def evaluate(y_true, y_pred, y_prob=None) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "n": int(len(y_true)),
        "macro_f1_5": _macro(y_true, y_pred, PRESENT),
        "macro_f1_present": _macro(y_true, y_pred, PRESENT),
        "accuracy_5": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": {},
        "confusion": confusion_matrix(y_true, y_pred, labels=PRESENT).tolist(),
    }
    for lid in PRESENT:
        if lid in set(y_true) | set(y_pred):
            out["per_class_f1"][LABELS[lid]] = round(
                float(f1_score(y_true == lid, y_pred == lid, zero_division=0)), 4
            )
    t3 = [LABEL_3WAY[int(v)] for v in y_true]
    p3 = [LABEL_3WAY[int(v)] for v in y_pred]
    out["macro_f1_3"] = _macro(t3, p3, sorted(set(t3) | set(p3)))
    out["accuracy_2"] = float(accuracy_score([v == 0 for v in y_true], [v == 0 for v in y_pred]))
    out["confusion_3"] = confusion_matrix(
        t3, p3, labels=["correct", "contradictory", "incorrect"]
    ).tolist()

    # 关键混淆：incomplete(2) <-> contradictory(1)
    inc_as_con = int(((y_true == 2) & (y_pred == 1)).sum())
    con_as_inc = int(((y_true == 1) & (y_pred == 2)).sum())
    denom = max(int((y_true == 2).sum() + (y_true == 1).sum()), 1)
    out["inc_con_swap_rate"] = round((inc_as_con + con_as_inc) / denom, 4)

    if y_prob is not None:
        out["ece"] = round(ece(y_true, np.asarray(y_prob)), 4)
    return out


def ece(y_true, y_prob, n_bins: int = 10) -> float:
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y_true)
    err = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        acc = float((pred[m] == y_true[m]).mean())
        err += m.sum() / total * abs(acc - float(conf[m].mean()))
    return float(err)


def bootstrap_ci(y_true, y_pred, metric: str = "macro_f1_5", n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if metric == "macro_f1_5":
            vals.append(_macro(y_true[idx], y_pred[idx], PRESENT))
        else:
            vals.append(float(accuracy_score(y_true[idx] == 0, y_pred[idx] == 0)))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def _metric_value(y_true, y_pred, metric: str) -> float:
    if metric == "macro_f1_5":
        return _macro(y_true, y_pred, PRESENT)
    if metric == "accuracy_5":
        return float(accuracy_score(y_true, y_pred))
    if metric == "inc_con_swap_rate":
        denom = max(int(((y_true == 1) | (y_true == 2)).sum()), 1)
        num = int(((y_true == 1) & (y_pred == 2)).sum()
                  + ((y_true == 2) & (y_pred == 1)).sum())
        return num / denom
    raise ValueError(f"unsupported metric: {metric}")


def paired_bootstrap_delta(y_true, pred_a, pred_b, metric: str = "macro_f1_5",
                           n_boot: int = 10000, seed: int = 0) -> dict:
    """答案级配对 bootstrap：同一组重采样索引同时作用于两个系统，估计 (b - a) 的 95% CI。

    PROTOCOL.md §5 要求系统间比较用配对 bootstrap；本函数是该协议的实现。
    p_boot 是双侧的经验符号翻转比例（delta 分布跨 0 的比例），不是置换检验 p 值，
    论文中应注明口径。
    """
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("y_true / pred_a / pred_b 长度不一致，无法配对")
    n = len(y_true)
    rng = np.random.default_rng(seed)
    a = _metric_value(y_true, pred_a, metric)
    b = _metric_value(y_true, pred_b, metric)
    deltas = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[k] = (_metric_value(y_true[idx], pred_b[idx], metric)
                     - _metric_value(y_true[idx], pred_a[idx], metric))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2.0 * min(float((deltas <= 0).mean()), float((deltas >= 0).mean()))
    return {
        "metric": metric, "n": n, "n_boot": n_boot, "seed": seed,
        "a": round(float(a), 4), "b": round(float(b), 4),
        "delta": round(float(b - a), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_boot": round(float(min(1.0, p)), 4),
        "significant": bool(lo > 0 or hi < 0),
    }


def holm_adjust(pvals) -> list[float]:
    """Holm step-down 校正，返回与输入同序、已单调化的校正后 p 值。"""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * float(p[i]))
        adj[i] = min(1.0, running)
    return [round(float(v), 4) for v in adj]
