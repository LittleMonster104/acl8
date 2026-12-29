"""Label-free set construction and question-level inference for QBA."""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from conformal_baseline import qhat


def log_power(p, gamma):
    if gamma <= 0 or not np.isfinite(gamma):
        raise ValueError('Expected a finite positive exponent')
    with np.errstate(divide='ignore'):
        z = gamma * np.log(np.asarray(p, dtype=np.float64))
    return z - logsumexp(z, axis=1, keepdims=True)


def conformal_sets(scores, cal_scores, cal_y, alpha=0.1):
    """Larger scores are more plausible. Avoid cancellation in 1 - p."""
    cutoff = -qhat(-cal_scores[np.arange(len(cal_y)), cal_y], alpha)
    return scores >= cutoff


def threshold(scores, budget=2):
    """Smallest feasible attained score. A boundary tie is kept or dropped whole."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or not scores.size or not 0 <= budget <= scores.shape[1]:
        raise ValueError('Expected a nonempty score matrix and 0 <= B <= K')
    slots = int(np.floor(np.nextafter(len(scores) * budget, np.inf)))
    if slots == scores.size:
        return scores.min()
    last_excluded = np.partition(scores.ravel(), scores.size - slots - 1)[scores.size - slots - 1]
    feasible = scores[scores > last_excluded]
    return feasible.min() if feasible.size else np.inf


def hit(sets, y):
    return sets[np.arange(len(y)), y]


def topk(p, y, k=2):
    return (np.argsort(-p, axis=1, kind='stable')[:, :k] == y[:, None]).any(axis=1)


@dataclass
class Run:
    p: np.ndarray
    y: np.ndarray
    group: np.ndarray
    cal: np.ndarray
    cy: np.ndarray

    def __post_init__(self):
        for p, y in ((self.p, self.y), (self.cal, self.cy)):
            if (p.shape != (len(y), self.p.shape[1]) or y.ndim != 1 or not len(y)
                    or not np.isfinite(p).all() or (p < 0).any()
                    or not np.allclose(p.sum(1), 1, atol=1e-5)
                    or (y < 0).any() or (y >= p.shape[1]).any()):
                raise ValueError('Invalid probability or label array')
        if not np.array_equal(np.unique(self.group), np.arange(self.group.max() + 1)) or len(self.group) != len(self.y):
            raise ValueError('Groups must be consecutive integers starting at zero')

    def sets(self):
        return conformal_sets(self.p, self.cal, self.cy)

    def subset(self, mask):
        group = np.unique(self.group[mask], return_inverse=True)[1]
        return Run(self.p[mask], self.y[mask], group, self.cal, self.cy)


def oof(run):
    sets = np.empty_like(run.p, dtype=bool)
    for g in np.unique(run.group):
        mask = run.group == g
        sets[mask] = run.p[mask] >= threshold(run.p[~mask])
    return sets


def group_sums(values, group):
    return np.bincount(group, weights=values)


def weighted_budget(run, weights, budget=2):
    """Exact re-thresholding for each row of question multiplicities.

    In descending score order, binary-search the last complete tie block
    fitting the budget. Prefix arrays count labels and hits per question.
    """
    p, y, g = run.p, run.y, run.group
    n, k = p.shape
    order = np.argsort(-p.ravel(), kind='stable')
    ends = np.r_[0, np.flatnonzero(np.diff(p.ravel()[order])) + 1, n * k]
    q = g[order // k]
    gold = (order % k == y[order // k])
    bins = np.arange(g.max() + 1)
    def prefixes(mask):
        out = np.zeros((len(order) + 1, len(bins)), dtype=np.int32)
        out[1:] = (q[:, None] == bins) & mask
        np.cumsum(out, axis=0, out=out)
        return out[ends]
    count = prefixes(True)
    total = np.sum(weights * np.bincount(g), axis=1)
    lo = np.zeros(len(weights), dtype=int)
    hi = np.full(len(weights), len(ends), dtype=int)
    while np.any(hi - lo > 1):
        mid = (lo + hi) // 2
        feasible = (weights * count[mid]).sum(1) <= budget * total + 1e-10
        lo, hi = np.where(feasible, mid, lo), np.where(feasible, hi, mid)
    covered = prefixes(gold[:, None])
    return (weights * covered[lo]).sum(1) / total


def boot_runs(runs, weights):
    out = []
    for r in runs:
        n = (weights * np.bincount(r.group)).sum(1)
        marginal = (weights * group_sums(hit(r.sets(), r.y), r.group)).sum(1) / n
        fixed = (weights * group_sums(topk(r.p, r.y), r.group)).sum(1) / n
        out.append(np.column_stack((marginal, weighted_budget(r, weights), fixed)))
    return np.stack(out)


def interval(draws):
    return np.quantile(draws, [.025, .975]).tolist()


def tail_p(draws):
    # A smoothed two-sided bootstrap tail area, not a permutation p-value.
    count = min((draws >= 0).sum(), (draws <= 0).sum())
    return min(1., 2 * (count + 1) / (len(draws) + 1))


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(np.asarray(values)[order] * np.arange(len(values), 0, -1)))
    return adjusted
