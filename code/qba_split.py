"""Question partitions for selection, source calibration and evaluation."""
import numpy as np


def split_source(train, test, split, seed, dev_frac=.1, cal_frac=.1):
    if not (0 < dev_frac < 1 and 0 <= cal_frac < 1 - dev_frac):
        raise ValueError('Invalid validation or calibration fraction')
    # The official Beetle UQ partition reuses two training question strings.
    eligible = train
    if cal_frac and split != 'test_ua':
        eligible = train[~train.question.isin(test.question)]
    qs = eligible.question.unique()
    nv = max(1, int(len(qs) * dev_frac))
    nc = max(1, int(len(qs) * cal_frac)) if cal_frac else 0
    if nv + nc >= len(qs):
        raise ValueError('Too few questions for a nonempty training partition')
    choice = np.random.default_rng(seed).choice(qs, nv + nc, replace=False)
    def rows(questions):
        return eligible[eligible.question.isin(questions)].reset_index(drop=True)
    tr = eligible[~eligible.question.isin(choice)].reset_index(drop=True)
    val = rows(choice[:nv])
    cal = rows(choice[nv:]) if nc else val
    return tr, val, cal
