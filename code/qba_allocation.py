"""Compare global thresholds with fixed top-k on the frozen QBA runs.
Run after qba_verify_strict.py. No training or raw student text is exported.
"""
import csv
from types import SimpleNamespace
import itertools
import json
from fractions import Fraction

import numpy as np
from qba_audit import FILES, OUT, REPS, SEED, SETTINGS, SYSTEMS, archive
from qba_core import (Run, conformal_sets, hit, holm, interval, log_power,
                      tail_p, threshold, topk, weighted_budget)



def read(name):
    with archive(name + '/preds.npz') as z:
        y = z['y_true']
        g = np.unique(z['question'], return_inverse=True)[1]
        return Run(z['prob'].astype(float), y, g, z['dev_prob'].astype(float), z['dev_y_true'])


def grading(ds, sp, n):
    prefix = f'v4-{ds}-{sp}-'
    models = {'Base': [read(prefix + f'base-s{i}-strict') for i in range(n)]}
    for m in SYSTEMS[1:]:
        name = f'Qwen2.5-{m}-Instruct'
        folder = f'scientsbank_ud_llm-{name}' if sp == 'ud' else f'llmprob-{name}-{ds}-test_{sp}'
        models[m] = [read(folder)]
    models['Archived'] = [read(prefix + f'base-s{i}') for i in range(n)]
    if ds == 'beetle':
        models['NLI'] = [read(prefix + f'large-mnli-s{i}') for i in range(n)]
        models['LoRA'] = [read(f'llmprob-Qwen2.5-7B-Instruct-beetle-test_{sp}-ce_lora-beetle-s0')]
        if sp == 'uq':
            for frac in ('050', '065'):
                models[frac] = [read(f'cap-beetle-uq-f{frac}-s{i}') for i in range(n)]
    return models


def external():
    mohler = {}
    for m, tag in zip(SYSTEMS, ('RoB-base', '1p5B', '7B')):
        mohler[m] = []
        for seed in range(5 if m == 'Base' else 1):
            with archive(f'mohler_cv/aggregated_{tag}_s{seed}/preds.npz') as z:
                p, y = z['prob'], z['y_true']
                g = np.unique(z['question'], return_inverse=True)[1]
            parts = []
            for fold in range(5):
                name = f'fold{fold}_s{seed}' if m == 'Base' else f'llm_{m}_fold{fold}'
                with archive(f'mohler_cv/{name}/preds.npz') as z:
                    preds, labels = z['prob'].astype(float), z['y_true']
                    parts.append((preds, labels, conformal_sets(preds, z['dev_prob'].astype(float), z['dev_y_true'])))
            pp, yy, cp = map(np.concatenate, zip(*parts))
            np.testing.assert_array_equal(p, pp)
            np.testing.assert_array_equal(y, yy)
            # No single calibration set exists for pooled out-of-fold predictions.
            mohler[m].append((SimpleNamespace(p=p, y=y, group=g), cp))
    yield 'Mohler', mohler
    with archive('mnli_genre/probs.npz') as z:
        rng = np.random.default_rng(20261112)
        a = np.sort(rng.choice(len(z['Ym']), 2000, replace=False))[:200]
        b = np.sort(rng.choice(len(z['Yx']), 2000, replace=False))
        g = np.arange(len(b))
        r = Run(z['Px'][b].astype(float), z['Yx'][b], g, z['Pm'][a].astype(float), z['Ym'][a])
    mnli = {'NLI': [(r, r.sets())]}
    for m in SYSTEMS[1:]:
        with archive(f'mnli_llm-Qwen2.5-{m}-Instruct/preds.npz') as z:
            r = Run(z['prob'].astype(float), z['y_true'], g, z['dev_prob'].astype(float), z['dev_y_true'])
            mnli[m] = [(r, r.sets())]
    yield 'MNLI', mnli


def exact_curve(r):
    """Coverage at every possible integer slot count, including the empty allocation."""
    scores = np.sort(r.p.ravel())
    # Including a gold label requires retaining the whole equal-score block.
    cost = len(scores) - np.searchsorted(scores, hit(r.p, r.y), side='left')
    return np.bincount(cost, minlength=len(scores) + 1).cumsum() / len(r.y)


def risk(sets, y):
    size = sets.sum(1)
    one = size == 1
    wrong = one & ~hit(sets, y)
    return np.r_[np.bincount(size, minlength=sets.shape[1] + 1), wrong.sum()]


def risk_row(counts):
    h, wrong = counts[:-1], counts[-1]
    n = h.sum()
    return dict(total=int(n), single_n=int(h[1]), single_wrong=int(wrong),
                single_risk=wrong / h[1] if h[1] else None, review=1-h[1]/n,
                error_mass=wrong/n, above2=h[3:].sum()/n,
                **{f'size{i}': v/n for i, v in enumerate(h)})


def analyze(label, models, ref):
    first = next(iter(models.values()))[0][0]
    n, K = first.p.shape
    G = int(first.group.max()+1)
    w = None if label == 'MNLI' else np.random.default_rng(SEED).multinomial(G, np.full(G, 1/G), size=REPS)
    metrics, risks, curves, pairs = [], [], [], []
    draws, point = {}, {}
    for name, pieces in models.items():
        runs = [r for r,_ in pieces]
        meta = dict(split=label, model=name, seeds=len(runs), n=n)
        for r in runs:
            np.testing.assert_array_equal(r.group, first.group)
            np.testing.assert_array_equal(r.y, first.y)
        curve = np.mean([exact_curve(r) for r in runs], axis=0)
        b90 = np.flatnonzero(curve >= .90 - 1e-14)[0]/n
        area = curve[n:-1].mean()
        for j in range(20*K + 1):
            curves.append(dict(**meta, B=j/20, coverage=curve[j*n//20]))
        for policy, masks in [('LAC', [c for _,c in pieces]), ('B2', [r.p >= threshold(r.p) for r in runs])]:
            counts = np.sum([risk(s, first.y) for s in masks], axis=0)
            risks.append(dict(**meta, policy=policy, **risk_row(counts)))
        for k in range(1, min(K, 3)+1):
            a = np.stack([hit(r.p >= threshold(r.p,k),r.y) for r in runs])
            t = np.stack([topk(r.p,r.y,k) for r in runs])
            np.testing.assert_allclose(a.mean(), curve[k*n])
            won, lost = (a & ~t).mean(), (t & ~a).mean()
            row = dict(**meta, k=k, fixed=t.mean(), adaptive=a.mean(), gained=won, lost=lost,
                       gain=won-lost, area_1_K=area, B90=b90,
                       mean_size=np.mean([(r.p >= threshold(r.p,k)).sum(1).mean() for r in runs]))
            point[name,k] = np.array([row['fixed'],row['adaptive'],row['gain']])
            if w is not None:
                g = first.group
                fixed = (w @ np.bincount(g, weights=t.mean(0))) / (w @ np.bincount(g))
                adaptive = np.mean([weighted_budget(r,w,k) for r in runs], axis=0)
                diff = adaptive-fixed
                draws[name,k] = np.stack([fixed,adaptive,diff])
                row['low'], row['high'] = interval(diff)
                row['tail'] = tail_p(diff)
            if k == 2 and name in ref:
                np.testing.assert_allclose([row['fixed'],row['adaptive']], [ref[name]['top'],ref[name]['budget']])
                if 'top_gain_ci' in ref[name]:
                    np.testing.assert_allclose([row['low'],row['high']],ref[name]['top_gain_ci'],atol=1e-12)
            metrics.append(row)
    for a,b in itertools.combinations(list(models)[:3],2):
        for k in range(1,4):
            row = dict(split=label, a=a, b=b, k=k)
            for j,key in enumerate(('fixed','adaptive','gain')):
                row[key] = point[a,k][j] - point[b,k][j]
                if w is not None:
                    d = draws[a,k][j]-draws[b,k][j]
                    row[key+'_low'],row[key+'_high'] = interval(d)
                    row[key+'_tail'] = tail_p(d)
            pairs.append(row)
    return metrics, risks, curves, pairs


def check_scale(label, name, r, seed):
    lp, lc = log_power(r.p,32), log_power(r.cal,32)
    stable = conformal_sets(lp,lc,r.cy)
    # A second evaluation avoids both logarithms and the subtraction from one.
    def power(x):
        z = (x/x.max(1,keepdims=True))**32
        return z / z.sum(1,keepdims=True)
    direct = conformal_sets(power(r.p),power(r.cal),r.cy)
    naive = conformal_sets(-(1-np.exp(lp)), -(1-np.exp(lc)), r.cy)
    # Binary floats are dyadic. A common denominator cancels within a row.
    def integers(row):
        fractions = [float(x).as_integer_ratio() for x in row]
        denominator = max(b for _, b in fractions)
        return [(a * (denominator // b))**32 for a,b in fractions]
    gold = []
    for x,y in zip(r.cal,r.cy):
        vals = integers(x)
        gold.append(Fraction(vals[y],sum(vals)))
    rank = (9 * (len(gold)+1)+9)//10
    cut = sorted(gold, reverse=True)[rank-1] if rank <= len(gold) else Fraction(0)
    exact = []
    for x in r.p:
        vals = integers(x)
        bound = cut.numerator * sum(vals)
        exact.append([v * cut.denominator >= bound for v in vals])
    np.testing.assert_array_equal(stable,exact)
    np.testing.assert_array_equal(stable,direct)
    np.testing.assert_array_equal(topk(lp,r.y),topk(r.p,r.y))
    return dict(split=label, model=name, seed=seed, stable_cov=hit(stable,r.y).mean(),
                stable_size=stable.sum(1).mean(), naive_size=naive.sum(1).mean(),
                rounded_cal_gold=int(np.sum(1-np.exp(hit(lc,r.cy)) == 1)), ncal=len(r.cy),
                changed_sets=int(np.any(stable!=naive,axis=1).sum()), direct_disagreements=int((stable!=direct).sum()))


def save(name, rows):
    with (OUT / (name+'.csv')).open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    FILES.clear()
    strict = json.loads((OUT/'audit-strict.json').read_text('utf8'))
    old = json.loads((OUT/'audit.json').read_text('utf8'))
    outputs = {key: [] for key in ['allocation','risk','all_curves','contrasts']}
    scales = []
    def collect(label, models, ref):
        for out, rows in zip(outputs.values(), analyze(label, models, ref)):
            out.extend(rows)
    for label,ds,sp,n in SETTINGS:
        runs = grading(ds,sp,n)
        for m,items in runs.items():
            for i,r in enumerate(items):
                scales.append(check_scale(label,m,r,i))
        refs = dict(strict['settings'][label]['systems'], Archived=old['settings'][label]['systems']['Base'])
        collect(label, {m:[(r,r.sets()) for r in rs] for m,rs in runs.items()}, refs)
    for label,models in external():
        collect(label,models,old['external'][label])
    known = {**old['inputs'],**strict['inputs']}
    for path,digest in FILES.items():
        if path in known and digest != known[path]:
            raise ValueError(f'Input changed since audit: {path}')
    main_labels = {s[0] for s in SETTINGS}
    primary = [r for r in outputs['allocation'] if r['split'] in main_labels and r['model'] in SYSTEMS]
    for k in (1,2,3):
        for rows, keys in [(primary,['']), (outputs['contrasts'],['fixed_','adaptive_','gain_'])]:
            family = [r for r in rows if r['split'] in main_labels and r['k']==k]
            assert len(family)==12
            for key in keys:
                for row,p in zip(family,holm([r[key+'tail'] for r in family])):
                    row[key+'holm12']=p
    for name,rows in outputs.items():
        save(name,rows)
    save('scale_check',scales)
    (OUT/'allocation_inputs.json').write_text(json.dumps(FILES,indent=2),encoding='utf8')
    from qba_render import table, f, ci, fmt_p
    rows, safety = [], []
    for r in primary:
        if r['k']!=2:
            continue
        prefix = [r['split'] if r['model']=='Base' else '', r['model']]
        rows.append(prefix+[f(r['gained']),f(r['lost']),f(r['gain']),ci([r['low'],r['high']]),
                            fmt_p(r['holm12']),f(r['area_1_K']),f(r['B90'])])
        riskrows = [a for a in outputs['risk'] if (a['split'],a['model'])==(r['split'],r['model'])]
        cp,b = riskrows
        safety.append(prefix+[str(cp['single_n']),f(cp['single_risk']),str(b['single_n']),f(b['size1']),f(b['single_risk']),
                              f(b['error_mass']), f(b['above2']),f(b['review'])])
    table('qcomparisons', [[r['split'] if r['a']=='Base' and r['b']=='1.5B' else '', r['a']+' $-$ '+r['b'],
           f(r['fixed']),ci([r['fixed_low'],r['fixed_high']]),fmt_p(r['fixed_holm12']),
           f(r['gain']),ci([r['gain_low'],r['gain_high']]),fmt_p(r['gain_holm12'])]
           for r in outputs['contrasts'] if r['split'] in main_labels and r['k']==2])
    table('gains',rows)
    table('safety',safety)
    def rounded(x):
        return f(x) if abs(x)>=0.0005 or x==0 else f'{x:.4f}'
    table('integer',[[r['split'] if r['model']=='Base' else '',r['model']]+[rounded(a[key]) for a in primary
         if (a['split'],a['model'])==(r['split'],r['model']) for key in ('fixed','adaptive','gain')]
         for r in primary if r['k']==2])
    print('Verified scaling and alignment:',len(scales),'runs;',len(outputs['allocation']),'model-budget rows')


if __name__ == '__main__':
    main()
