"""Verify the 16 strict CUDA runs and compare with the archived QBA audit."""
import argparse
import hashlib
import itertools
import json

import numpy as np

from eval.metrics import evaluate
from qba_audit import EXP, OUT, ROOT, SETTINGS, SYSTEMS, load, read_run, summary
from qba_core import Run
from qba_split import split_source


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(name, ds, sp, seed, train, test):
    folder = EXP / name
    meta = read_json(folder / 'metrics.json')
    tr, val, cal = split_source(train, test, 'test_' + sp, seed)
    expected = dict(corpus=ds, split='test_' + sp, model_name='roberta-base', mode='ce',
                    context='none', seed=seed, split_seed=seed, dev_frac=.1, cal_frac=.1,
                    independent_calibration=True, train_frac=1., device='cuda', epochs=6,
                    max_len=96 if ds == 'beetle' else 144, bs=16, lr=2e-5, deterministic=False,
                    n_train_rows=len(tr), n_dev_rows=len(val), n_cal_rows=len(cal), n=len(test))
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'{name}: expected {key}={value}, got {meta.get(key)}')
    parts = dict(train=tr, validation=val, calibration=cal, test=test)
    if read_json(folder / 'splits.json') != {k: p.uid.astype(str).tolist() for k, p in parts.items()}:
        raise ValueError(f'{name}: partition UID/order mismatch')
    for key, p in parts.items():
        if p.empty or not p.uid.is_unique:
            raise ValueError(f'{name}: empty partition or duplicate ID in {key}')
    for a, b in itertools.combinations(parts, 2):
        if parts[a].uid.isin(parts[b].uid).any():
            raise ValueError(f'{name}: shared IDs between {a} and {b}')
        if sp != 'ua' or 'test' not in (a, b):
            if parts[a].question.isin(parts[b].question).any():
                raise ValueError(f'{name}: shared questions between {a} and {b}')
    g = np.unique(test.question, return_inverse=True)[1]
    run = read_run(name, test.label.to_numpy(), g, cal.label, test.question)
    with np.load(folder / 'preds.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['cal_uid'], cal.uid)
        np.testing.assert_array_equal(z['cal_question'], cal.question)
        for key, p in [('pred', run.p), ('dev_pred', run.cal)]:
            if p.shape[1] != 5:
                raise ValueError(f'{name}: expected five classes')
            np.testing.assert_array_equal(z[key], p.argmax(1))
        for key, value in evaluate(run.y, z['pred'], z['prob']).items():
            if meta[key] != value:
                raise ValueError(f'{name}: inconsistent training metric {key}')
    stats = summary(run)
    return dict(rows={k: len(p) for k, p in parts.items()},
                questions={k: p.question.nunique() for k, p in parts.items()},
                f1_present=meta['macro_f1_present'], f1_fixed5=stats['f1'],
                **{k: float(stats[k]) for k in ('cov', 'size', 'budget', 'bsize', 'top')},
                hashes={f: digest(folder / f) for f in ('metrics.json', 'splits.json', 'preds.npz')})


def ua_seen_control():
    train, test = load('beetle', 'train'), load('beetle', 'test_ua')
    g = np.unique(test.question, return_inverse=True)[1]
    seen = np.ones(len(test), dtype=bool)
    counts, base = [], []
    for seed in range(5):
        name = f'v4-beetle-ua-base-s{seed}-strict'
        ids = read_json(EXP / name / 'splits.json')
        questions = train.loc[train.uid.isin(ids['train']), 'question']
        mask = test.question.isin(questions).to_numpy()
        seen &= mask
        counts.append(int(mask.sum()))
        cal = train[train.uid.isin(ids['calibration'])]
        base.append(read_run(name, test.label.to_numpy(), g, cal.label, test.question))
    arms = {'Base': base}
    rows = np.random.default_rng(20261109).choice(len(train), 300, replace=False)
    for model in SYSTEMS[1:]:
        name = f'llmprob-Qwen2.5-{model}-Instruct-beetle-test_ua'
        arms[model] = [read_run(name, test.label.to_numpy(), g, train.label.iloc[rows], test.question)]
    systems = {}
    for model, runs in arms.items():
        stats = [summary(r.subset(seen)) for r in runs]
        systems[model] = {k: float(np.mean([s[k] for s in stats])) for k in ('budget', 'bsize', 'top')}
    return dict(n_test=len(test), seen_per_seed=counts, common_answers=int(seen.sum()),
                common_questions=test.loc[seen, 'question'].nunique(), systems=systems)


def qwen_control():
    train, test = load('beetle', 'train'), load('beetle', 'test_uq')
    # The frozen Qwen files store calibration labels but not row IDs.
    cal = train.iloc[np.random.default_rng(20261109).choice(len(train), 300, replace=False)]
    keep = ~cal.question.isin(test.question).to_numpy()
    groups = np.unique(test.question, return_inverse=True)[1]
    result = dict(n_test=len(test), n_source=len(cal), n_kept=int(keep.sum()),
                  removed_questions=cal[~keep].question.nunique(), systems={})
    for model in SYSTEMS[1:]:
        name = f'llmprob-Qwen2.5-{model}-Instruct-beetle-test_uq'
        run = read_run(name, test.label.to_numpy(), groups, cal.label, test.question)
        clean = Run(run.p, run.y, run.group, run.cal[keep], run.cy[keep])
        result['systems'][model] = {}
        for label, r in [('original', run), ('filtered', clean)]:
            stats = summary(r)
            result['systems'][model][label] = {k: float(stats[k]) for k in ('cov', 'size', 'budget')}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true', help='Check finished runs only, without writing a report')
    partial = parser.parse_args().partial
    runs = {}
    for setting, ds, sp, seeds in SETTINGS:
        train, test = load(ds, 'train'), load(ds, 'test_' + sp)
        for seed in range(seeds):
            name = f'v4-{ds}-{sp}-base-s{seed}-strict'
            if partial and not (EXP / name / 'metrics.json').is_file():
                continue
            row = runs[name] = verify(name, ds, sp, seed, train, test)
            print(f"PASS {name}: F1(fixed5)={row['f1_fixed5']:.4f} cov={row['cov']:.4f} B2={row['budget']:.4f}")
    control = qwen_control()
    print('Beetle UQ Qwen source-only control:', json.dumps(control))
    if partial:
        print(f'Checked {len(runs)}/{sum(s[-1] for s in SETTINGS)}; no summary written')
        return
    strict, old = (read_json(OUT / f) for f in ('audit-strict.json', 'audit.json'))
    if strict['suffix'] != 'strict' or strict['draws'] != old['draws'] or strict['seed'] != old['seed']:
        raise ValueError('Incompatible audits')
    for path, sha in strict['inputs'].items():
        if digest(ROOT / path) != sha or (path in old['inputs'] and sha != old['inputs'][path]):
            raise ValueError(f'Audit input changed: {path}')
    comparison = {}
    for setting, ds, sp, seeds in SETTINGS:
        new = strict['settings'][setting]['systems']
        ref = old['settings'][setting]['systems']
        names = [f'v4-{ds}-{sp}-base-s{i}-strict' for i in range(seeds)]
        for name in names:
            if runs[name]['hashes']['preds.npz'] != strict['inputs'][f'experiments/{name}/preds.npz']:
                raise ValueError(f'{name}: audit used different predictions')
        comparison[setting] = {}
        for metric in ('cov', 'size', 'budget', 'bsize', 'top', 'f1'):
            values = [runs[n]['f1_fixed5' if metric == 'f1' else metric] for n in names]
            np.testing.assert_allclose(values, [s[metric] for s in new['Base']['seeds']], rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.mean(values), new['Base'][metric], rtol=0, atol=1e-12)
            for m in SYSTEMS[1:]:
                np.testing.assert_allclose(new[m][metric], ref[m][metric], rtol=0, atol=1e-12)
            comparison[setting][metric] = dict(archived=ref['Base'][metric], strict=new['Base'][metric],
                                               change=new['Base'][metric] - ref['Base'][metric])
    report = dict(runs=runs, base_comparison=comparison, beetle_uq_qwen_source_control=control,
                  beetle_ua_seen_by_all=ua_seen_control(),
                  audits={f: digest(OUT / f) for f in ('audit.json', 'audit-strict.json')})
    path = OUT / 'verification-strict.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(f'{len(runs)} verified runs: {path}')


if __name__ == '__main__':
    main()
