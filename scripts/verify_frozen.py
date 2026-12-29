"""Verify numeric exports and frozen point estimates without raw text or training.

Does not overwrite reports, rebootstrap intervals, render figures, or load pickle.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
import qba_audit as audit
import qba_allocation as allocation
from qba_core import conformal_sets, hit, log_power, threshold, topk


def rows(name):
    with (ROOT / 'reports/qba' / (name + '.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def archive(name):
    path = (ROOT / 'frozen/experiments' / name).resolve()
    if not path.is_relative_to((ROOT / 'frozen/experiments').resolve()):
        raise ValueError('Archive path leaves frozen directory')
    return np.load(path, allow_pickle=False)


def close(actual, expected):
    np.testing.assert_allclose(float(actual), float(expected), rtol=0, atol=1e-12)


def main():
    manifest = json.loads((ROOT / 'frozen/export_manifest.json').read_text('utf8'))
    for item in manifest['archives']:
        path = ROOT / item['export_path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['export_sha256']:
            raise ValueError('Modified export: ' + item['export_path'])
        with np.load(path, allow_pickle=False) as z:
            assert set(z.files) == set(item['fields'])
            for name in z.files:
                assert z[name].dtype.kind in 'biufc', (path, name)
    audit.archive = archive
    allocation.archive = archive
    strict = json.loads((ROOT / 'reports/qba/audit-strict.json').read_text('utf8'))
    expected_allocation = {(r['split'], r['model'], int(r['k'])):r for r in rows('allocation')}
    expected_risk = {(r['split'],r['model'],r['policy']):r for r in rows('risk')}
    expected_scale = {(r['split'],r['model'],int(r['seed'])):r for r in rows('scale_check')}
    verified = 0
    scales = 0

    def check(label, models):
        nonlocal verified
        for name, pieces in models.items():
            for k in (1,2,3):
                ref = expected_allocation[label,name,k]
                a = np.stack([hit(r.p >= threshold(r.p,k),r.y) for r,_ in pieces])
                t = np.stack([topk(r.p,r.y,k) for r,_ in pieces])
                close(a.mean(), ref['adaptive'])
                close(t.mean(), ref['fixed'])
                close((a & ~t).mean(), ref['gained'])
                close((t & ~a).mean(), ref['lost'])
                close(np.mean([(r.p>=threshold(r.p,k)).sum(1).mean() for r,_ in pieces]), ref['mean_size'])
                verified += 1
            for policy, masks in [('LAC',[c for _,c in pieces]),
                                  ('B2',[r.p >= threshold(r.p) for r,_ in pieces])]:
                result = allocation.risk_row(np.sum([allocation.risk(s,r.y) for (r,_),s in zip(pieces,masks)],axis=0))
                ref = expected_risk[label,name,policy]
                for key,value in result.items():
                    if value is None:
                        assert ref[key] == ''
                    else:
                        close(value, ref[key])
            if name in audit.SYSTEMS and label in strict['settings']:
                ref = strict['settings'][label]['systems'][name]
                close(np.mean([hit(c,r.y).mean() for r,c in pieces]),ref['cov'])
                close(np.mean([c.sum(1).mean() for _,c in pieces]),ref['size'])

    for label,ds,sp,n in audit.SETTINGS:
        runs = allocation.grading(ds,sp,n)
        check(label,{name:[(r,r.sets()) for r in items] for name,items in runs.items()})
        for name, items in runs.items():
            for seed,r in enumerate(items):
                ref = expected_scale[label,name,seed]
                lp,lc = log_power(r.p,32),log_power(r.cal,32)
                stable = conformal_sets(lp,lc,r.cy)
                naive = conformal_sets(-(1-np.exp(lp)),-(1-np.exp(lc)),r.cy)
                def power(x):
                    v=(x/x.max(1,keepdims=True))**32
                    return v/v.sum(1,keepdims=True)
                direct = conformal_sets(power(r.p),power(r.cal),r.cy)
                close(stable.sum(1).mean(),ref['stable_size'])
                close(hit(stable,r.y).mean(),ref['stable_cov'])
                close(naive.sum(1).mean(),ref['naive_size'])
                close(np.any(stable!=naive,axis=1).sum(),ref['changed_sets'])
                np.testing.assert_array_equal(stable,direct)
                scales += 1
    for label,models in allocation.external():
        check(label,models)
    print(f'PASS: {len(manifest["archives"])} archive hashes, numeric-only fields, {verified} model-budget rows, all LAC/B2 risk rows, {scales} scale checks.')
    print('No training, model inference, raw-data alignment, bootstrap rerun, or exact integer-cross-product recheck was performed.')


if __name__ == '__main__':
    main()
