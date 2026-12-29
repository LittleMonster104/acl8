"""Check mathematical invariants and the result families used in the paper."""
import csv
import json
import unittest

import numpy as np
from qba_allocation import exact_curve, risk, risk_row
from qba_audit import OUT, SETTINGS, SYSTEMS
from qba_core import Run, hit, threshold


def rows(name):
    with (OUT / (name + '.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


class AllocationTests(unittest.TestCase):
    def test_curve_matches_enumeration_with_ties(self):
        p = np.array([[.6,.2,.2],[.4,.3,.3],[.2,.6,.2]])
        y = np.array([0,2,0])
        r = Run(p,y,np.arange(3),p,y)
        for slots,cov in enumerate(exact_curve(r)):
            masks = [p >= t for t in np.r_[np.inf,p.ravel()]]
            self.assertAlmostEqual(cov,max(hit(s,y).mean() for s in masks if s.sum() <= slots))
            self.assertAlmostEqual(cov,hit(p >= threshold(p,slots/len(p)),y).mean())

    def test_conditional_error(self):
        sets = np.array([[0,0],[1,1],[1,0],[0,1]],bool)
        y = np.array([0,0,0,0])
        s = risk_row(risk(sets,y))
        self.assertEqual((s['single_risk'],s['review'],s['error_mass']),(.5,.5,.25))
        self.assertIsNone(risk_row(risk(sets[:2],y[:2]))['single_risk'])

    def test_allocations_and_baselines(self):
        strict = json.loads((OUT/'audit-strict.json').read_text('utf8'))['settings']
        for row in rows('allocation'):
            self.assertAlmostEqual(float(row['adaptive'])-float(row['fixed']),float(row['gain']))
            self.assertLessEqual(float(row['mean_size']),int(row['k'])+1e-12)
        for row in rows('risk'):
            self.assertAlmostEqual(sum(float(x) for k,x in row.items() if k.startswith('size') and x),1.)
            self.assertEqual(row['single_risk']=='',int(row['single_n'])==0)
        for row in rows('all_curves'):
            if row['split'] in strict and row['model'] in SYSTEMS:
                i = round(20*float(row['B']))
                self.assertAlmostEqual(float(row['coverage']),strict[row['split']]['curves'][row['model']][i])
        pairs = [r for r in rows('contrasts') if r['gain_holm12']]
        self.assertEqual(len(pairs),36)
        for p in pairs:
            self.assertGreater(float(p['fixed'])*float(p['adaptive']),0)
            self.assertAlmostEqual(float(p['fixed'])+float(p['gain']),float(p['adaptive']))
        b2 = [r for r in pairs if r['k']=='2']
        self.assertEqual([sum(float(r[k+'_holm12'])<.05 for r in b2) for k in ('fixed','adaptive','gain')],[12,10,3])
        gains = [r for r in rows('allocation') if r['k']=='2' and r['holm12']]
        self.assertEqual(sum(float(r['holm12'])<.05 for r in gains),5)
        self.assertEqual(sum(float(r['gain'])>0 for r in gains),10)

    def test_saturation(self):
        checks = rows('scale_check')
        self.assertEqual(len(checks),62)
        self.assertTrue(all(int(r['direct_disagreements'])==0 for r in checks))
        primary = [r for r in checks if r['model'] in SYSTEMS]
        self.assertEqual(len(primary),sum(s[-1]+2 for s in SETTINGS))
        self.assertTrue(all(float(r['naive_size'])==5 and float(r['stable_size'])<5 for r in primary))


if __name__ == '__main__':
    unittest.main(verbosity=2)
