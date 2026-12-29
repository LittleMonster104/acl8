"""Run from the repository root with python code/test_qba.py."""
import hashlib
import itertools
import json
import unittest

import numpy as np
from cgap.data import load
from conformal_baseline import qhat
from qba_core import Run, conformal_sets, hit, holm, log_power, oof, threshold, topk, weighted_budget
from qba_audit import ROOT, OUT, SETTINGS
from qba_split import split_source


class MathTests(unittest.TestCase):
    def test_finite_rank(self):
        for n, k in [(287,260), (300,271), (965,870), (462,417), (9,9), (19,18)]:
            self.assertEqual(qhat(np.arange(n, 0, -1), .1), k)
        self.assertEqual(qhat(np.arange(8), .1), np.inf)
        self.assertEqual(qhat(np.array([]), .1), np.inf)
        self.assertEqual(qhat(np.array([.2, .3, .3]), .5), .3)
        with self.assertRaises(ValueError):
            qhat(np.array([np.nan]), .1)

    def test_power_counterexample(self):
        cal = np.tile([.6, .4], (10, 1))
        test = np.array([[.9, .1]])
        for gamma in (.25, 1, 32, 2000):
            result = conformal_sets(log_power(test, gamma), log_power(cal, gamma), np.ones(10, int))
            np.testing.assert_array_equal(result, [[True, False]])

    def test_exact_rule_maximises_coverage_for_any_labels(self):
        p = np.array([[.6,.3,.1],[.4,.3,.3]])
        self.assertEqual(threshold(p), .4)
        for budget in [0, .5, 1, 1.5, 2, 2.5, 3]:
            mask = p >= threshold(p, budget)
            self.assertLessEqual(mask.sum(), len(p) * budget)
            for y in itertools.product(range(3), repeat=2):
                y = np.array(y)
                best = max(hit(p >= t, y).sum() for t in np.r_[np.unique(p), np.inf]
                           if (p >= t).sum() <= budget * len(p))
                self.assertEqual(hit(mask, y).sum(), best)
        uniform = np.ones((10, 5)) / 5
        self.assertEqual(threshold(uniform), np.inf)
        self.assertTrue(topk(uniform, np.ones(10, int)).all())

    def test_bootstrap_matches_literal_duplication(self):
        rng = np.random.default_rng(23)
        g = np.repeat(np.arange(4), [1,2,3,8])
        p = rng.integers(1, 6, (len(g), 5)).astype(float)
        p /= p.sum(1)[:, None]
        y = rng.integers(5, size=len(g))
        run = Run(p, y, g, p, y)
        weights = rng.multinomial(4, [.25]*4, size=100)
        for budget in (0, 1.5, 2, 2.5, 5):
            observed = weighted_budget(run, weights, budget)
            for row, result in zip(weights, observed):
                ids = np.repeat(np.arange(len(g)), row[g])
                sets = p[ids] >= threshold(p[ids], budget)
                self.assertAlmostEqual(result, hit(sets, y[ids]).mean())

    def test_held_out_threshold_does_not_use_labels(self):
        rng = np.random.default_rng(8)
        p = rng.dirichlet(np.ones(5), size=20)
        groups = np.repeat(np.arange(4), 5)
        y = np.zeros(20, int)
        a, b = [oof(Run(p, labels, groups, p, y)) for labels in [y, y+4]]
        np.testing.assert_array_equal(a, b)
        for g in np.unique(groups):
            np.testing.assert_array_equal(a[groups == g], p[groups == g] >= threshold(p[groups != g]))

    def test_holm(self):
        np.testing.assert_allclose(holm([.04,.01,.5,.041]), [.12,.04,.5,.12])


class ArchiveTests(unittest.TestCase):
    def test_strict_split_isolation(self):
        for _, ds, sp, seeds in SETTINGS:
            train, test = load(ds, 'train'), load(ds, 'test_' + sp)
            for seed in range(seeds):
                parts = split_source(train, test, 'test_' + sp, seed)
                for a, b in itertools.combinations((*parts,test), 2):
                    self.assertFalse(set(a.uid) & set(b.uid))
                    if sp != 'ua' or b is not test:
                        self.assertFalse(set(a.question) & set(b.question))
                self.assertTrue(all(len(p) for p in parts))

    def test_strict_manuscript(self):
        data = json.loads((OUT / 'audit-strict.json').read_text('utf8'))
        self.assertEqual(data['suffix'], 'strict')
        self.assertEqual(data['draws'], 4000)
        for path, digest in data['inputs'].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest)
        pairs = [p for d in data['settings'].values() for p in d['pairs']]
        self.assertEqual(len(pairs), 12)
        self.assertEqual(sum(p['cov_ci'][0] * p['cov_ci'][1] > 0 for p in pairs), 4)
        self.assertTrue(all(p['cov_holm'] >= .05 for p in pairs))
        self.assertTrue(all(p['cov_sensitivity'][0] <= 0 <= p['cov_sensitivity'][1] for p in pairs))
        self.assertEqual(sum(p['budget_holm'] < .05 for p in pairs), 10)
        base = [p for p in pairs if p['a'] == 'Base']
        self.assertEqual(len(base), 8)
        self.assertTrue(all(p['budget_holm'] < .05 and p['budget_sensitivity'][0] > 0 for p in base))
        for label, _, _, count in SETTINGS:
            entry = data['settings'][label]
            stats = entry['systems']['Base']
            self.assertEqual(len(stats['seeds']), count)
            for model, r in entry['systems'].items():
                self.assertLessEqual(r['bsize'], 2)
                self.assertAlmostEqual(r['budget'], entry['curves'][model][40])
                self.assertAlmostEqual(sum(r['hist']), 1)
                self.assertAlmostEqual(r['budget'] + r['single_error_mass'] + r['non_single_miss'], 1)
                if model != 'Base':
                    self.assertGreater(stats['top'], r['top'])
                    self.assertTrue(np.all(np.array(entry['curves']['Base'][30:61]) > entry['curves'][model][30:61]))
        buq = data['settings']['Beetle UQ']['systems']['Base']
        self.assertEqual(buq['ncal'], [232,229,190,273,211])
        self.assertEqual(round(buq['budget'], 3), .817)
        self.assertEqual(round(buq['single_error_mass'], 3), .068)

    def test_archived_claims(self):
        data = json.loads((OUT / 'audit.json').read_text('utf8'))
        for path, digest in data['inputs'].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest)
        settings = data['settings']
        pairs = [p for d in settings.values() for p in d['pairs']]
        self.assertEqual(len(pairs), 12)
        self.assertEqual(sum(p['budget_holm'] < .05 for p in pairs), 10)
        self.assertTrue(all(p['cov_ci'][0] <= 0 <= p['cov_ci'][1] for p in pairs))
        self.assertTrue(all(p['budget_sensitivity'][0] > 0 for p in pairs if p['a'] == 'Base'))
        buq = settings['Beetle UQ']
        self.assertEqual((buq['repeated_texts'], buq['repeated_answers']), (2,234))
        self.assertEqual(buq['systems']['Base']['ncal'], [287,965,261,266,290])
        self.assertLess(buq['NLI']['diff_ci'][1], 0)
        self.assertGreater(buq['NLI']['sensitivity'][1], 0)
        for entry in settings.values():
            for name, s in entry['systems'].items():
                self.assertLessEqual(s['bsize'], 2)
                self.assertAlmostEqual(s['budget'], entry['curves'][name][40])
                self.assertTrue(np.all(np.diff(entry['curves'][name]) >= 0))
                self.assertAlmostEqual(sum(s['hist']), 1)
                self.assertAlmostEqual(s['budget'] + s['single_error_mass'] + s['non_single_miss'], 1)
                self.assertAlmostEqual(s['top'], entry['scale'][name]['32']['top'])
                self.assertEqual(entry['scale'][name]['32']['naive_size'], 5)
                self.assertLess(entry['scale'][name]['32']['size'], 5)
            for model in ('1.5B','7B'):
                self.assertTrue(np.all(np.array(entry['curves']['Base'][30:61]) > entry['curves'][model][30:61]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
