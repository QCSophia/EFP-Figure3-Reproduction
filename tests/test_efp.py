"""Independent small-jet enumerations and full-column reference tests."""
from itertools import product
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import unittest

import energyflow as ef
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from features import Engine, MANIFEST


SEED = 71207124
TOL = dict(atol=1e-10, rtol=1e-8)
THREE = np.array([[5., .1, 3.05], [2., -.2, -2.91], [3., .31, -3.12]])
FOUR = np.vstack((THREE, [1., .07, 2.8]))


def brute(jet, row):
    """Direct labeled sum with replacement; no EnergyFlow measures or factoring."""
    total = math.fsum(float(p[0]) for p in jet)
    z = [float(p[0])/total for p in jet]
    delta = [[math.hypot(y-u, math.remainder(phi-v, math.tau))
              for _, u, v in jet] for _, y, phi in jet]
    def term(indices):
        value = math.prod(z[i] for i in indices)
        for a, b in row['edges']:
            value *= delta[indices[a]][indices[b]]
        return value
    return math.fsum(term(idx) for idx in product(range(len(jet)), repeat=row['n']))


def synthetic(m):
    x = np.random.default_rng(SEED).normal(size=(m, 3))
    x[:, 0] = np.exp(2*x[:, 0])
    x[:, 1] *= .18
    x[:, 2] = (.18*x[:, 2]) % math.tau
    return x


def compare(e, reference, x):
    start = perf_counter()
    actual = e.compute(x)
    mid = perf_counter()
    expected = reference.compute(x)
    end = perf_counter()
    np.testing.assert_allclose(actual, expected, **TOL)
    diff = np.abs(actual-expected)
    rel = np.divide(diff, np.abs(expected), out=np.zeros_like(diff), where=expected!=0)
    print(f'M={len(x)} engine_ms={1000*(mid-start):.4f} ref_ms={1000*(end-mid):.4f} '
          f'max_abs={diff.max():.6g} max_rel_nonzero={rel.max():.6g}')


class EFPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.ref = ef.EFPSet('d<=7', measure='hadr', beta=1, kappa=1,
                            normed=True, coords='ptyphim')
        cls.rows = json.loads(MANIFEST.read_bytes())

    def test_graph_catalog_including_nonnested_column_order(self):
        self.assertEqual(len(self.rows), 1000)
        self.assertEqual(self.engine.degrees.dtype.kind, 'i')
        np.testing.assert_array_equal(self.engine.degrees, self.ref.specs[:, self.ref.d_ind])
        for d, count in [(0, 1), (3, 13), (6, 314), (7, 1000)]:
            mask = self.engine.degrees <= d
            np.testing.assert_array_equal(mask, self.ref.sel(f'd<={d}'))
            self.assertEqual(mask.sum(), count)
        for i, row in enumerate(self.rows):
            self.assertEqual(i, row['index'])
            self.assertEqual(row['edges'], [list(e) for e in self.ref.graphs(i)])
            self.assertEqual([row[k] for k in self.ref.cols], self.ref.specs[i].tolist())

    def test_single_particle(self):
        actual = self.engine.compute(THREE[:1])
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_array_equal(actual, self.engine.degrees == 0)

    def test_two_particles_equal_or_unequal_and_crossing_pi(self):
        one, = np.flatnonzero(self.engine.degrees == 1)
        for p, q in [(1., 1.), (2., 3.)]:
            jet = [[p, .2, math.pi-.02], [q, -.2, -math.pi+.01]]
            expected = 2*p*q/(p+q)**2 * math.hypot(.4, .03)
            np.testing.assert_allclose(self.engine.compute(jet)[one], expected, **TOL)

    def test_direct_sum_all_low_orders_and_quartic_columns(self):
        x = self.engine.compute(FOUR)
        rows = [r for r in self.rows if r['d'] <= 3 or r['c'] == 4]
        self.assertEqual(len(rows), 18)
        np.testing.assert_allclose([x[r['index']] for r in rows],
                                   [brute(FOUR, r) for r in rows], **TOL)

    def test_direct_sum_all_primes_with_repeated_indices(self):
        x = self.engine.compute(THREE)
        rows = [r for r in self.rows if r['p'] == 1]
        self.assertEqual(len(rows), 490)
        np.testing.assert_allclose([x[r['index']] for r in rows],
                                   [brute(THREE, r) for r in rows], **TOL)
        plain, doubled, pendant, subdivided = x[self.engine.quartic]
        self.assertEqual(plain + doubled + pendant, 0.)
        self.assertGreater(subdivided, 0.)

    def test_invariances_and_input_preservation(self):
        original = FOUR.copy()
        x = self.engine.compute(original)
        split = np.vstack((FOUR, FOUR[0]))
        split[[0, -1], 0] = [1.125, 3.875]
        turns = FOUR.copy()
        turns[:, 2] += math.tau*np.array([0, 1, -1, 3])
        for jet in (FOUR[[1, 3, 0, 2]], FOUR*[120., 1., 1.], split, turns,
                    FOUR + [0., 1.23, .42]):
            np.testing.assert_allclose(self.engine.compute(jet), x, **TOL)
        np.testing.assert_array_equal(original, FOUR)

    def test_all_columns_vs_energyflow(self):
        for jet in (THREE[:1], THREE[:2], THREE, FOUR, synthetic(17),
                    synthetic(57), synthetic(112)):
            compare(self.engine, self.ref, jet)

    def test_reject_invalid_constituents(self):
        for jet in ([], np.empty((0, 3)), np.ones((2, 4)), [1., 2., 3.]):
            with self.assertRaisesRegex(ValueError, 'nonempty'):
                self.engine.compute(jet)
        for jet in ([[0., 0., 1.]], [[-1., 0., 1.]], [[1., np.nan, 0.]],
                    [[np.inf, 1., 2.]]):
            with self.assertRaisesRegex(ValueError, 'positive pT'):
                self.engine.compute(jet)
        with np.errstate(over='ignore'), self.assertRaisesRegex(ValueError, 'scalar pT'):
            self.engine.compute([[1e308, 1., 2.], [1e308, 1., 2.]])


def benchmark():
    from collections import Counter
    from statistics import median
    start = perf_counter()
    e = Engine()
    print('init_s', perf_counter()-start, 'ops', Counter(op[0] for op in e.plan.ops))
    for m in [30, 60, 100, 112, 150, 200]:
        x = synthetic(m)
        expected = e.compute(x)
        durations = []
        for _ in range(9):
            start = perf_counter()
            actual = e.compute(x)
            durations.append(1000*(perf_counter()-start))
            np.testing.assert_array_equal(actual, expected)
        print(f'M={m} median_ms={median(durations):.4f} min_ms={min(durations):.4f} '
              f'max_ms={max(durations):.4f} jets_per_s={1000/median(durations):.2f}')


if __name__ == '__main__':
    if sys.argv[1:] == ['--bench']:
        benchmark()
    else:
        unittest.main()
