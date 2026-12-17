"""Small deterministic unit tests. No generated physics samples or disk results."""
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ks_2samp, wasserstein_distance

from src import analyze as a


def test_degree_masks_with_shuffled_graph_order():
    ds = np.repeat(np.arange(8), [1, 1, 3, 8, 23, 66, 212, 686])[::-1]
    rows = [dict(index=i, d=d, edges=[[0, 1]] * d) for i, d in enumerate(ds)]
    const, cols = a.graph_columns(rows)
    assert const == 999
    assert [len(cols[d]) for d in a.DEGREES] == [12, 313, 999]
    assert set(cols[3]) < set(cols[6]) < set(cols[7])
    rows[0]['index'] = 5
    with pytest.raises(ValueError, match='graph'):
        a.graph_columns(rows)


def test_splits():
    ids = np.arange(8, dtype=np.int64)
    a.check_split(ids, ids[:6], ids[6:], 8)
    with pytest.raises(ValueError, match='duplicate'):
        a.check_split(ids * 0, ids[:6], ids[6:], 8)
    with pytest.raises(ValueError, match='leakage'):
        a.check_split(ids, ids[:6], ids[:2], 8)
    with pytest.raises(ValueError, match='int64'):
        a.check_split(ids, ids[:6].astype(np.int32), ids[6:], 8)


def test_physical_denominator_and_invalid_ratio_only():
    t1 = np.array([0., 1e-100, np.nan, np.inf, 3.])
    t2 = np.array([0., 3e-100, .5, 1., 2.])
    truth = a.targets(np.full(5, 2.), np.full(5, 5.), t1, t2)
    np.testing.assert_allclose(truth[:, 0], .4)
    np.testing.assert_equal(truth[:, 1], t2)
    np.testing.assert_allclose(truth[:, 2], [np.nan, 3., np.nan, np.nan, 2/3])
    with pytest.raises(ValueError, match='negative tau1'):
        a.targets(np.ones(5), np.ones(5), -np.ones(5), t2)


@pytest.mark.parametrize('n,p,duplicate', [(30, 3, False), (30, 3, True), (6, 11, False)])
def test_reference_matches_dense_ols(n, p, duplicate):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(n+5, p))
    if duplicate:
        x[:, -1] = x[:, 0]
    y = 4 + x @ rng.normal(size=(p, 2))
    coef, bias, pred, diag = a.fit_checked(x[:n].copy(), y[:n], x[n:])
    np.testing.assert_allclose(x[:n] @ coef.T + bias, y[:n], atol=1e-10, rtol=1e-8)
    assert all(r['crosscheck'] == 'pass' for r in diag)
    assert diag[0]['rank'] == min(n-1, p-int(duplicate))
    assert diag[0]['ill_conditioned'] == (duplicate or n < p)
    assert diag[0]['rcond'] == max(n, p)*np.finfo(float).eps
    if n > p:
        np.testing.assert_allclose(pred, y[n:], atol=1e-10, rtol=1e-8)


def test_disagreement_flags_without_changing_predictions(monkeypatch):
    x = np.arange(10.)[:, None]
    y = 1. + 2*x
    monkeypatch.setattr(a, 'qr_reference', lambda *args: (np.array([[2.]]), 9., 1))
    _, _, pred, diag = a.fit_checked(x.copy(), y, x)
    np.testing.assert_allclose(pred, y)
    assert diag[0]['crosscheck'] == 'review'
    assert diag[0]['max_abs_delta'] == pytest.approx(8.)


def test_direct_ratio_ols_and_mask_alignment():
    x = np.arange(1., 17.)[:, None]
    t1, t2 = 1 + x[:, 0], 2*x[:, 0]
    t1[[7, 14]] = 0
    y = a.targets(t2, np.ones(16), t1, t2)
    train, test = np.arange(12), np.array([15, 14, 12, 13])
    pred, models, diag = a.solve(x, y, train, test, {d: np.array([0]) for d in a.DEGREES})
    assert np.isnan(pred[1, 2, :]).all() and np.isfinite(pred[:, :2, :]).all()
    assert diag['tau2/d7']['n_train'] == 12 and diag['tau21/d7']['n_train'] == 11
    valid = np.isfinite(y[train, 2])
    expected = np.polyval(np.polyfit(x[train[valid], 0], y[train[valid], 2], 1), x[test, 0])
    for j, d in enumerate(a.DEGREES):
        np.testing.assert_allclose(pred[[0, 2, 3], 2, j], expected[[0, 2, 3]])
        assert not np.isclose(pred[0, 2, j], t2[15]/t1[15])
        np.testing.assert_allclose(pred[:, :2, j], y[test, :2])
        np.testing.assert_allclose(models[d]['coef'][:2], 2.)
    assert np.array_equal(x[:, 0], np.arange(1., 17.))


def test_percentiles_are_prediction_only_and_histograms_are_untrimmed():
    pred = np.arange(21.)
    truth = pred.copy()
    truth[[0, 20]] = [10., 9.]
    edges = np.array([.5, 10., 19.])
    m = a.metrics(truth, pred, edges)
    assert (m['q05'], m['q95'], m['n_trim']) == (1., 19., 19)
    assert m['r_trim'] == pytest.approx(1.) and m['r_full'] < 1
    assert m['mae'] == pytest.approx(1.) and m['rmse'] == pytest.approx(np.sqrt(221/21))
    assert m['r2'] == pytest.approx(1 - 221/np.sum((truth - truth.mean())**2))
    assert m['ks'] == pytest.approx(ks_2samp(truth, pred).statistic)
    assert m['w1'] == pytest.approx(wasserstein_distance(truth, pred))
    assert m['outside_rate'] == 1/21 and m['hist_outside_rate'] == 2/21
    h = a.histogram(truth, np.tile(pred[:, None], (1, 3)), edges)
    assert h['n'] == 21 and h['counts']['d3'] == [9, 10]
    assert h['under']['d6'] == 1 and h['over']['d7'] == 1
    assert sum(h['counts']['truth']) == 21


def test_ties_and_undefined_correlation():
    m = a.metrics(np.ones(5), np.full(5, -.1), np.array([0., 1.]))
    assert m['r2'] is m['r_trim'] is m['r_full'] is None
    assert m['n_trim'] == 5 and m['negative_rate'] == m['ks'] == 1.
    with pytest.raises(ValueError, match='invalid metric pairs'):
        a.metrics(np.ones(5), np.full(5, np.nan), [0., 1.])


def test_synthetic_sample_archives_in_memory(monkeypatch):
    rng = np.random.default_rng(711)
    x = rng.normal(size=(32, 4))
    train, test = np.arange(24), np.arange(31, 23, -1)
    ids = test + 500
    y = np.column_stack((x[:, 0] + 3, 5 + x[:, 1], 1 + x[:, 0]/8))
    y[28, 2] = np.nan
    monkeypatch.setattr(a, 'load_sample', lambda *args: (x, y, ids, train, test, {}))
    rows = a.status_rows('qcd', 'formal')
    data, diag, hist, metrics = a.analyze_sample(
        Path('.'), 'qcd', 32, 0, {d: np.arange(2+j) for j, d in enumerate(a.DEGREES)},
        {k: np.linspace(0, 8, 6) for k in 'adg'}, rows)
    assert len(rows) == len(metrics) == len(diag['fits']) == 9
    assert rows[2]['result'] == 'r_trim_gt_0.98'
    assert rows[8]['n'] == hist['g']['n'] == 7
    assert rows[8]['status'] == 'complete'
    assert hist['a']['n'] == hist['d']['n'] == 8
    json.loads(a.encoded(diag))
    parsed = list(csv.DictReader(io.StringIO(a.csv_bytes(metrics, a.METRIC_KEYS+a.METRICS).decode())))
    assert parsed[8]['panel'] == 'g' and parsed[8]['d'] == '7'
    with np.load(io.BytesIO(data[rows[0]['prediction_path']])) as out:
        np.testing.assert_array_equal(out['id'], ids)
        np.testing.assert_allclose(out['truth'], y[test])
        np.testing.assert_allclose(out['residual'], out['pred'] - out['truth'][:, :, None])
        for j, d in enumerate(a.DEGREES):
            with np.load(io.BytesIO(data[rows[j]['model_path']])) as model:
                replay = x[test][:, model['columns']] @ model['coef'].T + model['intercept']
                replay[3, 2] = np.nan
                np.testing.assert_allclose(replay, out['pred'][:, :, j])


def test_empty_ratio_targets_keep_other_panels():
    x = np.arange(16.)[:, None]
    y = np.column_stack((x, x+2., np.full(16, np.nan)))
    train, test = np.arange(12), np.arange(12, 16)
    pred, _, diag = a.solve(x, y, train, test, {d: np.array([0]) for d in a.DEGREES})
    rows = a.status_rows('top', 'smoke')
    hist, metrics = a.summarize(rows, diag, y, train, test, pred,
                                {p: np.array([0., 20.]) for p in 'cfi'})
    assert set(hist) == {'c', 'f'} and len(metrics) == 6
    assert all(r['status'] == 'incomplete' and r['n'] == 0 for r in rows[6:])
    assert all(r['classification'] == 'method_validation' for r in rows[:6])
    assert np.isnan(pred[:, 2, :]).all()


def test_synthetic_shards_in_test_order_no_disk(monkeypatch):
    base = Path('unit')
    data = base / 'data' / 'w'
    ids = np.arange(8, dtype=np.int64) + 5000
    train = np.arange(6, dtype=np.int64)
    test = np.array([7, 6], dtype=np.int64)
    files = {data/'split.npz': a.archive(id=ids, train=train, test=test)}
    shards = [data / f'{i:04d}.npz' for i in range(2)]
    for i, path in enumerate(shards):
        ones = np.ones(4)
        files[path] = a.archive(id=ids[4*i:4*i+4], weight=ones, scalar_pt=5*ones,
                                mass=2*ones, tau1=ones, tau2=ones*i)
        files[base/'features'/'w'/f'{i:04d}.npy'] = np.ones((4, 1000))
    load = np.load

    def memory_load(path, **kwargs):
        return load(io.BytesIO(files[path]), **kwargs) if path.suffix == '.npz' else files[path]

    monkeypatch.setattr(a.np, 'load', memory_load)
    monkeypatch.setattr(Path, 'glob', lambda *args: reversed(shards))
    _, y, test_ids, _, _, counts = a.load_sample(base, 'w', 8, 0)
    np.testing.assert_equal(test_ids, [5007, 5006])
    np.testing.assert_equal(y[:, 0], np.full(8, .4))
    np.testing.assert_equal(y[:, 2], [0.]*4+[1.]*4)
    assert counts['test']['valid'] == 2
    files[data/'split.npz'] = a.archive(id=ids[::-1], train=train, test=test)
    with pytest.raises(ValueError, match='ID order'):
        a.load_sample(base, 'w', 8, 0)
