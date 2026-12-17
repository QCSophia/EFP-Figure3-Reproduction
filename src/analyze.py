"""Figure 3: per-class OLS, independent solver checks and held-out distributions."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import scipy
import sklearn
from scipy import linalg, stats
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ('qcd', 'w', 'top')
OBS = ('mass_pt', 'tau2', 'tau21')
DEGREES = (3, 6, 7)
PANELS = 'abcdefghi'
METRICS = ('mae', 'rmse', 'r2', 'r_full', 'r_trim', 'q05', 'q95', 'n_trim',
           'ks', 'w1', 'negative_rate', 'outside_rate', 'truth_outside_rate',
           'hist_outside_rate', 'truth_hist_outside_rate', 'truth_sd', 'pred_sd',
           'truth_iqr', 'pred_iqr')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def graph_columns(rows):
    for i, row in enumerate(rows):
        require(row['index'] == i and row['d'] == len(row['edges']), f'graph {i}')
    degrees = np.array([r['d'] for r in rows], dtype=np.int64)
    require(np.bincount(degrees).tolist() == [1, 1, 3, 8, 23, 66, 212, 686],
            'invalid EFP counts by degree')
    return int(np.flatnonzero(degrees == 0)[0]), {
        d: np.flatnonzero((degrees > 0) & (degrees <= d)) for d in DEGREES}


def check_split(ids, train, test, size):
    for v in (ids, train, test):
        require(v.ndim == 1 and v.dtype == np.int64, 'expected int64 split vectors')
    require(ids.size == size and np.unique(ids).size == size, 'missing or duplicate IDs')
    require(train.size * 4 == 3 * size and test.size * 4 == size, 'wrong split sizes')
    require(np.array_equal(np.sort(np.concatenate((train, test))), np.arange(size)),
            'leakage, omissions or out-of-bounds indices')


def targets(mass, scalar_pt, tau1, tau2):
    require(np.isfinite(mass).all() and (mass >= 0).all(), 'invalid mass')
    require(np.isfinite(scalar_pt).all() and (scalar_pt > 0).all(), 'invalid scalar pt')
    require(np.isfinite(tau2).all() and (tau2 >= 0).all(), 'invalid tau2')
    require(not np.any(np.isfinite(tau1) & (tau1 < 0)), 'negative tau1')
    valid = np.isfinite(tau1) & (tau1 > 0)
    # No small-denominator cut; overflow is diagnosed rather than silently dropped.
    with np.errstate(invalid='raise', divide='raise', over='raise'):
        ratio = np.divide(tau2, tau1, out=np.full(tau1.shape, np.nan), where=valid)
        return np.column_stack((mass / scalar_pt, tau2, ratio))


def load_sample(base, sample, size, const):
    directory = base / 'data' / sample
    with np.load(directory / 'split.npz', allow_pickle=False) as split:
        ids, train, test = (split[key] for key in ('id', 'train', 'test'))
    check_split(ids, train, test, size)
    matrix = np.empty((size, 1000), dtype=np.float64)
    y = np.empty((size, 3))
    tau1 = np.empty(size)
    start = 0
    for path in sorted(directory.glob('[0-9][0-9][0-9][0-9].npz')):
        with np.load(path, allow_pickle=False) as shard:
            shard_ids = shard['id']
            n = shard_ids.size
            rows = slice(start, start + n)
            require(n and shard_ids.dtype == np.int64 and np.array_equal(ids[rows], shard_ids),
                    f'{path}: ID order or size differs from split')
            weight, mass, scalar, t1, t2 = (shard[k] for k in
                                           ('weight', 'mass', 'scalar_pt', 'tau1', 'tau2'))
            require(all(v.shape == (n,) and v.dtype == np.float64
                        for v in (weight, mass, scalar, t1, t2)), f'{path}: vector layout')
            require((weight == 1.).all(), f'{path}: non-unit weights')
            y[rows] = targets(mass, scalar, t1, t2)
            tau1[rows] = t1
        x = np.load(base / 'features' / sample / (path.stem + '.npy'), allow_pickle=False)
        require(x.shape == (n, 1000) and x.dtype == np.float64 and np.isfinite(x).all(),
                f'{path}: invalid feature shard')
        require(np.allclose(x[:, const], 1., rtol=0., atol=1e-10), f'{path}: constant EFP')
        matrix[rows] = x
        start += n
    require(start == size, 'shard count differs from split')
    counts = {}
    for key, indices in [('train', train), ('test', test)]:
        t = tau1[indices]
        good = t[np.isfinite(t) & (t > 0)]
        counts[key] = dict(n=int(t.size), zero=int((t == 0).sum()),
                           nonfinite=int((~np.isfinite(t)).sum()), valid=int(good.size),
                           min_positive=float(good.min()) if good.size else None)
    return matrix, y, ids[test], train, test, counts


def qr_reference(x, y, rcond):
    """Return independent OLS parameters, without forming a full Q or X.T @ X."""
    n, p = x.shape
    a = np.empty((n, p + y.shape[1]), order='F')
    mx, my = x.mean(axis=0), y.mean(axis=0)
    np.subtract(x, mx, out=a[:, :p])
    np.subtract(y, my, out=a[:, p:])
    r = linalg.qr(a, mode='raw', overwrite_a=True, check_finite=False)[1][:p]
    u, s, vt = linalg.svd(r[:, :p], full_matrices=False, lapack_driver='gesvd')
    rank = int((s > rcond * s[0]).sum())
    b = vt[:rank].T @ ((u[:, :rank].T @ r[:, p:]) / s[:rank, None])
    return b.T, my - mx @ b, rank


def fit_checked(x, y, xt):
    """Fit on a disposable dense train slice. Test targets never enter either solver."""
    rcond = max(x.shape) * np.finfo(np.float64).eps
    ref, offset, rank = qr_reference(x, y, rcond)
    model = LinearRegression(fit_intercept=True, copy_X=False, n_jobs=1).fit(x, y)
    pred = model.predict(xt)
    other = xt @ ref.T + offset
    s = model.singular_
    require(all(np.isfinite(v).all() for v in (s, pred, other, model.coef_, model.intercept_)),
            'nonfinite solver output')
    ill = model.rank_ < x.shape[1] or s[-1] <= s[0] / 1e8
    atol, rtol = (1e-6, 1e-5) if ill else (1e-10, 1e-8)
    error = np.abs(pred - other)
    checks = (error <= atol + rtol * np.abs(other)).all(axis=0) & (rank == model.rank_)
    common = dict(n_train=len(x), p=x.shape[1], rank=int(model.rank_), reference_rank=rank,
                  ill_conditioned=bool(ill), s_min=float(s[-1]), s_max=float(s[0]),
                  s_min_kept=float(s[model.rank_-1]) if model.rank_ else None,
                  rcond=float(rcond), cutoff=float(rcond * s[0]), atol=atol, rtol=rtol)
    diag = [dict(common, max_abs_delta=float(error[:, k].max()),
                 rmse_delta=float(np.sqrt(np.mean(error[:, k]**2))),
                 crosscheck='pass' if ok else 'review') for k, ok in enumerate(checks)]
    return model.coef_, model.intercept_, pred, diag


def pearson(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(stats.pearsonr(a, b).statistic)


def metrics(truth, pred, edges):
    require(truth.ndim == 1 and truth.size and truth.shape == pred.shape
            and np.isfinite(truth).all() and np.isfinite(pred).all(), 'invalid metric pairs')
    q05, q95 = np.quantile(pred, [.05, .95], method='linear')
    keep = (pred >= q05) & (pred <= q95)
    diff = pred - truth
    mse = np.mean(diff**2)
    r2 = 1 - mse / np.var(truth) if np.ptp(truth) else None

    def outside(values, lower):
        return float(np.mean((values < lower) | (values > edges[-1])))

    # Equal weights: evaluate both right-continuous CDFs on their combined support.
    a, b = np.sort(truth), np.sort(pred)
    support = np.concatenate((a, b))
    gap = np.searchsorted(a, support, 'right') - np.searchsorted(b, support, 'right')
    return dict(mae=np.mean(np.abs(diff)), rmse=np.sqrt(mse), r2=r2,
                r_full=pearson(truth, pred), r_trim=pearson(truth[keep], pred[keep]),
                q05=q05, q95=q95, n_trim=int(keep.sum()),
                ks=np.max(np.abs(gap)) / len(a), w1=np.mean(np.abs(a - b)),
                negative_rate=np.mean(pred < 0), outside_rate=outside(pred, 0),
                truth_outside_rate=outside(truth, 0), hist_outside_rate=outside(pred, edges[0]),
                truth_hist_outside_rate=outside(truth, edges[0]), truth_sd=np.std(truth),
                pred_sd=np.std(pred), truth_iqr=stats.iqr(truth), pred_iqr=stats.iqr(pred))


def histogram(truth, pred, edges):
    require(pred.shape == (truth.size, 3) and truth.size > 0, 'histogram pair count')
    hist = dict(edges=edges.tolist(), n=int(truth.size), counts={}, under={}, over={})
    series = {'truth': truth, **{f'd{d}': pred[:, j] for j, d in enumerate(DEGREES)}}
    for key, values in series.items():
        counts = np.histogram(values, bins=edges)[0]
        under = int((values < edges[0]).sum())
        over = int((values > edges[-1]).sum())
        require(counts.sum() + under + over == truth.size, f'{key}: histogram not conserved')
        hist['counts'][key] = counts.tolist()
        hist['under'][key], hist['over'][key] = under, over
    return hist


def solve(matrix, y, train, test, columns):
    """Share a multi-target fit only when the training masks coincide."""
    valid = np.isfinite(y[:, 2])
    groups = [(train, [0, 1, 2])] if valid[train].all() else [
        (train, [0, 1]), (train[valid[train]], [2])]
    pred = np.full((test.size, 3, 3), np.nan)
    models, diagnostics = {}, {}
    for j, d in enumerate(DEGREES):
        cols = columns[d]
        coef = np.full((3, len(cols)), np.nan)
        intercept = np.full(3, np.nan)
        for rows, outputs in groups:
            test_mask = valid[test] if outputs == [2] else np.ones(len(test), dtype=bool)
            if not rows.size or not test_mask.any():
                continue
            try:
                b, bias, prediction, checks = fit_checked(
                    matrix[np.ix_(rows, cols)], y[np.ix_(rows, outputs)],
                    matrix[np.ix_(test[test_mask], cols)])
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                for k in outputs:
                    diagnostics[f'{OBS[k]}/d{d}'] = dict(error=str(exc))
                continue
            coef[outputs] = b
            intercept[outputs] = bias
            for i, k in enumerate(outputs):
                pred[test_mask, k, j] = prediction[:, i]
                diagnostics[f'{OBS[k]}/d{d}'] = checks[i]
        if np.isfinite(intercept).any():
            models[d] = dict(columns=cols, coef=coef, intercept=intercept)
    pred[~valid[test], 2, :] = np.nan
    return pred, models, diagnostics


def status_rows(sample, stage):
    return [dict(panel=PANELS[3*k + SAMPLES.index(sample)], sample=sample,
                 observable=obs, d=d, n_train=0, n=0, status='incomplete',
                 execution='incomplete', protocol='not_verified', result='not_evaluated',
                 classification='incomplete', crosscheck='not_run', reason='',
                 split_path=f'data/{sample}/split.npz', prediction_path='', model_path='',
                 metrics_path='', histogram_path='', diagnostics_path='results/diagnostics.json',
                 stage=stage) for k, obs in enumerate(OBS) for d in DEGREES]


def summarize(rows, diagnostics, y, train, test, pred, bins):
    histograms, records = {}, []
    for k, obs in enumerate(OBS):
        panel = rows[3*k]['panel']
        mask = np.isfinite(y[test, k])
        truth = y[test[mask], k]
        values = pred[mask, k, :]
        if truth.size and np.isfinite(values).all():
            histograms[panel] = histogram(truth, values, bins[panel])
        for j, d in enumerate(DEGREES):
            row = rows[3*k + j]
            row.update(n_train=int(np.isfinite(y[train, k]).sum()), n=int(truth.size))
            diag = diagnostics.get(f'{obs}/d{d}', {})
            if not row['n_train'] or not truth.size or 'error' in diag:
                row['reason'] = diag.get('error', 'no valid training or test pairs')
                continue
            m = metrics(truth, values[:, j], bins[panel])
            require(all(v is None or np.isfinite(v) for v in m.values()), 'nonfinite metric')
            records.append({**{key: row[key] for key in METRIC_KEYS}, **m})
            formal = row['stage'] == 'formal'
            reasons = []
            if diag['crosscheck'] != 'pass':
                reasons.append('solver_disagreement')
            if any(m[key] is None for key in ('r2', 'r_full', 'r_trim')):
                reasons.append('undefined_metric')
            result = 'pending_review' if formal else 'development_only'
            if formal and k < 2 and d == 7 and m['r_trim'] is not None:
                result = 'r_trim_gt_0.98' if m['r_trim'] > .98 else 'r_trim_le_0.98'
                if m['r_trim'] <= .98:
                    reasons.append('below_paper_reference')
            if panel not in histograms:
                reasons.append('missing_panel_histogram')
            row.update(status='review' if reasons else 'complete', execution='complete',
                       protocol='pending_audit' if formal else 'development', result=result,
                       classification='approximate_reproduction' if formal else 'method_validation',
                       crosscheck=diag['crosscheck'], reason=';'.join(reasons),
                       prediction_path=f"results/predictions/{row['sample']}.npz",
                       model_path=f"models/{row['sample']}/d{d}.npz",
                       metrics_path='results/metrics.csv',
                       histogram_path='results/histograms.json' if panel in histograms else '')
    return histograms, records


METRIC_KEYS = ('panel', 'sample', 'observable', 'd', 'n_train', 'n')


def encoded(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + '\n').encode()


def csv_bytes(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def archive(**arrays):
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def publish(path, data, update=False):
    if path.exists():
        if sha(path) == hashlib.sha256(data).hexdigest():
            return
        require(update, f'preserve conflicting output, use a separate run: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.pending-' + uuid4().hex)
    with tmp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def analyze_sample(base, sample, size, const, columns, bins, rows):
    matrix, y, ids, train, test, counts = load_sample(base, sample, size, const)
    pred, models, diag = solve(matrix, y, train, test, columns)
    del matrix
    truth = y[test]
    hist, metrics_rows = summarize(rows, diag, y, train, test, pred, bins)
    outputs = {f'models/{sample}/d{d}.npz': archive(**arrays) for d, arrays in models.items()}
    if outputs:
        outputs[f'results/predictions/{sample}.npz'] = archive(
            id=ids, truth=truth, pred=pred, residual=pred-truth[:, :, None])
    return outputs, dict(tau1=counts, fits=diag), hist, metrics_rows


def run(base):
    base = base.resolve()
    stage = 'formal' if base == ROOT else base.name
    require(base == ROOT or (stage in ('smoke', 'bench', 'stability') and
                             base == ROOT / 'runs' / stage), 'invalid stage root')
    configs = ROOT / 'configs'
    cfg = read_json(configs / 'run.json')
    require(cfg['mass_norm'] == cfg['tau_norm'] == 'scalar_pt', 'unexpected normalization')
    size = cfg['stages'][stage]
    const, columns = graph_columns(read_json(configs / 'graphs.json'))
    bins = {k: np.asarray(v, dtype=float) for k, v in read_json(configs / 'bins.json').items()}
    for panel in PANELS:
        e = bins[panel]
        require(e.ndim == 1 and len(e) >= 2 and np.isfinite(e).all() and
                np.all(np.diff(e) > 0) and e[0] >= 0, f'invalid {panel} edges')
    require(sklearn.__version__ == '1.7.2' and linalg.lstsq.default_lapack_driver == 'gelsd',
            'reverify dense rank cutoff and LAPACK driver for this environment')
    inputs = {name: sha(configs / name) for name in ('run.json', 'graphs.json', 'bins.json')}
    inputs.update(stage=stage, code=sha(Path(__file__)), numpy=np.__version__,
                  scipy=scipy.__version__, sklearn=sklearn.__version__)
    # Hash bytes, not file dates, even on resume. No second matrix or data copy.
    for sample in SAMPLES:
        for folder, ext in [('data', 'npz'), ('features', 'npy')]:
            for path in (base / folder / sample).glob(f'*.{ext}'):
                if path.stem == 'split' or (len(path.stem) == 4 and path.stem.isdigit()):
                    inputs[path.relative_to(base).as_posix()] = sha(path)
    marker = base / 'results/analysis_manifest.json'
    previous = read_json(marker) if marker.exists() else None
    if previous:
        require(all(inputs.get(k) == v for k, v in previous['inputs'].items()),
                'changed inputs; preserve results and use another run')
        require(all(sha(base / name) == digest for name, digest in previous['outputs'].items()),
                'analysis output checksum failure')
        if previous['complete']:
            require(inputs == previous['inputs'], 'input file set changed')
            print(f"{stage}: verified completed analysis; review={previous['review']}")
            return 0
    all_rows, records, hist, outputs = [], [], {}, {}
    diagnostics = dict(solver='LinearRegression/gelsd', reference='Householder QR + gesvd',
                       mass_norm=cfg['mass_norm'], ratio='direct tau2/tau1', samples={})
    for sample in SAMPLES:
        print(f'{stage}: {sample}', flush=True)
        rows = status_rows(sample, stage)
        try:
            data, diag, panels, measures = analyze_sample(base, sample, size, const, columns,
                                                         bins, rows)
        except (OSError, KeyError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            reason = f'{type(exc).__name__}: {exc}'
            print(f'{sample}: {reason}', file=sys.stderr, flush=True)
            rows = status_rows(sample, stage)
            for row in rows:
                row['reason'] = reason
            diag = dict(error=reason)
        else:
            outputs.update(data)
            hist.update(panels)
            records.extend(measures)
        diagnostics['samples'][sample] = diag
        all_rows.extend(rows)
    key = lambda row: (row['panel'], row['d'])
    all_rows.sort(key=key)
    records.sort(key=key)
    complete = all(row['execution'] == 'complete' for row in all_rows)
    review = sum(row['status'] == 'review' for row in all_rows)
    outputs['results/diagnostics.json'] = encoded(diagnostics)
    outputs['results/histograms.json'] = encoded(hist)
    outputs['results/metrics.csv'] = csv_bytes(records, METRIC_KEYS + METRICS)
    outputs['results/panel_status.csv'] = csv_bytes(all_rows, tuple(all_rows[0]))
    if previous:
        require(previous['outputs'].keys() <= outputs.keys(), 'partial run lost evidence')
    for name, data in outputs.items():
        update = bool(previous) and name in previous['outputs'] and not name.endswith('.npz')
        publish(base / name, data, update=update)
    manifest = dict(complete=complete, review=review, inputs=inputs,
                    outputs={name: sha(base / name) for name in outputs})
    publish(marker, encoded(manifest), update=bool(previous))
    print(f'{stage}: {len(records)}/27 metrics rows; review={review}; complete={complete}')
    return 0 if complete else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    sys.exit(run(parser.parse_args().base))
