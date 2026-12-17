"""Read-only inputs; the CLI publishes a separate JSON evidence ledger and one SVG."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from independent_physics import (ATOL, RTOL, DEGREES, angular_difference, compare,
                                 graph_catalog, inspect_event, low_graphs, p4, read_event, require)
from independent_statistics import (PANELS, SAMPLES, TARGETS, read_table, redraw, verify_panels)


ROOT = Path(__file__).resolve().parents[1]
STAGES = {'smoke': 100, 'bench': 1000, 'stability': 10000, 'formal': 200000}
SHARD = 512
ID_UNIT = 10**9
JET_FIELDS = ('pt', 'y', 'phi', 'mass', 'scalar_pt', 'tau1', 'tau2', 'weight')
EPS = np.finfo(np.float64).eps


def load(path):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, f'{path}: duplicate key {k}')
            result[k] = v
        return result
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream, object_pairs_hook=unique)


def array(record, key, shape, dtype=np.float64, *, finite=True):
    x = record[key]
    require(x.shape == shape and x.dtype == dtype, f'{key}: {x.shape}, {x.dtype}, expected {shape}, {dtype}')
    if finite:
        require(np.isfinite(x).all(), f'{key}: nonfinite entries')
    return x


def stage_config(stage):
    config = load(ROOT/'configs/run.json')
    require(config['stages'] == STAGES and config['keys'] == list(SAMPLES)
            and config['audit_per_shard'] == 1 and config['shard'] == SHARD, 'run contract differs')
    require(config['mass_norm'] == config['tau_norm'] == 'scalar_pt'
            and config['beta'] == config['kappa'] == 1, 'observable convention differs')
    split_seeds = config['development_split_seeds'] + [config['split_seed']]
    require(split_seeds == [71207121, 71207122, 71207123, 71207124], 'unexpected split seeds')
    used, starts = set(), {}
    for i, (phase, n) in enumerate(STAGES.items()):
        for sample, seed in zip(SAMPLES, config['seed_start'], strict=True):
            start = int(seed) + config['stage_interval']*i
            stream = range(start, start + math.ceil(n/SHARD))
            require(start > 0 and stream[-1] <= 900000000 and used.isdisjoint(stream),
                    'invalid or overlapping generator seeds across classes/stages')
            used.update(stream)
            if phase == stage:
                starts[sample] = start
    return split_seeds[list(STAGES).index(stage)], starts


def check_files(data, features, n):
    stems = [f'{i:04d}' for i in range(math.ceil(n/SHARD))]
    for path, suffix in [(data, '.npz'), (data, '.audit'), (features, '.npy')]:
        names = {f.name for f in path.glob('*'+suffix)}
        expected = {stem+suffix for stem in stems}
        if suffix == '.npz':
            expected.add('split.npz')
        require(names == expected, f'{path}: missing/excess files {sorted(names ^ expected)[:6]}')
    return stems


def split_and_draw(path, n, seed, formal):
    ntrain = 3*n//4
    with np.load(path, allow_pickle=False) as z:
        ids = array(z, 'id', (n,), np.int64)
        train = array(z, 'train', (ntrain,), np.int64)
        test = array(z, 'test', (n-ntrain,), np.int64)
    permutation = np.random.Generator(np.random.PCG64(seed)).permutation(n)
    require(np.array_equal(np.r_[train, test], permutation), 'not the locked PCG64 split/order')
    require(len(np.unique(ids)) == n and not np.intersect1d(ids[train], ids[test]).size,
            'duplicate IDs or training/test overlap')
    lookup = np.full(n, -1, dtype=int)
    lookup[test] = np.arange(len(test))
    available = np.flatnonzero(lookup[::SHARD] >= 0)
    if formal:
        require(len(available) >= 30, 'fewer than 30 raw held-out events')
        draw = available[np.linspace(0, len(available)-1, 30, dtype=int)]
    else:
        # Audit all available dev raw records; no membership changes if none held out.
        draw = np.arange(math.ceil(n/SHARD))
    return ids, test, lookup, set(draw.tolist()), len(available)


def models_and_outputs(base, sample, deg, test_ids):
    models = {}
    for d, p in zip(DEGREES, (12, 313, 999)):
        with np.load(base/'models'/sample/f'd{d}.npz', allow_pickle=False) as model:
            columns = array(model, 'columns', (p,), np.int64)
            selected = np.flatnonzero((deg > 0) & (deg <= d))
            require(np.array_equal(columns, selected), f'd{d}: wrong manifest columns, order or intercept')
            models[d] = (columns, array(model, 'coef', (3,p)), array(model, 'intercept', (3,)))
    n = len(test_ids)
    with np.load(base/'results/predictions'/f'{sample}.npz', allow_pickle=False) as z:
        require(np.array_equal(test_ids, array(z, 'id', (n,), np.int64)), 'incorrect prediction IDs/order')
        outputs = {k: array(z, k, (n,3) if k == 'truth' else (n,3,3), finite=False)
                   for k in ('truth','pred','residual')}
    return models, outputs


def verify_shard(path, ids, seed):
    n = len(ids)
    with np.load(path, allow_pickle=False) as z:
        require(np.array_equal(ids, array(z, 'id', (n,), np.int64)), 'split/shard ID order')
        attempts = ids % ID_UNIT
        require(np.all(ids//ID_UNIT == seed) and attempts[0] > 0 and (np.diff(attempts) > 0).all(),
                'wrong seed, repeated or unordered attempt')
        if 'seed' in z:
            require(z['seed'].shape == () and z['seed'].item() == seed, 'stored seed')
        if 'attempt' in z:
            require(np.array_equal(attempts, array(z, 'attempt', (n,), np.int64)), 'stored attempts')
        offsets = array(z, 'offsets', (n+1,), np.int64)
        require(offsets[0] == 0 and np.all(np.diff(offsets) > 0), 'invalid constituent offsets')
        particles = array(z, 'particles', (int(offsets[-1]),3))
        row = {k: array(z, k, (n,), finite=(k!='tau1')) for k in JET_FIELDS}
    require((particles[:,0] > 0).all() and (row['weight'] == 1).all(), 'nonpositive pT or nonunit weight')
    require(np.all((row['pt'] >= 500) & (row['pt'] <= 550) & (abs(row['y']) < 1.7)), 'stored cut')
    require((row['mass'] >= 0).all() and (row['tau2'] >= 0).all()
            and np.all((row['tau1'] >= 0) | np.isnan(row['tau1']))
            and not np.isinf(row['tau1']).any(), 'invalid mass or subjettiness')
    scalar = np.add.reduceat(particles[:,0], offsets[:-1])
    x, y, z, energy = np.add.reduceat(p4(particles), offsets[:-1], axis=0).T
    pt = np.hypot(x, y)
    m2 = (energy-z)*(energy+z) - pt*pt
    # Compare squared masses with an explicit sequential-sum roundoff budget.
    rounding = 16*EPS*np.diff(offsets)*energy**2
    require(np.all(m2 >= -rounding), 'negative mass squared beyond summation error')
    errors = dict(scalar_pt=compare(row['scalar_pt'], scalar, 'scalar_pt'),
                  pt=compare(row['pt'], pt, 'vector_pt'),
                  y=compare(row['y'], np.arctanh(z/energy), 'rapidity'),
                  phi=compare(angular_difference(row['phi'], np.arctan2(y,x)), np.zeros(n), 'phi'),
                  mass_squared=compare(row['mass']**2, m2, 'm2', rounding))
    valid = np.isfinite(row['tau1']) & (row['tau1'] > 0)
    ratio = np.divide(row['tau2'], row['tau1'], out=np.full(n,np.nan), where=valid)
    truth = np.column_stack((row['mass']/row['scalar_pt'], row['tau2'], ratio))
    require(np.isfinite(ratio[valid]).all(), 'nonfinite ratio at positive denominator')
    return row, particles[:offsets[1]], int(attempts[-1]), truth, errors


def check_features(path, n, factors):
    x = np.load(path, mmap_mode='r', allow_pickle=False)
    require(x.shape == (n,1000) and x.dtype == np.float64, 'feature matrix shape/type')
    require(np.isfinite(x).all() and (x >= 0).all(), 'nonfinite or negative EFP')
    compare(x[:,0], np.ones(n), 'constant column')
    # All 510 disconnected graphs on every row. Check relative error even for tiny products.
    matrix = np.asarray(x)
    products = np.empty((n,len(factors)))
    for j, indices in enumerate(factors.values()):
        products[:,j] = matrix[:,indices].prod(axis=1)
    actual = matrix[:,list(factors)]
    mismatch = np.abs(actual-products) > (32*EPS*np.abs(products) + np.finfo(float).tiny)
    if mismatch.any():
        i,j = np.argwhere(mismatch)[0]
        raise ValueError(f'graph product row {i} column {list(factors)[j]}')
    return matrix


def prediction_check(pred, mask, idx, selected, coef, intercept, d, summary):
    """Retry discrepancies with accurate summation and a scale-sensitive ceiling."""
    expected = np.einsum('ij,kj->ik', selected, coef, optimize=False) + intercept
    diff = np.abs(pred - expected)
    require(np.isfinite(diff[mask]).all(), f'd{d}: invalid predicted values')
    beyond = mask & (diff > ATOL + RTOL*np.abs(expected))
    summary['max_abs'] = max(summary['max_abs'], float(diff[mask].max(initial=0)))
    summary['outside_ordinary'] += int(beyond.sum())
    summary['values_checked'] += int(mask.sum())
    for i,j in np.argwhere(beyond):
        terms = [intercept[j], *(selected[i] * coef[j])]
        accurate = math.fsum(terms)
        scale = math.fsum(map(abs, terms))
        extra = 16*EPS*scale
        error = float(abs(pred[i,j] - accurate))
        test_pos = int(idx[i])
        compare(pred[i,j], accurate, f'd{d} test {test_pos} {TARGETS[j]} (fsum)', extra)
        summary['max_bound'] = max(summary['max_bound'], extra)
        if error > summary['max_fsum_abs']:
            summary['max_fsum_abs'] = error
            summary['worst_fsum'] = dict(test_position=test_pos, observable=TARGETS[j],
                                         replay=accurate, archived=pred[i,j], abs_sum=scale)


def check_test_rows(x, truth, lookup, models, outputs, stats):
    use = lookup >= 0
    idx = lookup[use]
    expected = truth[use]
    mask = np.isfinite(expected)
    actual = outputs['truth'][idx]
    require(np.isnan(actual[~mask]).all(), 'invalid truth must be NaN')
    compare(actual[mask], expected[mask], 'held-out truth')
    for k, (d, (columns, coef, intercept)) in enumerate(models.items()):
        pred = outputs['pred'][idx,:,k]
        residual = outputs['residual'][idx,:,k]
        require(np.isnan(pred[~mask]).all() and np.isnan(residual[~mask]).all(),
                f'd{d}: invalid ratio predictions/residuals must be NaN')
        compare(residual[mask], (pred-actual)[mask], f'd{d} residual sign or values')
        selected = x[use][:,columns]
        prediction_check(pred, mask, idx, selected, coef, intercept, d, stats[d])


def raw_check(record, row, particles, x, manifest, models, outputs, pos, stem, key):
    event, z, dr = inspect_event(record, particles, {k:v[0] for k,v in row.items()})
    idx, low = low_graphs(z, dr, manifest)
    event.update(id=str(key), shard=stem, partition='test' if pos >= 0 else 'train',
                 test_position=int(pos) if pos >= 0 else None,
                 low_efp_max_abs=compare(x[idx], low, 'raw EFP degree <=3'), predictions={})
    if pos >= 0:
        raw_truth = [event['mass_over_scalar_pt'], event['tau2'], event['tau21']]
        for i, value in enumerate(raw_truth):
            if value is None:
                require(np.isnan(outputs['truth'][pos,i]), 'raw invalid ratio not masked')
            else:
                compare(outputs['truth'][pos,i], value, f'raw truth {TARGETS[i]}')
    for k, (d, (columns, coef, intercept)) in enumerate(models.items()):
        # At d=3 every input is independently reconstructed. Higher d use stored columns.
        features = x.copy()
        if d == 3:
            features[idx] = low
        values = [math.fsum([b, *(features[columns]*w)]) for b,w in zip(intercept,coef)]
        result = dict(replayed=values, raw_inputs_only=(d == 3))
        if pos >= 0:
            valid = np.isfinite(outputs['truth'][pos])
            observed = outputs['pred'][pos,:,k][valid]
            scale = x[columns] @ abs(coef).T + abs(intercept)
            # Account explicitly for dot-product roundoff and perturbed raw EFP values.
            propagated = abs(features[columns]-x[columns]) @ abs(coef).T
            bound = 16*EPS*scale + propagated
            result['max_abs'] = compare(observed, np.asarray(values)[valid], f'raw d{d}', bound[valid])
            result['max_input_propagation'] = float(propagated.max())
        event['predictions'][str(d)] = result
    return event


def audit_class(base, stage, sample, seed, split_seed, manifest, deg, factors, aggregate, rec):
    n = STAGES[stage]
    data, features = base/'data'/sample, base/'features'/sample
    stems = check_files(data, features, n)
    ids, test, lookup, draws, overlap = split_and_draw(data/'split.npz', n, split_seed, stage=='formal')
    models, outputs = models_and_outputs(base, sample, deg, ids[test])
    stats = {d: dict(max_abs=0., max_fsum_abs=0., max_bound=0., outside_ordinary=0, values_checked=0,
                     columns=len(models[d][0])) for d in models}
    rec.update(n=n, n_train=n-len(test), n_test=len(test), split_seed=split_seed,
               id_overlap=0, raw_test_available=overlap, raw=[], shards=[], predictions=stats)
    train_counts = np.zeros(3,dtype=np.int64)
    invalid, attempts = 0, 0
    signatures = []
    maxima = np.zeros(len(deg))
    minima = np.full(len(deg), np.inf)
    for i, stem in enumerate(stems):
        rec['checking_shard'] = stem
        sl = slice(i*SHARD, (i+1)*SHARD)
        key, positions = ids[sl], lookup[sl]
        sh, first_jet, last, truth, error = verify_shard(data/(stem+'.npz'), key, seed+i)
        invalid += int(np.isnan(truth[:,2]).sum())
        attempts += last
        train_counts += np.isfinite(truth[positions < 0]).sum(axis=0)
        signatures.append(np.column_stack([sh[k] for k in ('pt','y','phi','mass','scalar_pt','tau2')]))
        x = check_features(features/(stem+'.npy'), len(key), factors)
        maxima = np.maximum(maxima, x.max(axis=0))
        minima = np.minimum(minima, x.min(axis=0))
        check_test_rows(x, truth, positions, models, outputs, stats)
        raw = read_event(data/(stem+'.audit'), int(key[0]) % ID_UNIT)
        if i in draws:
            rec['raw'].append(raw_check(raw, sh, first_jet, x[0], manifest, models, outputs,
                                        positions[0], stem, int(key[0])))
        rec['shards'].append(dict(stem=stem, seed=seed+i, first_id=str(key[0]), last_id=str(key[-1]),
                                  n=len(key), n_test=int((positions>=0).sum()), max_abs=error))
    rec.pop('checking_shard')
    frozen = np.flatnonzero((deg > 0) & (maxima == minima))
    require(not len(frozen), f'constant positive-degree columns: {frozen[:10]}')
    rec.update(nonconstant_features=int(np.sum(deg > 0)), raw_checked=len(rec['raw']), raw_test_checked=sum(a['partition']=='test' for a in rec['raw']),
               invalid_ratio=invalid, valid_train=train_counts.tolist(), attempts=attempts)
    require(rec['raw_checked'] >= (30 if stage=='formal' else 1), 'raw sample below minimum')
    require(all(m['values_checked'] == np.isfinite(outputs['truth']).sum() for m in stats.values()),
            'incomplete prediction checks')
    flow = aggregate['cutflow']
    require(flow['attempts'] == attempts and attempts >= flow['generated'] >= flow['pass_y'] >= flow['selected'] == n,
            'cutflow vs shard counts or attempts')
    require(aggregate['train'] == n-len(test) and aggregate['test'] == len(test)
            and aggregate['split_seed'] == split_seed, 'cutflow vs split')
    if 'zero_tau1' in flow:
        require(flow['zero_tau1'] == invalid, 'undefined denominator count vs cutflow')
    return outputs, train_counts, np.concatenate(signatures)


def physics_context(panels):
    refs, ratios = {}, {}
    for panel in PANELS:
        row = panels[panel]['metrics']['7']
        if panel <= 'f':
            r = row['r_trim']
            refs[panel] = dict(r_trim=r, above_098=r > .98 if r is not None else None)
        else:
            ratios[panel] = dict(r_trim=row['r_trim'], ks=row['ks'], w1=row['w1'],
                                 sd_pred_over_truth=row['pred_sd']/row['truth_sd'] if row['truth_sd'] else None,
                                 iqr_pred_over_truth=row['pred_iqr']/row['truth_iqr'] if row['truth_iqr'] else None)
    return dict(d7_reference=refs, d7_tau21=ratios, affects_exit_code=False)


def audit(base, stage, report):
    results = base/'results'
    split_seed, starts = stage_config(stage)
    manifest = load(ROOT/'configs/graphs.json')
    deg, factors, hard = graph_catalog(manifest, ROOT)
    report['graphs'] = dict(by_degree=np.bincount(deg).tolist(),
                            columns_including_constant=[int((deg<=d).sum()) for d in DEGREES],
                            composite_count=len(factors), library_chi4_indices=hard,
                            paper_chi4_count=4)
    bins = load(ROOT/'configs/bins.json')
    histograms = load(results/'histograms.json')
    require(set(bins) == set(histograms) == set(PANELS), 'expected nine histograms')
    tables = read_table(results/'metrics.csv'), read_table(results/'panel_status.csv')
    aggregate = load(results/'cutflow.json')
    signatures = []
    for sample in SAMPLES:
        rec = report['samples'][sample] = {}
        try:
            arrays, counts, keys = audit_class(base, stage, sample, starts[sample], split_seed,
                                               manifest, deg, factors, aggregate[sample], rec)
            signatures.append(keys)
            verify_panels(base, stage, sample, arrays, counts, tables, bins, histograms, report['panels'])
        except Exception as exc:
            report['errors'].append(f'{sample}: {type(exc).__name__}: {exc}')
    if report['errors']:
        return None
    keys = np.concatenate(signatures)
    repeats = len(keys)-len(np.unique(keys,axis=0))
    report['duplicate_kinematic_signatures'] = repeats
    require(repeats == 0, f'{repeats} repeated jet signatures; investigate duplicate events')
    report['context'] = physics_context(report['panels'])
    report['groups_checked'] = sum(len(p['metrics']) for p in report['panels'].values())
    require(report['groups_checked'] == 27, 'incomplete result matrix')
    return redraw(report['panels']['g']['histogram'], stage, load(ROOT/'configs/labels.json')['generator'])


def publish(path, text):
    temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    if Path.cwd().resolve() != ROOT or not base.is_relative_to(ROOT) or not base.is_dir():
        parser.error('run from project root with an existing in-project BASE')
    stage = 'formal' if base == ROOT or base.name == 'full' else base.name
    if stage not in STAGES:
        parser.error('BASE must be the project root or a smoke/bench/stability/formal/full directory')
    results = base/'results'
    if not results.resolve().is_relative_to(base):
        parser.error('results must stay inside BASE')
    results.mkdir(exist_ok=True)
    report = dict(stage=stage, scope='development checks only' if stage != 'formal' else 'formal artifact checks only',
                  formal_verdict=None, base=base.relative_to(ROOT).as_posix(), errors=[], samples={}, panels={},
                  atol=ATOL, rtol=RTOL, redraw=None,
                  limitations=['Hashes verified separately by lead; no independent refit.',
                               'Only reserved accepted events can be reclustered; no rejection history.',
                               'Stored axes unavailable: independent axes tested via tau1 and tau2.',
                               'Raw EFP replay through d=3; d=6,7 use persisted features.'])
    try:
        svg = audit(base, stage, report)
        if svg is not None:
            publish(results/'independent_g.svg', svg)
            report['redraw'] = 'results/independent_g.svg'
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
    report['checks_complete'] = not report['errors'] and report['redraw'] is not None
    if not report['checks_complete']:
        report['limitations'].append('Incomplete evidence. Ignore any previous redraw in this directory.')
    publish(results/'independent.json', json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('stage','checks_complete','errors','redraw')}))
    return 0 if report['checks_complete'] else 1


if __name__ == '__main__':
    sys.exit(main())
