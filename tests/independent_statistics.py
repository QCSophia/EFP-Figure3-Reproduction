"""Pairwise scores, histogram checks and independent SVG from held-out arrays."""
import csv
import math
from html import escape

import numpy as np

from independent_physics import DEGREES, compare, require


SAMPLES = ('qcd', 'w', 'top')
TARGETS = ('mass_pt', 'tau2', 'tau21')
PANELS = 'abcdefghi'
SERIES = ('truth', 'd3', 'd6', 'd7')


def read_table(path):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        require(len(set(reader.fieldnames)) == len(reader.fieldnames), f'{path}: duplicate columns')
        for row in reader:
            key = row['panel'], int(row['d'])
            require(None not in row and key not in result, f'{path}: malformed or duplicate {key}')
            result[key] = row
    require(set(result) == {(p, d) for p in PANELS for d in DEGREES}, f'{path}: expected 27 groups')
    return result


def correlation(x, y):
    a, b = x - np.mean(x), y - np.mean(y)
    norm = math.sqrt((a @ a)*(b @ b))
    return float(a @ b)/norm if norm else None


def quartiles(x):
    return np.quantile(x, [0.25, 0.75], method='linear')


def statistics(truth, pred, edges):
    n = len(pred)
    require(n >= 2 and len(truth) == n, 'insufficient paired observations')
    errors = pred - truth
    centered = truth - np.mean(truth)
    tss = centered @ centered
    sse = errors @ errors
    lo, hi = np.quantile(pred, [.05, .95], method='linear')
    keep = (pred >= lo) & (pred <= hi)
    # Equal-size empirical distributions: sorted matching is optimal in 1D.
    t, p = np.sort(truth), np.sort(pred)
    support = np.union1d(t, p)
    gap = np.searchsorted(t, support, side='right') - np.searchsorted(p, support, side='right')
    return dict(n=n, mae=np.mean(abs(errors)), rmse=math.sqrt(sse/n),
                r2=1-sse/tss if tss else None,
                r_full=correlation(truth, pred), r_trim=correlation(truth[keep], pred[keep]),
                q05=lo, q95=hi, n_trim=int(keep.sum()), ks=np.max(abs(gap))/n,
                w1=np.mean(abs(t-p)), negative_rate=np.mean(pred < 0),
                outside_rate=np.mean((pred < 0) | (pred > edges[-1])),
                truth_outside_rate=np.mean((truth < 0) | (truth > edges[-1])),
                hist_outside_rate=np.mean((pred < edges[0]) | (pred > edges[-1])),
                truth_hist_outside_rate=np.mean((truth < edges[0]) | (truth > edges[-1])),
                truth_sd=np.std(truth), pred_sd=np.std(pred),
                truth_iqr=np.diff(quartiles(truth))[0], pred_iqr=np.diff(quartiles(pred))[0])


def binned(values, edges):
    """CDF differences: left closed, right open except the last bin."""
    values = np.sort(values)
    require(np.isfinite(values).all() and len(values), 'invalid histogram input')
    loc = np.searchsorted(values, edges, side='left')
    loc[-1] = np.searchsorted(values, edges[-1], side='right')
    counts = np.diff(loc)
    under, over = int(loc[0]), int(len(values)-loc[-1])
    require(int(counts.sum()) + under + over == len(values), 'lost histogram entries')
    density = counts / (len(values) * np.diff(edges))
    compare(np.dot(density, np.diff(edges)), 1 - (under + over)/len(values), 'density area')
    return counts.tolist(), under, over, density


def histogram(panel, series, edges, saved):
    n = len(series['truth'])
    require(edges.shape == (50,) and np.isfinite(edges).all() and edges[0] >= 0
            and np.all(np.diff(edges) > 0), f'{panel}: invalid bins')
    compare(np.diff(edges), np.full(49, (edges[-1]-edges[0])/49), panel+' uniform bins')
    require(np.array_equal(edges, saved['edges']) and type(saved['n']) is int and n == saved['n'],
            f'{panel}: inconsistent edges/n')
    out = dict(n=n, edges=edges.tolist(), counts={}, under={}, over={}, density={})
    for key in ('counts','under','over'):
        require(set(saved[key]) == set(SERIES), f'{panel}: incomplete {key}')
    for name, data in series.items():
        require(len(data) == n, f'{panel}/{name}: inconsistent test mask')
        counts, under, over, density = binned(data, edges)
        for k, computed in [('under', under), ('over', over), ('counts', counts)]:
            observed = saved[k][name]
            require(np.asarray(observed).dtype.kind in 'iu' and computed == observed,
                    f'{panel}/{name}: {k} {observed} != {computed}')
            out[k][name] = computed
        out['density'][name] = density.tolist()
    return out


def check_rows(base, stage, row, status, scores, sample, observable, panel, degree):
    label = f'{panel}/d{degree}'
    for rec in (row, status):
        require(rec['sample'] == sample and rec['observable'] == observable, f'{label}: row mapping')
        for key in ('n_train','n'):
            require(int(rec[key]) == scores[key], f'{label}: {key} mismatch')
    for key, value in scores.items():
        if key in ('hist_outside_rate','truth_hist_outside_rate','truth_sd','pred_sd',
                   'truth_iqr','pred_iqr') and key not in row:
            continue
        if value is None:
            require(row[key].lower() in ('', 'nan'), f'{label}: undefined {key}')
        elif isinstance(value, int):
            require(int(row[key]) == value, f'{label}: {key} mismatch')
        else:
            compare(float(row[key]), value, f'{label}: {key}')
    require(status['stage'] == stage, f'{label}: wrong stage')
    # Check presence, not the analyst's conclusions.
    for key in ('status', 'execution', 'protocol', 'result', 'classification'):
        require(status[key].strip(), f'{label}: missing status field {key}')
    for key, rel in [('split', f'data/{sample}/split.npz'),
                     ('prediction', f'results/predictions/{sample}.npz'),
                     ('model', f'models/{sample}/d{degree}.npz'), ('metrics', 'results/metrics.csv'),
                     ('histogram', 'results/histograms.json'), ('diagnostics', 'results/diagnostics.json')]:
        path = (base/status[key+'_path']).resolve()
        require(path == (base/rel).resolve() and path.is_file(), f'{label}: {key} evidence path')


def verify_panels(base, stage, sample, arrays, train_count, tables, bins, histograms, report):
    metrics, statuses = tables
    for j, target in enumerate(TARGETS):
        panel = PANELS[j*3 + SAMPLES.index(sample)]
        edges = np.asarray(bins[panel], dtype=float)
        mask = np.isfinite(arrays['truth'][:, j])
        truth = arrays['truth'][mask, j]
        series = {'truth': truth}
        scores = {}
        for k, d in enumerate(DEGREES):
            pred = arrays['pred'][mask, j, k]
            series['d'+str(d)] = pred
            values = statistics(truth, pred, edges)
            values['n_train'] = int(train_count[j])
            check_rows(base, stage, metrics[panel, d], statuses[panel, d], values,
                       sample, target, panel, d)
            scores[str(d)] = values
        hist = histogram(panel, series, edges, histograms[panel])
        report[panel] = dict(sample=sample, observable=target, metrics=scores, histogram=hist)


def redraw(hist, stage, generator):
    """Emit a single independent plot. No Matplotlib state, caches or source pixels."""
    edges = np.asarray(hist['edges'])
    heights = hist['density']
    peak = max(max(v) for v in heights.values())
    require(peak > 0, 'no visible entries in (g)')
    x = 90 + 760*edges/edges[-1]
    bottom = 452
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="555" viewBox="0 0 900 555">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" font-size="16" fill="#202935">',
             '<text x="90" y="32" font-size="22" font-weight="bold">(g) QCD jets · Independent redraw</text>',
             f'<text x="850" y="32" text-anchor="end">{stage.upper()} · N = {hist["n"]:,}</text>',
             f'<text x="90" y="61">{escape(generator)} · √s = 13 TeV · R = 0.8 · 500 ≤ pT ≤ 550 GeV · EFP β = 1</text>']
    colors = ('#bcbfc4', '#719400', '#de7800', '#bf3136')
    for k, (name, color) in enumerate(zip(SERIES, colors)):
        path = f'M{x[0]:.4f},{bottom}'
        for edge, height in zip(x[1:], heights[name]):
            path += f' V{bottom-310*height/peak:.4f} H{edge:.4f}'
        path += f' V{bottom}'
        style = (f'fill="{color}"' if not k else
                 f'fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="8 4"')
        parts.append(f'<path d="{path}" {style}/>')
        pos = 95 + k*188
        label = 'Truth' if not k else f'd ≤ {DEGREES[k-1]}'
        parts.append(f'<path d="M{pos},94 h36" stroke="{color}" stroke-width="{12 if not k else 3}"'
                     + (' stroke-dasharray="8 4"' if k else '') + '/>')
        parts.append(f'<text x="{pos+44}" y="99">{label}</text>')
    parts += ['<path d="M90 120 V452 H850" fill="none" stroke="#202935"/>',
              '<text transform="translate(42,286) rotate(-90)" text-anchor="middle">Cross-section (normalized)</text>',
              '<text x="470" y="511" text-anchor="middle" font-size="21">τ₂₁ (β = 1)</text>']
    for tick in np.arange(0, edges[-1], .5):
        pos = 90 + 760*tick/edges[-1]
        parts += [f'<path d="M{pos},452 v6" stroke="#202935"/>',
                  f'<text x="{pos}" y="477" text-anchor="middle">{tick:.1f}</text>']
    tails = ' · '.join(f'{name}: {hist["under"][name]}/{hist["over"][name]}' for name in SERIES)
    parts.append(f'<text x="90" y="540" font-size="14">Under/overflow (included in N) — {tails}</text></g></svg>')
    return '\n'.join(parts)
