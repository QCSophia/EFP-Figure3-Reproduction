"""Independent event and graph checks. No FastJet, EnergyFlow or production imports."""
from collections import Counter
import gzip
import heapq
import json
import math
from pathlib import Path
import struct

import numpy as np


DEGREES = (3, 6, 7)
R = 0.8
ATOL, RTOL = 1e-10, 1e-8
HEADER = struct.Struct('<qi')
FINAL = np.dtype([('pid', '<i4'), ('p4', '<f8', (4,))])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, label, extra=0.):
    """No silent broadcasting, nonfinite values, or tolerance changes."""
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, f'{label}: shape {a.shape} != {b.shape}')
    delta = np.abs(a - b)
    good = np.isfinite(delta) & (delta <= ATOL + RTOL * np.abs(b) + extra)
    if not good.all():
        i = np.unravel_index(np.argmin(good), good.shape)
        raise ValueError(f'{label}{i}: {a[i]} != {b[i]}, absolute error {delta[i]}')
    return float(delta.max(initial=0))


def read_event(path, attempt):
    buf = path.read_bytes()
    key, size = HEADER.unpack_from(buf)
    require(key == attempt and size > 0, f'{path}: invalid header or attempt {key} != {attempt}')
    require(len(buf) == HEADER.size + size * FINAL.itemsize, f'{path}: not exactly one event')
    record = np.frombuffer(buf, FINAL, offset=HEADER.size)
    require(np.isfinite(record['p4']).all(), f'{path}: nonfinite four-vector')
    return record


def massless_inputs(record):
    # y must come from the original E and pz, not from the momentum direction.
    visible = ~np.isin(record['pid'], [-16, -14, -12, 12, 14, 16])
    px, py, pz, energy = record['p4'][visible].T
    pt = np.hypot(px, py)
    mask = pt > 0
    pt, px, py, pz, energy = (v[mask] for v in (pt, px, py, pz, energy))
    require(pt.size > 0 and (energy > 0).all(), 'no usable particles or nonpositive energy')
    mt2 = (energy - np.abs(pz)) * (energy + np.abs(pz))
    min_m2 = float(np.min((mt2 - pt**2) / energy**2))
    require(min_m2 >= -RTOL, f'spacelike final particle: min(m^2/E^2)={min_m2}')
    # Preserve the original rapidity even for slightly off-shell photons.
    require(np.all((mt2 > 0) | ((mt2 == 0) & (pt**2 <= 4*np.finfo(float).eps*energy**2))),
            'invalid light cone')
    y = np.arcsinh(pz / np.sqrt(np.where(mt2 > 0, mt2, pt**2)))
    return np.column_stack((pt, y, np.arctan2(py, px))), {
        'min_final_m2_over_E2': min_m2,
        'neutrinos': int((~visible).sum()), 'zero_pt': int((~mask).sum()),
        'lightcone_roundoff': int((mt2 <= 0).sum())}


def p4(particles):
    pt, y, phi = particles.T
    return np.column_stack((pt*np.cos(phi), pt*np.sin(phi), pt*np.sinh(y), pt*np.cosh(y)))


def coordinates(vector):
    x, y, z, e = vector
    return math.hypot(x, y), 0.5*(math.log(e + z) - math.log(e - z)), math.atan2(y, x)


def cluster(particles, *, exclusive=False):
    """E-scheme sequential recombination. Heap entries refer to immutable node IDs.

    Return inclusive jets ordered by pT or the last two exclusive kt axes.
    For anti-kt omit pairs outside R: one of the beam distances is smaller.
    For exclusive kt on a single compact jet R=1000, the common factor cancels.
    """
    radius = 1000. if exclusive else R
    active, heap, jets = {}, [], []
    serial = 0

    def add(vector, leaves, polar):
        nonlocal serial
        i = serial
        serial += 1
        pt, y, phi = polar
        scale = pt**2 if exclusive else pt**-2
        for j, (_, _, (_, yj, phij), sj) in active.items():
            dy = y - yj
            if abs(dy) >= radius:
                continue
            d2 = dy*dy + math.remainder(phi - phij, math.tau)**2
            if d2 < radius*radius:
                heapq.heappush(heap, (min(scale, sj)*d2, j, i))
        heapq.heappush(heap, (scale*radius*radius, i, i))
        active[i] = (vector, leaves, polar, scale)

    for i, (vec, polar) in enumerate(zip(p4(particles).tolist(), particles.tolist())):
        add(vec, [i], polar)
    while len(active) > (2 if exclusive else 0):
        _, a, b = heapq.heappop(heap)
        if a not in active or b not in active:
            continue
        v, leaves, polar, _ = active.pop(a)
        if a == b:
            require(not exclusive, 'unexpected beam removal in exclusive kt')
            jets.append((polar, leaves))
        else:
            w, others, _, _ = active.pop(b)
            merged = [x+y for x, y in zip(v, w)]
            add(merged, leaves+others, coordinates(merged))
    if exclusive:
        return np.array([polar[1:] for _, _, polar, _ in active.values()])
    return sorted(jets, key=lambda jet: -jet[0][0])


def angular_difference(a, b):
    return (a - b + np.pi) % (2*np.pi) - np.pi


def compare_particles(raw, saved):
    require(raw.shape == saved.shape, f'constituents: {raw.shape} != {saved.shape}')
    # Match without assuming FastJet history order, and consume each match once.
    pool = list(range(len(saved)))
    max_delta = np.zeros(3)
    for x in raw:
        delta = saved[pool] - x
        delta[:, 2] = angular_difference(saved[pool, 2], x[2])
        score = np.abs(delta) / (ATOL + RTOL*np.abs(x))
        i = int(np.argmin(score.max(axis=1)))
        require(score[i].max() <= 1, f'unmatched constituent {x}, nearest delta {delta[i]}')
        max_delta = np.maximum(max_delta, np.abs(delta[i]))
        pool.pop(i)
    return max_delta.tolist()


def inspect_event(record, saved, row):
    particles, info = massless_inputs(record)
    jets = cluster(particles)
    (pt, y, phi), idx = jets[0]
    require(500 <= pt <= 550 and abs(y) < 1.7, f'global leading jet failed: pT={pt}, y={y}')
    selected = particles[idx]
    info.update(n_final=len(record), n_jets=len(jets), n_constituents=len(idx),
                runner_up_pt=jets[1][0][0] if len(jets) > 1 else None,
                constituent_max_abs=compare_particles(selected, saved))
    weights, rap, az = selected.T
    scalar = math.fsum(weights)
    z = weights / scalar
    dy = rap[:, None] - rap
    dp = angular_difference(az[:, None], az)
    # Stable exact hadron-collider mass, Eq. (2.7), not its small-angle truncation.
    mass2 = 2*weights @ (np.sinh(dy/2)**2 + np.sin(dp/2)**2) @ weights
    mass = math.sqrt(mass2)
    summed = tuple(map(math.fsum, p4(selected).T))
    axis1 = [coordinates(summed)[1:]]
    axis2 = cluster(selected, exclusive=True)

    def tau(axes):
        if len(axes) >= len(selected):
            return 0.
        distances = [np.hypot(rap - ya, angular_difference(az, pa)) for ya, pa in axes]
        return math.fsum(z * np.min(distances, axis=0))

    t1, t2 = tau(axis1), tau(axis2)
    rebuilt = dict(pt=pt, y=y, scalar_pt=scalar, mass=mass, tau1=t1, tau2=t2)
    deltas = {key: compare(row[key], val, key) for key, val in rebuilt.items()}
    deltas['phi'] = compare(angular_difference(row['phi'], phi), 0., 'phi')
    info.update(rebuilt, phi=phi, axis1_yphi=axis1, axes2_yphi=axis2.tolist(),
                abs_error=deltas, mass_over_scalar_pt=mass/scalar,
                tau21=t2/t1 if t1 > 0 else None)
    return info, z, np.hypot(dy, dp)


def edge_key(edges):
    return tuple(sorted(tuple(sorted(edge)) for edge in edges))


def graph_catalog(manifest, root):
    """Recover ordered graph identities from static library data, not a running engine."""
    source = Path(root)/'env/venv/Lib/site-packages/energyflow/data/efps_d_le_10.json.gz'
    with gzip.open(source, 'rt', encoding='utf-8') as stream:
        data = json.load(stream)
    specs, prime, factors = [], {}, {}
    for spec, edges, weights in zip(data['c_specs'], data['edges'], data['weights'], strict=True):
        if spec[2] <= 7:
            prime[spec[0], spec[2], spec[4]] = len(specs)
            specs.append((spec, [e for e, k in zip(edges, weights, strict=True) for _ in range(k)]))
    for spec, formula in zip(data['disc_specs'], data['disc_formulae'], strict=True):
        if spec[2] <= 7:
            pieces = [prime[tuple(key)] for key in formula]
            factors[len(specs)] = pieces
            offset, edges = 0, []
            for i in pieces:
                component, es = specs[i]
                edges.extend((a+offset, b+offset) for a, b in es)
                offset += component[0]
            specs.append((spec, edges))
    require(len(manifest) == len(specs) == 1000, 'missing or excess graph columns')
    for i, (g, (spec, edges)) in enumerate(zip(manifest, specs)):
        require(g['index'] == i and g['d'] == len(g['edges']) == spec[2], f'graph {i}: index/degree')
        require(edge_key(g['edges']) == edge_key(edges), f'graph {i}: edge multiset')
        for key, expected in zip('nedvkcph', spec):
            require(key not in g or g[key] == expected, f'graph {i}: metadata {key}')
    deg = np.array([s[2] for s, _ in specs])
    require(np.bincount(deg).tolist() == [1,1,3,8,23,66,212,686], 'Table 2, all graphs')
    require(np.bincount(deg[:len(prime)]).tolist() == [1,1,2,5,12,33,103,333], 'Table 2, primes')
    return deg, factors, [i for i, (s, _) in enumerate(specs) if s[5] == 4]


def low_graphs(z, distances, manifest):
    """All thirteen d<=3 EFPs via direct vertex sums classified by graph shape."""
    one = distances @ z
    two = (distances**2) @ z
    edge = z @ one
    double = z @ two
    chain = z @ (one**2)
    result = {}
    for g in manifest:
        if g['d'] > 3:
            continue
        multiplicities = Counter(edge_key(g['edges']))
        valences = Counter(i for pair in g['edges'] for i in pair)
        shape = tuple(sorted(valences.values(), reverse=True))
        if shape == (2, 2, 1, 1):
            # Disjoint double+single versus a connected three-edge path.
            value = double*edge if max(multiplicities.values()) == 2 else (z*one) @ distances @ (z*one)
        elif shape == (2, 2, 2):
            weighted = distances*z
            value = np.sum((weighted @ weighted)*weighted.T)
        else:
            value = {(): 1., (1,1): edge, (2,2): double, (2,1,1): chain,
                     (1,1,1,1): edge**2, (3,3): z @ ((distances**3) @ z),
                     (3,2,1): z @ (one*two), (3,1,1,1): z @ (one**3),
                     (2,1,1,1,1): chain*edge, (1,1,1,1,1,1): edge**3}[shape]
        result[g['index']] = value
    require(len(result) == 13, 'incomplete low-degree graph set')
    return np.array(list(result)), np.array(list(result.values()))
