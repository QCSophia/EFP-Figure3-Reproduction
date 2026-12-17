"""Exact degree <= 7 EFPs, with column identity supplied by EnergyFlow."""
import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path

import energyflow as ef
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'configs/graphs.json'
MEASURE = dict(beta=1, kappa=1, normed=True, coords='ptyphim')


def basis():
    return ef.EFPSet('d<=7', measure='hadr', **MEASURE)


def catalog(efps):
    """Export raw edge multiplicities, EnergyFlow specs, and exact factor IDs."""
    rows = []
    for i, (spec, graph) in enumerate(zip(efps.specs, efps.graphs(), strict=True)):
        row = dict(zip(efps.cols.tolist(), map(int, spec), strict=True))
        row.update(index=i, edges=[[int(a), int(b)] for a, b in graph])
        if row['d'] != len(graph):
            raise ValueError(f'Inconsistent degree at column {i}')
        rows.append(row)
    if Counter(r['d'] for r in rows) != dict(enumerate([1,1,3,8,23,66,212,686])):
        raise ValueError('All graph counts differ from Table 2(a)')
    primes = [r for r in rows if r['p'] == 1]
    if Counter(r['d'] for r in primes) != dict(enumerate([1,1,2,5,12,33,103,333])):
        raise ValueError('Prime graph counts differ from Table 2(a)')
    # EnergyFlow 1.4.0 calc_disc uses these factors. Verify them by reconstructing
    # every disconnected edge list rather than trusting the private attribute.
    composites = [r for r in rows if r['p'] > 1]
    for r, ids in zip(composites, efps._disc_col_inds, strict=True):
        r['factors'] = [primes[j]['index'] for j in ids]
        edges, offset = [], 0
        for j in ids:
            edges.extend([[a+offset, b+offset] for a, b in primes[j]['edges']])
            offset += primes[j]['n']
        if edges != r['edges'] or offset != r['n'] or len(ids) != r['p']:
            raise ValueError(f'Invalid component mapping at column {r["index"]}')
    return rows


def write_manifest():
    data = (json.dumps(catalog(basis()), separators=(',', ':')) + '\n').encode()
    if MANIFEST.exists():
        if MANIFEST.read_bytes() != data:
            raise FileExistsError('Graph catalog changed; preserve the previous run first')
    else:
        with MANIFEST.open('xb') as file:
            file.write(data)
    print(f'{MANIFEST}: verified 1000 columns including constant')


def quartic_kind(edges):
    """Identify K4 and its three one-edge extensions by topology, not index."""
    counts = Counter(tuple(sorted(e)) for e in edges)
    degree = Counter(i for e in counts for i in e)
    if len(degree) == 4 and len(counts) == 6 and len(edges) in (6, 7):
        return len(edges)-6
    if len(degree) == 5 and len(counts) == len(edges) == 7:
        if sorted(degree.values()) == [1, 3, 3, 3, 4]:
            return 2
        if sorted(degree.values()) == [2, 3, 3, 3, 3]:
            return 3
    raise ValueError(f'Unexpected quartic graph: {edges}')


class Plan:
    """Eliminate low-degree vertices and intern the common contractions.

    Vector 0 is z, matrix 1 is D. A negative ID denotes a transposed matrix.
    Each remaining vertex carries a vector. Each ordered edge (a,b) carries
    a matrix indexed by (i_a,i_b). Parallel edges multiply pointwise.
    """
    def __init__(self):
        self.ops = []
        self.ids = {}
        self.symmetric = {1}

    def intern(self, key):
        if key not in self.ids:
            self.ids[key] = 2 + len(self.ops)
            self.ops.append(key)
        return self.ids[key]

    def transpose(self, a):
        return a if a in self.symmetric else -a

    def product(self, a, b, matrix=False):
        pair = tuple(sorted((a,b)))
        result = self.intern(('mul', *pair))
        if matrix:
            rev = tuple(sorted((self.transpose(a), self.transpose(b))))
            if rev == pair:
                self.symmetric.add(result)
            else:
                self.ids['mul', *rev] = self.transpose(result)
        return result

    def path(self, a, v, b):
        # A diag(v) B^T; reversed endpoints produce the transpose.
        result = self.intern(('path', a, v, b))
        if a == b:
            self.symmetric.add(result)
        else:
            self.ids['path', b, v, a] = -result
        return result

    def compile(self, graph):
        vertices = dict.fromkeys(range(graph['n']), 0)
        adj = {i: {} for i in vertices}

        def link(i, j, matrix):
            if j in adj[i]:
                matrix = self.product(adj[i][j], matrix, matrix=True)
            adj[i][j] = matrix
            adj[j][i] = self.transpose(matrix)

        for i, j in graph['edges']:
            link(i, j, 1)
        while len(vertices) > 1:
            def priority(i):
                # Prefer an existing path over another cubic matrix product.
                nbr = list(adj[i])
                v = vertices[i]
                if len(nbr) == 2:
                    a, b = (adj[j][i] for j in nbr)
                    return (2, ('path', a, v, b) not in self.ids, v != 0, abs(a)+abs(b))
                return (len(nbr), v != 0, v)
            i = min(vertices, key=priority)
            v = vertices.pop(i)
            nbr = list(adj.pop(i))
            if len(nbr) == 1:
                j, = nbr
                msg = self.intern(('mv', adj[j].pop(i), v))
                vertices[j] = self.product(vertices[j], msg)
            elif len(nbr) == 2:
                j, k = nbr
                link(j, k, self.path(adj[j].pop(i), v, adj[k].pop(i)))
            else:
                raise ValueError(f'Unsupported topology at {graph["index"]}')
        return next(iter(vertices.values()))


class Engine:
    """Create once per worker. Input: (M,3) rows of pT in GeV, y, phi in radians."""
    def __init__(self):
        self.efps = basis()
        self.rows = catalog(self.efps)
        if MANIFEST.exists() and json.loads(MANIFEST.read_bytes()) != self.rows:
            raise ValueError('Manifest does not match installed EnergyFlow')
        self.degrees = np.array([r['d'] for r in self.rows], dtype=int)
        self.measure = ef.Measure('hadr', **MEASURE)
        self.plan = plan = Plan()
        self.pendant = plan.intern(('mv', 1, 0))
        self.subdivision = plan.path(1, 0, 1)
        self.roots = []
        quartic = {}
        disc, factors = [], []
        for r in self.rows:
            if r['p'] > 1:
                disc.append(r['index'])
                factors.append(r['factors'])
            elif r['c'] == 4:
                quartic[quartic_kind(r['edges'])] = r['index']
            else:
                self.roots.append((r['index'], plan.compile(r)))
        if len(self.roots) != 486 or len(quartic) != 4 or len(disc) != 510:
            raise ValueError('Unexpected graph partition; check EnergyFlow version')
        self.quartic = [quartic[i] for i in range(4)]
        self.disc = np.array(disc)
        self.factor_indices = np.array([j for f in factors for j in f])
        self.starts = np.cumsum([0] + list(map(len, factors[:-1])))
        lib = ctypes.CDLL(str(Path(__file__).with_name('efp_kernel.dll')))
        self.kernel = lib.efp_quartic
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS, ALIGNED')
        self.kernel.argtypes = [ctypes.c_size_t] + [array]*5
        self.kernel.restype = None

    def compute(self, jet):
        data = np.asarray(jet, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != 3 or not len(data):
            raise ValueError('Expected nonempty (M,3) constituents')
        if not np.all(np.isfinite(data)) or np.any(data[:,0] <= 0):
            raise ValueError('Expected finite constituents with positive pT')
        if not np.isfinite(data[:,0].sum()):
            raise ValueError('Nonfinite scalar pT sum')
        # EnergyFlow assumes a common 2*pi interval. Fold only multi-turn inputs.
        if np.ptp(data[:,2]) > 2*np.pi:
            data = data.copy()
            data[:,2] %= 2*np.pi
        z, D = self.measure.evaluate(data)
        if z.shape != (len(data),) or D.shape != (len(data), len(data)):
            raise ValueError('Invalid EnergyFlow measure shape')
        cache = [z, D]
        for op in self.plan.ops:
            kind, a, b = op[:3]
            x = cache[a] if a >= 0 else cache[-a].T
            y = cache[b] if b >= 0 else cache[-b].T
            if kind == 'mul':
                cache.append(x*y)
            elif kind == 'mv':
                cache.append(x @ y)
            else:
                c = op[3]
                cache.append((x*y) @ (cache[c].T if c >= 0 else cache[-c]))
        out = np.empty(len(self.rows))
        for i, root in self.roots:
            out[i] = cache[root].sum()
        values = np.empty(4)
        self.kernel(len(z), z, D, cache[self.subdivision], cache[self.pendant], values)
        out[self.quartic] = values
        out[self.disc] = np.multiply.reduceat(out[self.factor_indices], self.starts)
        if not np.isfinite(out).all():
            raise FloatingPointError('Nonfinite EFP result')
        return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', action='store_true', required=True)
    parser.parse_args()
    write_manifest()
