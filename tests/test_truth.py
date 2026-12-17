"""Independent, read-only physics checks for the 3 x 100 development jets."""
from pathlib import Path
import struct
import numpy as np


def delta_phi(d):
    return np.arctan2(np.sin(d), np.cos(d))


def distance(y, phi, centers_y, centers_phi):
    return np.hypot(y[:, None] - centers_y, delta_phi(phi[:, None] - centers_phi))


def independent_truth(parts):
    """Use pair mass and exhaustive exclusive-kT E-scheme recombination, no FastJet."""
    pt, y, phi = parts.T
    i, j = np.tril_indices(len(pt), -1)
    mass = np.sqrt(np.sum(4 * pt[i] * pt[j] * (
        np.sinh((y[i] - y[j]) / 2)**2 + np.sin((phi[i] - phi[j]) / 2)**2)))
    axes = pt[:, None] * np.column_stack((np.cos(phi), np.sin(phi), np.sinh(y), np.cosh(y)))
    tau = [0., 0.]
    for n in range(len(pt), 0, -1):
        px, py, pz, e = axes[:n].T
        cy, cp = np.arctanh(pz / e), np.arctan2(py, px)
        if n <= 2:
            tau[n - 1] = np.average(distance(y, phi, cy, cp).min(axis=1), weights=pt)
        if n == 1:
            break
        pt2 = px*px + py*py
        dij = np.minimum.outer(pt2, pt2) * (distance(cy, cp, cy, cp) / 1000.)**2
        np.fill_diagonal(dij, np.inf)
        a, b = np.unravel_index(dij.argmin(), dij.shape)
        if not dij[a, b] < pt2.min():
            raise ValueError('Unexpected beam recombination before exclusive axes')
        axes[a] += axes[b]
        axes[b] = axes[n - 1]
    return np.array([mass, *tau])


def audit_first(path, attempt, parts):
    """Check packed event schema and raw-to-massless mapping of each constituent."""
    buf = path.read_bytes()
    idx, n = struct.unpack_from('<qi', buf)
    if idx != attempt or n <= 0 or len(buf) != 12 + 36*n:
        raise ValueError(f'Bad first-event audit header/length: {path}')
    raw = np.frombuffer(buf, dtype=[('pid', '<i4'), ('p4', '<f8', (4,))], offset=12)
    px, py, pz, e = raw['p4'][~np.isin(abs(raw['pid']), [12, 14, 16])].T
    pt = np.hypot(px, py)
    # Only finite-pT inputs in the open light cone can match a central constituent.
    ok = (pt > 0) & (np.abs(pz) < e)
    y, phi = np.arctanh(pz[ok] / e[ok]), np.arctan2(py[ok], px[ok])
    diffs = distance(parts[:, 1], parts[:, 2], y, phi)
    diffs += np.abs(parts[:, 0, None] - pt[ok]) / parts[:, 0, None]
    match = diffs.argmin(axis=1)
    if np.unique(match).size != len(parts) or diffs.min(axis=1).max() > 1e-10:
        raise ValueError(f'Constituents inconsistent with original event: {path}')


def test_smoke_truth():
    for sample in ('qcd', 'w', 'top'):
        path = Path('runs/smoke/data') / sample / '0000.npz'
        with np.load(path, allow_pickle=False) as data:
            offsets = data['offsets']
            particles = data['particles']
            np.testing.assert_equal(len(offsets), 101)
            audit_first(path.with_suffix('.audit'), data['attempt'][0], particles[:offsets[1]])
            observed = np.column_stack([data[key] for key in ('mass', 'tau1', 'tau2')])
            reference = np.array([independent_truth(particles[a:b])
                                  for a, b in zip(offsets[:-1], offsets[1:])])
            np.testing.assert_allclose(observed, reference, atol=1e-10, rtol=1e-8, equal_nan=False)
            np.testing.assert_array_equal(data['weight'], np.ones(100))
            print(sample, 'max_abs_mass_tau1_tau2', np.max(abs(observed-reference), axis=0),
                  'mass_GeV_p10_p50_p90', np.percentile(reference[:, 0], [10, 50, 90]))


if __name__ == '__main__':
    test_smoke_truth()
