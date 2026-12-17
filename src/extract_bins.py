"""Recover x coordinates only, using the pinned arXiv v2 Figure 3 PDF."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'refs/1712.07124v2.pdf'
SHA = 'ca522763c0da1105123ed136eb9229a3c3ebf26bcadb862c1bd000bb1c906ad3'
PAGE = 31  # Zero-based PDF index, printed page 31.
CLIP = (119, 88, 493, 550)


def xcoords(drawing):
    return np.unique([point.x for op, *points in drawing['items'] if op == 'l'
                      for point in points])


def measure(page, panel, paths, i):
    frame = paths[i - 1]['rect']
    ticks = []
    for path in paths[i + 4:]:
        r = path['rect']
        if path['type'] != 'fs' or abs(r.y0 - frame.y1) > .001 or r.width > .001:
            break
        ticks.append(r.x0)
    words = page.get_text('words')
    labels = []
    for x in ticks:
        label, = [w[4] for w in words if abs((w[0]+w[2])/2-x) < .2
                  and 2 < w[1]-frame.y1 < 5]
        labels.append(label)
    values = np.array(labels, float)
    offsets = np.array(ticks) - frame.x0
    if len(ticks) < 4 or values[0] != 0 or not np.all(np.diff(values) > 0):
        raise ValueError(f'{panel}: missing x ticks')
    scale = (values @ offsets) / (values @ values)
    tick_error = abs(offsets - scale * values).max()
    x = xcoords(paths[i])
    if len(x) != 50 or abs(x[-1] - frame.x1) > .001 or x[0] < frame.x0:
        raise ValueError(f'{panel}: unexpected step support')
    grid = np.linspace(x[0], x[-1], len(x))
    errors = []
    for path in paths[i:i + 4]:
        xs = xcoords(path)
        errors.append(float(np.min(abs(xs[:, None] - grid), axis=1).max()))
    dashed = [path['dashes'].replace(' ', '') != '[]0' for path in paths[i+1:i+4]]
    if max(tick_error, *errors) > .001 or dashed != [panel == 'g'] * 3:
        raise ValueError(f'{panel}: check tick or step registration: {tick_error}, {errors}, {dashed}')
    edges = np.linspace((x[0]-frame.x0)/scale, (x[-1]-frame.x0)/scale, len(x))
    record = dict(frame_pt=list(frame), tick_x_pt=ticks, tick_text=labels,
                  pt_per_unit=scale, max_tick_error_pt=tick_error,
                  truth_path_index=i, step_x_pt=x.tolist(), max_grid_errors_pt=errors,
                  xlim=[0, edges[-1]], first_edge=edges[0], dx=edges[1]-edges[0],
                  bins=len(edges)-1, dashed=dashed)
    return edges.tolist(), record


def extract():
    if hashlib.sha256(PAPER.read_bytes()).hexdigest() != SHA:
        raise ValueError('Unexpected PDF; check source before extracting')
    with pymupdf.open(PAPER) as doc:
        version = next(line for line in doc[0].get_text().splitlines() if 'arXiv:' in line)
        page = doc[PAGE]
        if '1712.07124v2' not in version or 'Figure 3:' not in page.get_text():
            raise ValueError('Unexpected version or caption')
        paths = page.get_drawings()
        indices = [i for i,p in enumerate(paths) if p['type']=='f' and len(p['items']) > 100]
        evidence = dict(pdf=PAPER.name, sha256=SHA, version=version, pdf_index=PAGE,
                        clip_pt=CLIP, pymupdf=pymupdf.VersionBind, panels={})
        bins = {}
        for panel, i in zip('abcdefghi', indices, strict=True):
            bins[panel], evidence['panels'][panel] = measure(page, panel, paths, i)
        style = paths[indices[0]:indices[0]+4]
        evidence.update(truth_rgb=style[0]['fill'], alpha=style[0]['fill_opacity'],
                        pred_rgb=[p['color'] for p in style[1:]])
    return bins, evidence


if __name__ == '__main__':
    bins, evidence = extract()
    for name, obj in [('refs/axes.json', evidence), ('configs/bins.json', bins)]:
        target = ROOT / name
        payload = (json.dumps(obj, indent=2, allow_nan=False) + '\n').encode()
        if target.exists() and target.read_bytes() != payload:
            raise FileExistsError(f'{target} changed: preserve prior protocol')
        if not target.exists():
            target.write_bytes(payload)
        print(name, hashlib.sha256(payload).hexdigest())
    for p, e in bins.items():
        print(p, len(e)-1, e[0], e[-1], e[1]-e[0])
