"""Render EFP Fig. 3 from conserved test histograms; no model fitting here."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PANELS = 'abcdefghi'
SERIES = ('truth', 'd3', 'd6', 'd7')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def densities(panel, hist, bins):
    """Validate the common grid and keep all valid jets in the denominator."""
    edges = np.asarray(hist['edges'], dtype=float)
    if (edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all()
            or not np.array_equal(edges, bins) or np.any(np.diff(edges) <= 0)):
        raise ValueError(f'{panel}: invalid or stale bin edges')
    n = hist['n']
    if type(n) is not int or n <= 0:
        raise ValueError(f'{panel}: no valid jets')
    result = {}
    for key in SERIES:
        counts = hist['counts'][key]
        totals = [*counts, hist['under'][key], hist['over'][key]]
        if (len(counts) != len(edges) - 1 or any(type(x) is not int or x < 0 for x in totals)
                or sum(totals) != n):
            raise ValueError(f'{panel}/{key}: invalid counts or flows')
        result[key] = np.asarray(counts) / n / np.diff(edges)
    return edges, result


def stage_info(base):
    if base.resolve() == ROOT:
        return None
    stages = {'smoke': 100, 'bench': 1000, 'stability': 10000}
    if base.name not in stages:
        raise ValueError('Use project root or runs/{smoke,bench,stability}')
    return base.name, stages[base.name]


XLABEL = (r'$m_J/p_{T,J}$', r'$\tau_2^{(\beta=1)}$', r'$\tau_{21}^{(\beta=1)}$')
COLORS = ('#bcbd22', '#ff7f0e', '#d62728')
WIDTH, HEIGHT = 4.5, 5.5


def annotate(ax, panel, generator, stage, n):
    """Put metadata and legend on the same side as in the paper."""
    left = panel == 'c'
    x = .045 if left else .47
    sample = ('QCD', 'W', 'Top')[PANELS.index(panel) % 3]
    lines = [sample + ' Jets', generator + r', $\sqrt{s}=13$ TeV',
             r'$R=0.8,\ p_T\in [500,550]$ GeV', r'EFP $\beta=1$']
    texts = [ax.text(x, .965 - .052*j, text, va='top', transform=ax.transAxes,
                     fontsize=11 if j == 0 else 9, weight='normal' if j else 'bold')
             for j, text in enumerate(lines)]
    if stage:
        tag, size = stage
        ax.text(.5, -.222, f'DEV ONLY: {tag} | {size:,} jets/class | test n = {n:,}',
                color='#8c3221', transform=ax.transAxes, ha='center', va='center',
                fontsize=8.7, weight='bold')
    style = '--' if panel == 'g' else '-'
    handles = [Line2D([], [], color=c, lw=2, ls=style, label=rf'$d\leq {d}$')
               for c,d in zip(COLORS, (3,6,7))]
    handles.append(Patch(facecolor='#d0d0d0', label='Truth'))
    legend = ax.legend(handles=handles, loc='upper left' if left else 'upper right',
                       bbox_to_anchor=(x if left else .96, .735), fontsize=10.5,
                       frameon=False, borderaxespad=0, borderpad=0, labelspacing=.4,
                       handlelength=2.25, handletextpad=.6)
    return texts + [legend], style


def ceiling(ax, annotations, edges, series):
    """Reserve headroom only under text or legend; never suppress a peak."""
    renderer = ax.figure.canvas.get_renderer()
    boxes = [item.get_window_extent(renderer).transformed(ax.transAxes.inverted())
             for item in annotations]
    peaks = np.maximum.reduce(list(series.values()))
    top = peaks.max() * 1.055
    if not top:
        raise ValueError('No in-range observations')
    for j, box in enumerate(boxes):
        if (box.x1 > .997 or box.x0 < 0 or box.y0 < .05 or box.y1 > 1
                or any(box.overlaps(other) for other in boxes[:j])):
            raise ValueError(f'Annotation collision; check generator label: {box}')
        covered = ((edges[:-1] <= (box.x1+.018)*edges[-1]) &
                   (edges[1:] >= (box.x0-.018)*edges[-1]))
        top = max(top, peaks[covered].max(initial=0) / (box.y0-.035))
    return top


def draw(fig, slot, size, panel, data, tick_text, generator, stage, n):
    row, col = divmod(slot, size)
    ax = fig.add_axes([(.105+col)/size, (size-row-.75)/size, .855/size, .683/size])
    edges, series = data
    ax.set_xticks([float(t) for t in tick_text], labels=tick_text, fontsize=10)
    ax.set_xlim(0, edges[-1])
    ax.set_yticks([])
    ax.set_xlabel(XLABEL[PANELS.index(panel)//3], fontsize=12, labelpad=4)
    ax.set_ylabel('Cross-section (normalized)', fontsize=11, labelpad=8)
    ax.text(.5, -.312, f'({panel})', va='center', ha='center',
            transform=ax.transAxes, fontsize=18)
    annotations, style = annotate(ax, panel, generator, stage, n)
    ax.set_ylim(0, ceiling(ax, annotations, edges, series))
    ax.stairs(series['truth'], edges, fill=True, facecolor='#d0d0d0', linewidth=0)
    for key, color in zip(SERIES[1:], COLORS):
        ax.stairs(series[key], edges, color=color, linewidth=1.85, linestyle=style)


def comparison(out, ref):
    """Import the cited original only here, alongside the independent PDF."""
    import hashlib
    paper = ROOT / 'refs' / ref['pdf']
    if hashlib.sha256(paper.read_bytes()).hexdigest() != ref['sha256']:
        raise ValueError('Reference PDF checksum mismatch')
    with (pymupdf.open(paper) as original, pymupdf.open(out/'Figure3.pdf') as new,
          pymupdf.open() as doc):
        page = doc.new_page(width=2040, height=1310)
        page.insert_text((50, 46), 'Reference  |  Komiske, Metodiev & Thaler, arXiv:1712.07124v2, p. 31, Fig. 3', fontsize=22)
        page.insert_text((1070, 46), 'Independent reconstruction  |  Test distributions', fontsize=22)
        page.show_pdf_page(pymupdf.Rect(20, 68, 1000, 1288), original, ref['pdf_index'],
                           clip=pymupdf.Rect(ref['clip_pt']))
        page.show_pdf_page(pymupdf.Rect(1040, 68, 2020, 1288), new, 0)
        temp = out/'comparison.pending.pdf'
        doc.save(temp, deflate=True, no_new_id=True)
        temp.replace(out/'comparison.pdf')


def save(fig, target, **kwargs):
    temp = target.with_suffix('.pending' + target.suffix)
    fig.savefig(temp, **kwargs)
    temp.replace(target)


def main(base):
    stage = stage_info(base)
    generator = read_json(ROOT/'configs/labels.json')['generator']
    bins = read_json(ROOT/'configs/bins.json')
    ref = read_json(ROOT/'refs/axes.json')
    hist = read_json(base/'results/histograms.json')
    inputs = {p: densities(p, hist[p], bins[p]) for p in PANELS}
    expected = stage[1]//4 if stage else 50000
    for p in PANELS:
        if hist[p]['n'] > expected or (p not in 'ghi' and hist[p]['n'] != expected):
            raise ValueError(f'{p}: test size inconsistent with base')
    out = base/'figures'
    out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({'font.family':'DejaVu Serif', 'mathtext.fontset':'cm',
                         'pdf.fonttype':42, 'path.simplify':False, 'axes.linewidth':.85}):
        for panels in [PANELS, *PANELS]:
            size = 3 if len(panels) == 9 else 1
            fig = Figure(figsize=(size*WIDTH, size*HEIGHT), dpi=144)
            FigureCanvasAgg(fig)
            for j, p in enumerate(panels):
                draw(fig, j, size, p, inputs[p], ref['panels'][p]['tick_text'],
                     generator, stage, hist[p]['n'])
            name = 'Figure3' if size == 3 else 'Figure3'+panels
            save(fig, out/(name+'.pdf'), metadata={'CreationDate':None})
            if size == 3:
                save(fig, out/'Figure3.png', dpi=320)
            fig.clear()
    comparison(out, ref)
    print('Rendered nine panels, composite PDF/PNG and comparison in', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    main(parser.parse_args().base)
