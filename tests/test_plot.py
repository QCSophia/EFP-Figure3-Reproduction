"""No model samples or reference heights are used by these unit tests."""
import unittest
from pathlib import Path

import numpy as np

from src import extract_bins, plot


class TestPlot(unittest.TestCase):
    def test_reference(self):
        bins, evidence = extract_bins.extract()
        self.assertEqual(bins, plot.read_json(plot.ROOT/'configs/bins.json'))
        for p, record in evidence['panels'].items():
            self.assertEqual(record['bins'], 49)
            self.assertEqual(record['xlim'], [0, bins[p][-1]])
            self.assertEqual(bins[p][0] == 0, p in 'eh')
            self.assertLess(max(record['max_grid_errors_pt']), .001)
        self.assertAlmostEqual(bins['g'][-1], 1.86429, places=5)

    def test_counts(self):
        edges = [.1, .2, .4]
        h = dict(edges=edges, n=10, counts={k:[3,4] for k in plot.SERIES},
                 under=dict.fromkeys(plot.SERIES, 2), over=dict.fromkeys(plot.SERIES, 1))
        x, y = plot.densities('a', h, edges)
        for v in y.values():
            np.testing.assert_allclose(v, [3,2])
            self.assertAlmostEqual(v @ np.diff(x), .7)
        with self.assertRaises(ValueError):
            plot.densities('a', h, [0,.2,.4])
        h['under']['d6'] = 1
        with self.assertRaises(ValueError):
            plot.densities('a', h, edges)

    def test_stage(self):
        self.assertIsNone(plot.stage_info(plot.ROOT))
        self.assertEqual(plot.stage_info(Path('runs/bench')), ('bench', 1000))
        with self.assertRaises(ValueError):
            plot.stage_info(Path('runs/unclassified'))

    def test_annotation_boxes_without_plotting_data(self):
        labels = plot.ROOT/'configs/labels.json'
        generator = plot.read_json(labels)['generator'] if labels.exists() else 'PYTHIA 8.315'
        with plot.mpl.rc_context({'font.family':'DejaVu Serif','mathtext.fontset':'cm'}):
            for p in plot.PANELS:
                fig = plot.Figure(figsize=(plot.WIDTH, plot.HEIGHT), dpi=144)
                renderer = plot.FigureCanvasAgg(fig).get_renderer()
                ax = fig.add_axes([.105, .25, .855, .683])
                artists, ls = plot.annotate(ax, p, generator, ('stability',10000), 2500)
                warning = ax.texts[-1].get_window_extent(renderer).transformed(fig.transFigure.inverted())
                self.assertLess(warning.x1, .98)
                self.assertGreater(warning.x0, .02)
                self.assertEqual(ls == '--', p == 'g')
                bounds = [art.get_window_extent(renderer).transformed(ax.transAxes.inverted())
                          for art in artists]
                for j,b in enumerate(bounds):
                    self.assertLess(b.x1, .997, (p,j,b))
                    self.assertGreater(b.x0, 0)
                    self.assertFalse(any(b.overlaps(a) for a in bounds[:j]), (p,j,b))
                fig.clear()


if __name__ == '__main__':
    unittest.main()
