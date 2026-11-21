"""科研绘图回归测试：无需 Qt 窗口。"""

import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import get_backend
from matplotlib.figure import Figure

from models import registry
from core.fitting import fit_model
from core.plotting import (PlotOptions, CurveStyle, plot_swrc, plot_residuals,
                           plot_observed_predicted, plot_metric, save_figure)


class PlottingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h = np.r_[0., np.geomspace(1, 10000, 15)]
        theta = .05 + .4 / np.sqrt(1 + (.01*h)**2)
        entries = []
        for model_id in ("vg4", "vg5", "bc", "gardner", "kosugi", "fx", "tw", "rn", "durner", "seki"):
            result = fit_model(model_id, h, theta, n_starts=8)
            entries.append(SimpleNamespace(model_id=model_id, success=result.success, result=result))
        cls.c = SimpleNamespace(data=SimpleNamespace(suction_kpa=h, theta=theta,
                                                      suction_type="total"), entries=entries)

    def test_ten_continuous_curves(self):
        fig = plot_swrc(self.c)
        ax = fig.axes[0]
        self.assertIsInstance(fig, Figure)
        self.assertEqual(len(ax.lines), 10)
        self.assertEqual(len(ax.lines[0].get_xdata()), 500)
        self.assertEqual(ax.get_xscale(), "log")
        self.assertEqual(ax.get_xlabel(), "Total suction (kPa)")
        for line, entry in zip(ax.lines, self.c.entries):
            np.testing.assert_allclose(line.get_ydata(), registry.get(entry.model_id)
                                       .evaluate(line.get_xdata(), entry.result.parameters))

    def test_zero_log_exclusion(self):
        ax = plot_swrc(self.c, model_ids=["vg4"]).axes[0]
        data = ax.collections[0].get_offsets()
        self.assertEqual(len(data), len(self.c.data.theta)-1)
        self.assertTrue(np.all(data[:,0] > 0))
        self.assertIn("omitted", ax.texts[0].get_text())

    def test_zero_linear_and_symlog(self):
        for scale in ("linear", "symlog"):
            ax = plot_swrc(self.c, PlotOptions(suction_scale=scale)).axes[0]
            self.assertEqual(ax.get_xscale(), scale)
            self.assertEqual(ax.collections[0].get_offsets()[0,0], 0)
            self.assertEqual(ax.lines[0].get_xdata()[0], 0)

    def test_reverse_axes_units(self):
        ax = plot_swrc(self.c, PlotOptions(suction_axis="y", suction_unit="MPa",
                       theta_unit="percent", suction_scale="linear"), ["vg4"]).axes[0]
        np.testing.assert_allclose(ax.collections[0].get_offsets()[:,0], self.c.data.theta*100)
        np.testing.assert_allclose(ax.collections[0].get_offsets()[:,1], self.c.data.suction_kpa/1000)
        self.assertIn("MPa", ax.get_ylabel())
        self.assertIn("%", ax.get_xlabel())

    def test_chinese_label(self):
        ax = plot_swrc(self.c, PlotOptions(language="zh")).axes[0]
        self.assertIn("总吸力", ax.get_xlabel())
        self.assertNotIn("基质吸力", ax.get_xlabel())

    def test_matric_osmotic_unknown_labels(self):
        for kind, expected in (("matric","Matric suction"), ("osmotic","Osmotic suction"),
                               ("unknown","Suction")):
            c = SimpleNamespace(data=SimpleNamespace(suction_kpa=self.c.data.suction_kpa,
                                    theta=self.c.data.theta, suction_type=kind), entries=self.c.entries)
            self.assertEqual(plot_swrc(c, model_ids="vg4").axes[0].get_xlabel(), expected+" (kPa)")

    def test_residual_definition(self):
        ax = plot_residuals(self.c, PlotOptions(suction_scale="linear"), ["vg4"]).axes[0]
        r = self.c.entries[0].result
        np.testing.assert_allclose(ax.collections[0].get_offsets()[:,1], r.predicted-r.observed)
        self.assertEqual(list(ax.lines[0].get_ydata()), [0,0])

    def test_parity(self):
        ax = plot_observed_predicted(self.c, model_ids=["vg4"]).axes[0]
        xy = ax.collections[0].get_offsets()
        np.testing.assert_allclose(xy[:,0], self.c.data.theta)
        np.testing.assert_allclose(xy[:,1], self.c.entries[0].result.predicted)
        self.assertEqual(ax.get_xlim(), ax.get_ylim())

    def test_metric_missing_not_zero(self):
        entries = [SimpleNamespace(model_id="vg4", success=True, result=SimpleNamespace(metrics={"AICc":None})),
                   SimpleNamespace(model_id="vg5", success=True, result=SimpleNamespace(metrics={"AICc":-120.}))]
        c = SimpleNamespace(data=self.c.data, entries=entries)
        ax = plot_metric(c).axes[0]
        self.assertEqual(len(ax.patches), 1)
        self.assertEqual(ax.patches[0].get_width(), -120)
        self.assertIn("VG4", ax.get_title())

    def test_metric_sort(self):
        ax = plot_metric(self.c, "RMSE").axes[0]
        values = [p.get_width() for p in ax.patches]
        self.assertEqual(values, sorted(values))

    def test_custom_style_and_limits(self):
        o = PlotOptions(suction_min_kpa=10, suction_max_kpa=1000,
                        curve_styles={"vg4":CurveStyle(color="red", linewidth=3, label="My VG")})
        ax = plot_swrc(self.c, o, ["vg4"]).axes[0]
        self.assertEqual(ax.lines[0].get_color(), "red")
        self.assertEqual(ax.lines[0].get_linewidth(), 3)
        self.assertEqual(ax.lines[0].get_label(), "My VG")
        self.assertEqual(ax.get_xlim(), (10,1000))
        self.assertTrue(np.all(ax.collections[0].get_offsets()[:,0]>=10))
        self.assertTrue(np.all(ax.collections[0].get_offsets()[:,0]<=1000))

    def test_invalid_settings(self):
        for kwargs in ({"suction_min_kpa":0}, {"suction_axis":"z"}, {"dpi":0},
                       {"suction_min_kpa":100,"suction_max_kpa":10}, {"language":"x"}):
            with self.assertRaises(ValueError):
                PlotOptions(**kwargs)
        with self.assertRaises(ValueError):
            plot_swrc(self.c, model_ids=["missing"])

    def test_files_and_backend(self):
        backend = get_backend(auto_select=False)
        fig = plot_swrc(self.c, model_ids=["vg4"])
        with TemporaryDirectory() as directory:
            for ext in ("png","svg","pdf","tiff"):
                path = save_figure(fig, Path(directory)/("figure."+ext), dpi=100)
                self.assertGreater(path.stat().st_size, 100)
            with self.assertRaises(ValueError):
                save_figure(fig, Path(directory)/"figure.txt")
        self.assertEqual(get_backend(auto_select=False), backend)

    def test_no_data_mutation(self):
        h, theta = self.c.data.suction_kpa.copy(), self.c.data.theta.copy()
        plot_swrc(self.c)
        plot_residuals(self.c)
        plot_observed_predicted(self.c)
        np.testing.assert_array_equal(h, self.c.data.suction_kpa)
        np.testing.assert_array_equal(theta, self.c.data.theta)


if __name__ == "__main__":
    unittest.main()
