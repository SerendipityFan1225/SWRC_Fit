"""Tests for Excel/CSV export, using real fitting results."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from openpyxl import load_workbook

from core.comparison import ComparisonEntry, ComparisonResult
from core.export import build_export_tables, export_excel, export_csv
from core.fitting import fit_model
from models import registry


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h = np.array([0,10,50,100,200,500,1000,5000,10000.])
        theta = np.array([.45,.44775,.405,.3375,.22995,.129,.0885,.0585,.054])
        d = SimpleNamespace(name="示例土样", source_path=Path("sample.csv"),
                            suction_type="total", suction_unit="MPa",
                            water_content_kind="gravimetric_percent", dry_density=1.5,
                            suction_kpa=h, theta=theta, source_rows=tuple(range(2,11)),
                            raw_suction=h/1000, raw_water_content=theta*100/1.5,
                            warnings=("示例提示",))
        entries = []
        for model_id in ("vg4","vg5","bc","gardner","kosugi","fx","tw","rn","durner","seki"):
            settings = {"theta_s":{"fixed":.45}} if model_id=="vg4" else None
            r = fit_model(model_id, h, theta, parameter_settings=settings)
            entries.append(ComparisonEntry(model_id, r.model_name, r))
        cls.comparison = ComparisonResult(d, tuple(entries), "AICc", 12, 42)

    def test_tables_and_units(self):
        t = build_export_tables(self.comparison)
        self.assertEqual(len(t),6)
        m = dict(t["Metadata"][1])
        self.assertEqual(m["suction_type"],"total")
        self.assertEqual(m["standard_suction_unit"],"kPa")
        self.assertEqual(m["residual_definition"],"predicted - observed")
        self.assertEqual(m["models_successful"],10)
        self.assertFalse(m["curve_extrapolation"])

    def test_rank_and_missing(self):
        headers, rows = build_export_tables(self.comparison)["Model_ranking"]
        records = {r[1]:dict(zip(headers,r)) for r in rows}
        for key in ("durner","seki"):
            self.assertIsNone(records[key]["AICc"])
            self.assertIsNone(records[key]["rank"])
        self.assertEqual(records["vg4"]["n_params"],3)

    def test_fixed_free_derived(self):
        _, rows = build_export_tables(self.comparison)["Parameters"]
        p = {(r[0],r[2]):r for r in rows}
        self.assertEqual(p["vg4","theta_s"][5],.45)
        self.assertEqual(p["vg4","theta_s"][6],"fixed")
        self.assertEqual(p["vg4","n"][6],"free")
        self.assertEqual(p["vg4","m"][6],"derived")
        self.assertAlmostEqual(p["vg4","m"][5],1-1/p["vg4","n"][5])

    def test_observations_and_residuals(self):
        c = self.comparison
        headers, rows = build_export_tables(c)["Observations"]
        cols = dict(zip(headers,zip(*rows)))
        np.testing.assert_array_equal(cols["suction_kpa"],c.data.suction_kpa)
        np.testing.assert_array_equal(cols["source_row"],c.data.source_rows)
        np.testing.assert_allclose(cols["vg4_residual"],c.entries[0].result.predicted-c.data.theta)

    def test_curve_evaluation_zero_and_endpoints(self):
        headers, rows = build_export_tables(self.comparison)["Fitted_curves"]
        cols = dict(zip(headers,zip(*rows)))
        h = np.asarray(cols["suction_kpa"])
        self.assertEqual(len(h),500)
        self.assertEqual(h[0],0)
        self.assertEqual(h[-1],10000)
        self.assertTrue(np.all(np.diff(h)>0))
        for e in self.comparison.entries:
            np.testing.assert_allclose(cols[e.model_id+"_theta_m3_m3"],
                                       registry.get(e.model_id).evaluate(h,e.result.parameters))

    def test_custom_range(self):
        t = build_export_tables(self.comparison, curve_points=12, suction_min_kpa=1,
                                suction_max_kpa=1e5)
        self.assertTrue(dict(t["Metadata"][1])["curve_extrapolation"])
        self.assertEqual(t["Fitted_curves"][1][0][0],1)
        self.assertEqual(t["Fitted_curves"][1][-1][0],1e5)

    def test_excel_roundtrip(self):
        with TemporaryDirectory() as directory:
            p = export_excel(self.comparison, Path(directory)/"result.xlsx")
            wb = load_workbook(p, data_only=True)
            try:
                self.assertEqual(len(wb.sheetnames),6)
                self.assertEqual(wb["Fitted_curves"].max_row,501)
                self.assertEqual(wb["Observations"]["B2"].value,0)
                self.assertIsInstance(wb["Observations"]["C2"].value,float)
                self.assertEqual(wb["Parameters"].freeze_panes,"A2")
                self.assertTrue(wb["Model_ranking"].auto_filter.ref)
                rows = list(wb["Model_ranking"].values)
                idx = rows[0].index("AICc")
                self.assertIsNone(next(r for r in rows[1:] if r[1]=="seki")[idx])
            finally:
                wb.close()

    def test_csv_roundtrip(self):
        with TemporaryDirectory() as directory:
            paths = export_csv(self.comparison,directory)
            self.assertEqual(len(paths),6)
            p = Path(directory)/"observations.csv"
            self.assertTrue(p.read_bytes().startswith(b"\xef\xbb\xbf"))
            with p.open(encoding="utf-8-sig",newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),9)
            self.assertAlmostEqual(float(rows[0]["theta_observed_m3_m3"]),.45)
            self.assertEqual(float(rows[0]["suction_kpa"]),0)

    def test_overwrite_protection(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)/"result.xlsx"
            export_excel(self.comparison,p)
            with self.assertRaises(FileExistsError):
                export_excel(self.comparison,p)
            export_excel(self.comparison,p,overwrite=True)
            export_csv(self.comparison,Path(directory)/"csv")
            with self.assertRaises(FileExistsError):
                export_csv(self.comparison,Path(directory)/"csv")

    def test_failed_model_is_preserved(self):
        c = self.comparison
        failed = ComparisonEntry("vg5","VG5",None,"test failure")
        result = ComparisonResult(c.data,(c.entries[0],failed),"AICc",12,42)
        t = build_export_tables(result)
        self.assertEqual(dict(t["Metadata"][1])["models_failed"],1)
        self.assertNotIn("vg5_predicted",t["Observations"][0])
        self.assertEqual(t["Diagnostics"][1][-1][-1],"test failure")

    def test_invalid_export_settings(self):
        for kwargs in ({"curve_points":1},{"suction_min_kpa":-1},
                       {"suction_min_kpa":100,"suction_max_kpa":10}):
            with self.assertRaises(ValueError):
                build_export_tables(self.comparison,**kwargs)
        with self.assertRaises(ValueError):
            export_excel(self.comparison,"wrong.csv")

    def test_original_data_unchanged(self):
        c = self.comparison
        h, theta = c.data.suction_kpa.copy(),c.data.theta.copy()
        p = dict(c.entries[0].result.parameters)
        build_export_tables(c)
        np.testing.assert_array_equal(h,c.data.suction_kpa)
        np.testing.assert_array_equal(theta,c.data.theta)
        self.assertEqual(p,c.entries[0].result.parameters)

    def test_formula_like_text(self):
        c = self.comparison
        d = SimpleNamespace(**vars(c.data))
        d.name = "=1+1"
        result = ComparisonResult(d,c.entries,"AICc",12,42)
        with TemporaryDirectory() as directory:
            p = export_excel(result,Path(directory)/"safe.xlsx")
            wb = load_workbook(p)
            try:
                self.assertEqual(wb["Metadata"]["B2"].data_type,"s")
                self.assertEqual(wb["Metadata"]["B2"].value,"=1+1")
            finally:
                wb.close()
            export_csv(result,directory)
            with (Path(directory)/"metadata.csv").open(encoding="utf-8-sig",newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[1][1],"'=1+1")


if __name__ == "__main__":
    unittest.main()
