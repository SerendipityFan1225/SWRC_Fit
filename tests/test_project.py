"""Project file round-trip, validation, and integration tests."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook

from core.comparison import ComparisonResult, ComparisonEntry, compare_models
from core.data_io import SWRCData
from core.export import export_excel
from core.parameters import ParameterSetting
from core.plotting import CurveStyle, PlotOptions, plot_swrc
from core.project import save_project, load_project


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h = np.array([0,10,50,100,200,500,1000,5000,10000.])
        theta = np.array([.45,.44775,.405,.3375,.22995,.129,.0885,.0585,.054])
        cls.data = SWRCData(name="伊犁黄土示例",source_path=Path("missing_source/demo.csv"),
                            sheet_name=None,suction_type="total",suction_unit="MPa",
                            water_content_kind="gravimetric_percent",raw_suction=h/1000,
                            raw_water_content=theta*100/1.5,suction_kpa=h,theta=theta,
                            source_rows=tuple(range(2,11)),dry_density=1.5,
                            particle_density=2.7,water_density=1.,warnings=("示例提示",))
        cls.settings = {"vg4":{"theta_s":ParameterSetting(fixed=.45),
                               "alpha":{"initial":.01,"lower":.0001,"upper":.1}}}
        cls.c = compare_models(cls.data, parameter_settings=cls.settings)
        if cls.c.n_successful != 10:
            raise AssertionError("All ten example models must succeed")

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"sample.swrcproj"

    def save(self,**kwargs):
        return save_project(self.c,self.path,**kwargs)

    def modify(self, edit):
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        edit(payload)
        self.path.write_text(json.dumps(payload),encoding="utf-8")

    def test_complete_roundtrip(self):
        self.save(name="项目一",notes="中文备注")
        p = load_project(self.path)
        self.assertEqual(p.name,"项目一")
        self.assertEqual(p.notes,"中文备注")
        self.assertEqual(p.comparison.n_successful,10)
        self.assertEqual(p.comparison.ranking_metric,"AICc")
        for a,b in zip(p.comparison.entries,self.c.entries):
            self.assertEqual(a.result.parameters,b.result.parameters)
            self.assertEqual(a.result.metrics,b.result.metrics)
            np.testing.assert_array_equal(a.result.predicted,b.result.predicted)
            np.testing.assert_array_equal(a.result.residuals,b.result.residuals)

    def test_raw_metadata_and_readonly(self):
        self.save()
        d = load_project(self.path).data
        self.assertEqual(d.suction_type,"total")
        self.assertEqual(d.suction_unit,"MPa")
        self.assertEqual(d.source_rows,self.data.source_rows)
        self.assertEqual(d.source_path.name,"demo.csv")
        np.testing.assert_array_equal(d.raw_water_content,self.data.raw_water_content)
        self.assertFalse(d.theta.flags.writeable)

    def test_settings_and_plot_options(self):
        opts = PlotOptions(language="zh",suction_scale="symlog",
                           curve_styles={"vg4":CurveStyle(color="red")})
        self.save(parameter_settings=self.settings,plot_options=opts)
        p=load_project(self.path)
        self.assertEqual(p.parameter_settings["vg4"]["theta_s"]["fixed"],.45)
        self.assertEqual(p.parameter_settings["vg4"]["alpha"]["lower"],.0001)
        self.assertEqual(p.plot_options,opts)

    def test_no_refitting_and_no_source_file(self):
        self.save()
        with patch("core.comparison.fit_model",side_effect=AssertionError("No refitting")):
            p=load_project(self.path)
            self.assertEqual(p.comparison.entries[0].result.fixed_parameters,{"theta_s":.45})
            self.assertEqual(p.comparison.entries[0].result.metrics["n_params"],3)

    def test_reexport_and_plot(self):
        self.save()
        p=load_project(self.path)
        fig=plot_swrc(p.comparison,p.plot_options)
        self.assertEqual(len(fig.axes[0].lines),10)
        excel=export_excel(p.comparison,self.path.with_suffix(".xlsx"))
        wb=load_workbook(excel,read_only=True)
        try:
            self.assertEqual(len(wb.sheetnames),6)
        finally:
            wb.close()

    def test_missing_metrics_remain_none(self):
        self.save()
        p=load_project(self.path)
        self.assertIsNone(p.comparison.entries[-1].result.metrics["AICc"])

    def test_failed_model_roundtrip(self):
        c=ComparisonResult(self.data,(self.c.entries[0],ComparisonEntry("vg5","VG5",None,"failure")),
                           "AICc",12,42)
        save_project(c,self.path)
        p=load_project(self.path)
        self.assertEqual(p.comparison.n_failed,1)
        self.assertEqual(p.comparison.entries[1].error,"failure")

    def test_data_only_project(self):
        c=ComparisonResult(self.data,(),"AICc",12,42)
        save_project(c,self.path)
        self.assertEqual(load_project(self.path).comparison.n_models,0)

    def test_overwrite_protection(self):
        self.save()
        with self.assertRaises(FileExistsError):
            self.save()
        self.save(overwrite=True,name="changed")
        self.assertEqual(load_project(self.path).name,"changed")

    def test_invalid_version(self):
        self.save()
        self.modify(lambda p:p.update(schema_version=99))
        with self.assertRaises(ValueError):
            load_project(self.path)

    def test_model_version_mismatch(self):
        self.save()
        self.modify(lambda p:p["entries"][0]["result"].update(model_version="unknown"))
        with self.assertRaises(ValueError):
            load_project(self.path)

    def test_corrupted_prediction(self):
        self.save()
        self.modify(lambda p:p["entries"][0]["result"]["predicted"].__setitem__(0,.1))
        with self.assertRaises(ValueError):
            load_project(self.path)

    def test_corrupted_metrics(self):
        self.save()
        self.modify(lambda p:p["entries"][0]["result"]["metrics"].update(RMSE=123))
        with self.assertRaises(ValueError):
            load_project(self.path)

    def test_corrupted_data(self):
        self.save()
        self.modify(lambda p:p["data"]["suction_kpa"].__setitem__(0,-1))
        with self.assertRaises(ValueError):
            load_project(self.path)

    def test_invalid_json_and_duplicate_keys(self):
        self.path.write_text('{"format":"a","format":"b"}',encoding="utf-8")
        with self.assertRaises(ValueError):
            load_project(self.path)
        self.path.write_text('{"bad":NaN}',encoding="utf-8")
        with self.assertRaises(ValueError):
            load_project(self.path)


if __name__=="__main__":
    unittest.main()
