"""Explicit column mapping and unit conversion for CSV/XLSX files."""
from pathlib import Path
import pandas as pd
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QFormLayout, QComboBox,
                               QLabel, QLineEdit, QDialogButtonBox, QMessageBox)
from core.data_io import load_swrc_data
from core.units import suction_to_kpa, water_content_to_theta


def add_options(combo, choices):
    for label, value in choices:
        combo.addItem(label, value)


def set_choice(combo, value):
    index = combo.findData(value)
    if index >= 0:
        combo.setCurrentIndex(index)


class ImportDialog(QDialog):
    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.data = None
        self.setWindowTitle("导入实验数据 · 列与单位映射")
        self.resize(560, 490)
        layout = QVBoxLayout(self)
        label = QLabel(str(self.path)); label.setWordWrap(True)
        layout.addWidget(label)
        form = QFormLayout(); layout.addLayout(form)
        self.sheet = QComboBox(); self.h = QComboBox(); self.theta = QComboBox(); self.weight = QComboBox()
        self.kind = QComboBox(); self.unit = QComboBox(); self.suction_type = QComboBox()
        self.dry = QLineEdit(); self.particle = QLineEdit(); self.water = QLineEdit("1.0")
        self.dry.setPlaceholderText("质量含水率、饱和度转换时填写")
        self.particle.setPlaceholderText("饱和度转换时填写")
        add_options(self.suction_type, [("基质吸力", "matric"), ("总吸力", "total"),
                                        ("渗透吸力", "osmotic"), ("未指定", "unknown")])
        set_choice(self.suction_type, "unknown")
        for unit in ("kPa", "MPa", "Pa", "cmH2O", "mH2O", "bar", "hPa", "pF"):
            try:
                suction_to_kpa([1.0], unit)
            except ValueError:
                continue
            self.unit.addItem(unit, unit)
        for label, kind in [("体积含水率 (小数)", "volumetric_fraction"),
                             ("体积含水率 (%)", "volumetric_percent"),
                             ("质量含水率 (小数)", "gravimetric_fraction"),
                             ("质量含水率 (%)", "gravimetric_percent"),
                             ("饱和度 (小数)", "saturation_fraction"),
                             ("饱和度 (%)", "saturation_percent")]:
            try:
                water_content_to_theta([0.1], kind, dry_density=1.5, particle_density=2.7)
            except ValueError:
                continue
            self.kind.addItem(label, kind)
        for title, widget in [("工作表",self.sheet),("吸力列",self.h),("含水率列",self.theta),("权重列（可选，WLS）",self.weight),
                              ("吸力类型",self.suction_type),("原始吸力单位",self.unit),
                              ("原始含水率类型",self.kind),("干密度 (g/cm³)",self.dry),
                              ("颗粒密度 (g/cm³)",self.particle),("水密度 (g/cm³)",self.water)]:
            form.addRow(title, widget)
        hint = QLabel("请按实际实验记录选择单位。软件内部统一为 kPa 和体积含水率小数。权重列为可选项；选择后可在拟合界面启用 WLS。")
        hint.setWordWrap(True); layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept); buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.excel = self.path.suffix.lower() == ".xlsx"
        if self.excel:
            with pd.ExcelFile(self.path, engine="openpyxl") as book:
                for sheet in book.sheet_names:
                    self.sheet.addItem(sheet, sheet)
        else:
            self.sheet.addItem("CSV", None); self.sheet.setEnabled(False)
        self._columns()
        self.sheet.currentIndexChanged.connect(self._sheet_changed)

    def _sheet_changed(self):
        try:
            self._columns()
        except Exception as exc:
            self.h.clear(); self.theta.clear()
            QMessageBox.warning(self, "无法读取工作表", str(exc))

    def _columns(self):
        if self.excel:
            columns = pd.read_excel(self.path, sheet_name=self.sheet.currentData(), nrows=0).columns
        else:
            try:
                columns = pd.read_csv(self.path, encoding="utf-8-sig", nrows=0).columns
            except UnicodeDecodeError:
                columns = pd.read_csv(self.path, encoding="gb18030", nrows=0).columns
        self.h.clear(); self.theta.clear(); self.weight.clear()
        self.weight.addItem("不使用权重", None)
        for column in columns:
            self.h.addItem(str(column), str(column)); self.theta.addItem(str(column), str(column))
            self.weight.addItem(str(column), str(column))
        if len(columns) >= 2:
            self.theta.setCurrentIndex(1)
        # Suggest only unambiguous units; user still reviews the mappings.
        if "suction_mpa" in columns:
            set_choice(self.h, "suction_mpa"); set_choice(self.unit, "MPa")
        if "water_percent" in columns:
            set_choice(self.theta, "water_percent")

    def _accept(self):
        try:
            if not self.h.currentData() or self.h.currentData() == self.theta.currentData():
                raise ValueError("请选择两个不同的有效数据列。")
            def optional(widget):
                return float(widget.text()) if widget.text().strip() else None
            water_density = optional(self.water)
            kwargs = dict(suction_type=self.suction_type.currentData(), suction_unit=self.unit.currentData(),
                          water_content_kind=self.kind.currentData(), dry_density=optional(self.dry),
                          particle_density=optional(self.particle), water_density=1.0 if water_density is None else water_density)
            if self.weight.currentData() is not None:
                kwargs["weight_column"] = self.weight.currentData()
            if self.excel:
                kwargs["sheet_name"] = self.sheet.currentData()
            self.data = load_swrc_data(self.path, self.h.currentData(), self.theta.currentData(), **kwargs)
        except Exception as exc:
            QMessageBox.warning(self,"数据导入失败",str(exc)); return
        self.accept()
