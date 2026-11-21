"""Scientific chart settings, separate from fitting settings."""
from dataclasses import replace
import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QTabWidget,
    QWidget, QLabel, QCheckBox, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox,
    QListWidget, QListWidgetItem, QPushButton, QDialogButtonBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QScrollArea)
from matplotlib import font_manager
from matplotlib.colors import is_color_like
from core.plotting import CurveStyle, PlotOptions
from gui.import_dialog import add_options, set_choice


def _number(text, name):
    if not text.strip():
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须为有限数值")
    return value


class PlotSettingsDialog(QDialog):
    def __init__(self, options, model_ids, visible_ids, parent=None):
        super().__init__(parent)
        self.options = options
        self.model_ids = tuple(model_ids)
        self.visible_ids = tuple(visible_ids)
        self.setWindowTitle("科研绘图设置")
        self.resize(660,570)
        layout = QVBoxLayout(self)
        tabs = QTabWidget(); layout.addWidget(tabs)
        general = QWidget(); form = QFormLayout(general)
        general_scroll = QScrollArea(); general_scroll.setWidgetResizable(True); general_scroll.setWidget(general)
        tabs.addTab(general_scroll,"坐标、字体与导出")
        self.lo = QLineEdit(); self.hi = QLineEdit()
        for widget, value in [(self.lo,options.suction_min_kpa),(self.hi,options.suction_max_kpa)]:
            widget.setPlaceholderText("自动（实测范围）")
            widget.setText("" if value is None else str(value))
        form.addRow("最小吸力 (kPa)",self.lo); form.addRow("最大吸力 (kPa)",self.hi)
        notice = QLabel("自定义范围超出实测区间时，曲线属于模型外推，不代表实测数据。范围始终以 kPa 输入。")
        notice.setWordWrap(True); form.addRow(notice)
        self.points = QSpinBox(); self.points.setRange(2,100000); self.points.setValue(options.curve_points)
        self.dpi = QSpinBox(); self.dpi.setRange(36,1200); self.dpi.setValue(options.dpi)
        form.addRow("连续曲线采样点",self.points); form.addRow("位图导出 DPI",self.dpi)
        def decimal(value, low, high, step=.1):
            spin = QDoubleSpinBox(); spin.setDecimals(4); spin.setRange(low,high); spin.setSingleStep(step); spin.setValue(value); return spin
        self.width = decimal(options.figsize[0]*2.54,2,100,.5)
        self.height = decimal(options.figsize[1]*2.54,2,100,.5)
        form.addRow("导出图宽 (cm)",self.width); form.addRow("导出图高 (cm)",self.height)
        self.fontsize = decimal(options.fontsize,1,100)
        self.linewidth = decimal(options.linewidth,.05,30)
        self.marker_size = decimal(options.marker_size,.05,50)
        form.addRow("字号 (pt)",self.fontsize); form.addRow("默认线宽 (pt)",self.linewidth); form.addRow("数据/散点标记大小 (pt)",self.marker_size)
        self.font = QComboBox(); self.font.addItem("自动（中文宋体优先 / 英文 Times New Roman 优先）",None)
        for name in sorted({f.name for f in font_manager.fontManager.ttflist}): self.font.addItem(name,name)
        set_choice(self.font,options.font_family); form.addRow("图中文字字体",self.font)
        self.legend = QCheckBox("显示图例"); self.legend.setChecked(options.legend)
        self.grid = QCheckBox("显示主网格"); self.grid.setChecked(options.grid)
        checks = QHBoxLayout(); checks.addWidget(self.legend); checks.addWidget(self.grid); form.addRow(checks)
        self.legend_location = QComboBox()
        add_options(self.legend_location,[("自动","auto"),("最佳位置","best"),("图外右侧","outside"),("右上","upper right"),("左上","upper left"),("右下","lower right"),("左下","lower left")]); set_choice(self.legend_location,options.legend_location)
        form.addRow("图例位置",self.legend_location)
        self.title_mode = QComboBox(); add_options(self.title_mode,[("自动","auto"),("不显示标题","none"),("自定义标题","custom")])
        set_choice(self.title_mode,"auto" if options.title is None else "none" if options.title == "" else "custom")
        self.title_text = QLineEdit(options.title or ""); form.addRow("标题",self.title_mode); form.addRow("自定义文字",self.title_text)
        self.title_mode.currentIndexChanged.connect(lambda: self.title_text.setEnabled(self.title_mode.currentData()=="custom")); self.title_text.setEnabled(self.title_mode.currentData()=="custom")
        select_page = QWidget(); select_layout = QVBoxLayout(select_page); tabs.addTab(select_page,"显示模型")
        hint = QLabel("仅改变当前图表显示，不改变拟合参数、排名或数据导出。至少选择一个已成功拟合的模型。")
        hint.setWordWrap(True); select_layout.addWidget(hint)
        self.models = QListWidget(); select_layout.addWidget(self.models)
        for key in self.model_ids:
            item = QListWidgetItem(key.upper()); item.setData(Qt.ItemDataRole.UserRole,key)
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if key in visible_ids else Qt.CheckState.Unchecked); self.models.addItem(item)
        row = QHBoxLayout(); select_layout.addLayout(row)
        for caption,state in [("全选",Qt.CheckState.Checked),("清空",Qt.CheckState.Unchecked)]:
            button=QPushButton(caption); row.addWidget(button)
            button.clicked.connect(lambda checked=False,s=state:self._set_all(s))
        style_page = QWidget(); style_layout = QVBoxLayout(style_page); tabs.addTab(style_page,"模型曲线样式")
        hint=QLabel("颜色输入十六进制（如 #0072B2）或英文颜色名；留空即默认。标记用于残差/实测预测散点图。")
        hint.setWordWrap(True); style_layout.addWidget(hint)
        self.styles = QTableWidget(len(self.model_ids),6)
        self.styles.setHorizontalHeaderLabels(["模型","颜色","线型","线宽(pt)","图例名称","标记"])
        self.styles.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.styles.verticalHeader().hide(); style_layout.addWidget(self.styles)
        self.style_widgets = []
        for i,key in enumerate(self.model_ids):
            style=options.curve_styles.get(key,CurveStyle())
            if isinstance(style,dict): style=CurveStyle(**style)
            name=QTableWidgetItem(key.upper()); name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable); self.styles.setItem(i,0,name)
            color=QLineEdit(style.color or ""); color.setPlaceholderText("默认")
            line=QComboBox(); add_options(line,[("默认",None),("实线","-"),("虚线","--"),("点划线","-."),("点线",":")]); set_choice(line,style.linestyle)
            width=QLineEdit("" if style.linewidth is None else str(style.linewidth)); width.setPlaceholderText("默认")
            label=QLineEdit(style.label or ""); label.setPlaceholderText(key.upper())
            marker=QComboBox(); add_options(marker,[("默认",None),("圆形","o"),("方形","s"),("三角形","^"),("菱形","D"),("倒三角","v"),("十字","P"),("叉号","X")]); set_choice(marker,style.marker)
            for j,w in enumerate((color,line,width,label,marker),1): self.styles.setCellWidget(i,j,w)
            self.style_widgets.append((key,color,line,width,label,marker))
        reset=QPushButton("恢复模型默认样式"); style_layout.addWidget(reset); reset.clicked.connect(self._reset_styles)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept); buttons.rejected.connect(self.reject); layout.addWidget(buttons)

    def _set_all(self,state):
        for i in range(self.models.count()): self.models.item(i).setCheckState(state)

    def _reset_styles(self):
        for _,color,line,width,label,marker in self.style_widgets:
            color.clear(); line.setCurrentIndex(0); width.clear(); label.clear(); marker.setCurrentIndex(0)

    def _accept(self):
        try:
            ids=tuple(self.models.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.models.count()) if self.models.item(i).checkState()==Qt.CheckState.Checked)
            if self.model_ids and not ids: raise ValueError("请至少选择一个显示模型。")
            styles=dict(self.options.curve_styles)
            for key,color,line,width,label,marker in self.style_widgets:
                c=color.text().strip() or None; w=_number(width.text(),"线宽"); l=label.text().strip() or None
                if c and not is_color_like(c): raise ValueError(f"{key.upper()}：颜色格式无效")
                if w is not None and w<=0: raise ValueError(f"{key.upper()}：线宽必须大于零")
                style=CurveStyle(c,line.currentData(),w,l,marker.currentData())
                if style==CurveStyle(): styles.pop(key,None)
                else: styles[key]=style
            title = None if self.title_mode.currentData()=="auto" else "" if self.title_mode.currentData()=="none" else self.title_text.text()
            options=replace(self.options,suction_min_kpa=_number(self.lo.text(),"最小吸力"),
                suction_max_kpa=_number(self.hi.text(),"最大吸力"),curve_points=self.points.value(),
                dpi=self.dpi.value(),figsize=(self.width.value()/2.54,self.height.value()/2.54),fontsize=self.fontsize.value(),
                linewidth=self.linewidth.value(),marker_size=self.marker_size.value(),font_family=self.font.currentData(),
                legend=self.legend.isChecked(),grid=self.grid.isChecked(),legend_location=self.legend_location.currentData(),
                title=title,curve_styles=styles)
        except Exception as exc:
            QMessageBox.warning(self,"绘图设置无效",str(exc)); return
        self.options=options; self.visible_ids=ids; self.accept()
