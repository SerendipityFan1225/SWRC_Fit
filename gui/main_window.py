"""PySide6 desktop workflow, using the tested scientific core without duplication."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import Qt, QThread, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QGroupBox, QLabel, QPushButton, QListWidget, QListWidgetItem, QComboBox, QSpinBox, QDoubleSpinBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget, QSplitter, QScrollArea,
    QFileDialog, QMessageBox, QProgressBar, QPlainTextEdit, QAbstractItemView)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

from models import registry
from core.data_io import load_swrc_data
from core.comparison import compare_models, ComparisonResult, DEFAULT_MODEL_IDS, RANKING_METRICS
from core.parameters import describe_parameters
from core.plotting import (PlotOptions, plot_swrc, plot_residuals, plot_observed_predicted,
                           plot_metric, save_figure)
from core.export import export_excel, export_csv
from core.project import save_project, load_project
from gui.import_dialog import ImportDialog, add_options, set_choice
from gui.workflow import parse_settings, fmt, FIELDS
from gui.plot_dialog import PlotSettingsDialog


class FitThread(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, data, ids, settings, starts, seed, rank,
                 optimizer="multi_start_trf", de_options=None, trf_options=None,
                 loss="linear", f_scale=None, weighting="none", parent=None):
        super().__init__(parent)
        self.args = (data, ids)
        self.kwargs = dict(parameter_settings=settings or None, n_starts=starts,
                           random_seed=seed, rank_by=rank, optimizer=optimizer,
                           de_options=de_options, trf_options=trf_options,
                           loss=loss, f_scale=f_scale, weighting=weighting)

    def run(self):
        try:
            self.completed.emit(compare_models(*self.args, **self.kwargs))
        except Exception as exc:
            self.failed.emit(str(exc))


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setAlternatingRowColors(True)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    return widget


def fill(widget, rows):
    widget.setRowCount(0)
    widget.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            item = QTableWidgetItem(fmt(value)); widget.setItem(i, j, item)


class MainWindow(QMainWindow):
    def __init__(self, root, resource_root=None):
        super().__init__()
        self.root = Path(root)
        self.resource_root = Path(resource_root) if resource_root is not None else self.root
        self.data = self.comparison = self.worker = self.figure = None
        self.raw_settings = {}
        self.options = PlotOptions()
        self.visible_plot_ids = None
        self.project_path = None
        self.project_name = None
        self.project_notes = ""
        self.dirty = False
        self.loading = False
        self._editor_id = None
        self.setWindowTitle("SWRC Fit · 土水特征曲线分析")
        self.resize(1440, 860)
        self.setStyleSheet("""QGroupBox {font-weight:600; border:1px solid #cbd5df; border-radius:6px; margin-top:12px; padding-top:5px;}
            QGroupBox::title {subcontrol-origin:margin; left:9px; padding:0 4px; color:#24465e;}
            QHeaderView::section {background:#edf3f7; color:#233d50; padding:5px; border:1px solid #dce4ec;}
            QTableWidget {gridline-color:#e3e9ee; alternate-background-color:#f5f8fa;}
            QTabBar::tab {padding:7px 14px;}
            QTabBar::tab:selected {color:#176d82; font-weight:600;}
            QStatusBar {color:#24465e;}
        """)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)
        sidebar_frame = QWidget(); sidebar_frame.setMinimumWidth(390)
        sidebar_layout = QVBoxLayout(sidebar_frame); sidebar_layout.setContentsMargins(4,4,4,4)
        splitter.addWidget(sidebar_frame)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); sidebar_layout.addWidget(scroll,1)
        self.sidebar = QWidget(); scroll.setWidget(self.sidebar)
        side = QVBoxLayout(self.sidebar)
        self.tabs = QTabWidget(); splitter.addWidget(self.tabs)
        splitter.setSizes([440,1000]); splitter.setStretchFactor(1,1)
        box = QGroupBox("1  实验数据"); layout = QVBoxLayout(box); side.addWidget(box)
        row = QHBoxLayout(); layout.addLayout(row)
        self.import_btn = QPushButton("导入 CSV / Excel"); self.demo_btn = QPushButton("示例数据")
        row.addWidget(self.import_btn); row.addWidget(self.demo_btn)
        self.data_label = QLabel("尚未导入数据"); self.data_label.setWordWrap(True); layout.addWidget(self.data_label)
        box = QGroupBox("2  选择模型"); layout = QVBoxLayout(box); side.addWidget(box)
        self.models = QListWidget(); self.models.setUniformItemSizes(True)
        self.models.setStyleSheet("QListWidget::item {padding: 2px 4px;}")
        layout.addWidget(self.models)
        for model_id in DEFAULT_MODEL_IDS:
            model = registry.get(model_id)
            item = QListWidgetItem(f"{model_id.upper()}  ·  {model.name}")
            item.setData(Qt.ItemDataRole.UserRole, model_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked); self.models.addItem(item)
        self.models.setFixedHeight(max(220, self.models.sizeHintForRow(0)*self.models.count()+12))
        self.selected_label = QLabel(); layout.addWidget(self.selected_label)
        row = QHBoxLayout(); layout.addLayout(row)
        for caption, state in [("全选", Qt.CheckState.Checked), ("清空", Qt.CheckState.Unchecked)]:
            button = QPushButton(caption); row.addWidget(button)
            button.clicked.connect(lambda checked=False, s=state: self._check_all(s))
        box = QGroupBox("3  参数设置（物理量）"); layout = QVBoxLayout(box); side.addWidget(box)
        self.editor_model = QComboBox(); add_options(self.editor_model, [(k.upper(),k) for k in DEFAULT_MODEL_IDS])
        layout.addWidget(self.editor_model)
        info = QLabel("留空即自动；固定值可填 0。点击参数行查看单位、默认初值和范围。")
        info.setWordWrap(True); layout.addWidget(info)
        self.editor = QTableWidget(0, 5)
        self.editor.setHorizontalHeaderLabels(["参数","初值","下限","上限","固定值"])
        self.editor.verticalHeader().hide()
        self.editor.horizontalHeader().setMinimumSectionSize(44)
        self.editor.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.editor.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.ResizeToContents)
        self.editor.setAlternatingRowColors(True)
        self.editor.setMinimumHeight(215); layout.addWidget(self.editor)
        self.parameter_tip = QLabel("导入数据后查看参数说明。")
        self.parameter_tip.setWordWrap(True); self.parameter_tip.setMinimumHeight(48); layout.addWidget(self.parameter_tip)
        reset = QPushButton("恢复当前模型默认参数"); layout.addWidget(reset)
        reset.clicked.connect(self._reset_parameters)
        box = QGroupBox("4  拟合与评价"); form = QFormLayout(box); side.addWidget(box)
        self.optimizer = QComboBox()
        add_options(self.optimizer, [("Multi-start TRF（原有）", "multi_start_trf"),
                                     ("DE + TRF（全局—局部）", "de_trf")])
        self.starts = QSpinBox(); self.starts.setRange(1, 1000); self.starts.setValue(12)
        self.de_popsize = QSpinBox(); self.de_popsize.setRange(4, 100); self.de_popsize.setValue(10)
        self.de_maxiter = QSpinBox(); self.de_maxiter.setRange(1, 10000); self.de_maxiter.setValue(200)
        self.seed = QSpinBox(); self.seed.setRange(0, 2147483647); self.seed.setValue(42)
        self.loss = QComboBox(); add_options(self.loss, [("Linear（普通最小二乘）", "linear"),
            ("Soft-L1（鲁棒）", "soft_l1"), ("Huber（鲁棒）", "huber"), ("Cauchy（鲁棒）", "cauchy")])
        self.fscale_mode = QComboBox(); add_options(self.fscale_mode, [("自动估计（MAD）", "auto"), ("手动设置", "manual")])
        self.fscale_value = QDoubleSpinBox(); self.fscale_value.setDecimals(8); self.fscale_value.setRange(1e-8, 1.0); self.fscale_value.setSingleStep(0.001); self.fscale_value.setValue(0.005); self.fscale_value.setToolTip("鲁棒损失尺度，单位为体积含水率小数；自动模式在优化开始前按初始加权残差 MAD 估计一次。")
        self.weighting = QComboBox(); add_options(self.weighting, [("等权重", "none"), ("WLS（使用导入权重列）", "wls")]); self.weighting.setToolTip("WLS 需要在导入 CSV/Excel 时指定一列有限正权重。")
        self.rank = QComboBox(); add_options(self.rank, [(k,k) for k in RANKING_METRICS]); set_choice(self.rank,"AICc")
        form.addRow("优化算法", self.optimizer)
        form.addRow("多起点次数", self.starts)
        form.addRow("DE 种群倍率", self.de_popsize)
        form.addRow("DE 最大迭代", self.de_maxiter)
        form.addRow("随机种子", self.seed)
        form.addRow("损失函数", self.loss)
        form.addRow("鲁棒尺度模式", self.fscale_mode)
        form.addRow("f_scale", self.fscale_value)
        form.addRow("残差权重", self.weighting)
        form.addRow("排名指标",self.rank)
        self.fit_button = QPushButton("开始拟合 / 模型比较"); self.fit_button.setMinimumHeight(38)
        self.fit_button.setStyleSheet("QPushButton {font-weight:bold; background:#176d82; color:white; border-radius:5px;} QPushButton:disabled {background:#9ba9ac;}")
        # The primary action remains visible independently of the scroll position.
        sidebar_layout.addWidget(self.fit_button)
        self.progress = QProgressBar(); self.progress.setRange(0,0); self.progress.hide(); sidebar_layout.addWidget(self.progress)
        side.addStretch()
        self.observations = table(["原始行号","原始吸力","原始含水率","吸力 (kPa)","体积含水率","WLS 权重"])
        self.tabs.addTab(self.observations,"实验数据")
        self.result_label = QLabel("尚未计算")
        self.summary = table(["排名","模型","状态","N","参数数","R²","RMSE","MAE","MBE","SSE","AIC","AICc","BIC","AIC_SWRC","说明"])
        page = QWidget(); lay = QVBoxLayout(page); lay.addWidget(self.result_label); lay.addWidget(self.summary)
        self.tabs.addTab(page,"模型排名")
        self.parameters = table(["模型","参数","拟合值","单位","类型"]); self.tabs.addTab(self.parameters,"拟合参数")
        self.diagnostics = QPlainTextEdit(); self.diagnostics.setReadOnly(True); self.tabs.addTab(self.diagnostics,"诊断信息")
        page = QWidget(); lay = QVBoxLayout(page)
        controls = QHBoxLayout(); lay.addLayout(controls)
        self.chart = QComboBox(); add_options(self.chart, [("SWRC 曲线","swrc"),("残差图","residuals"),("实测–预测图","parity")]+[(k+" 对比",k) for k in RANKING_METRICS])
        self.lang = QComboBox(); add_options(self.lang,[("English","en"),("中文","zh")])
        self.scale = QComboBox(); add_options(self.scale,[("对数","log"),("线性","linear"),("对称对数","symlog")])
        self.axis = QComboBox(); add_options(self.axis,[("吸力横轴","x"),("吸力纵轴","y")])
        self.unit = QComboBox(); add_options(self.unit,[(k,k) for k in ("kPa","MPa","Pa")])
        self.theta_unit = QComboBox(); add_options(self.theta_unit,[("含水率小数","fraction"),("含水率百分比","percent")])
        for control in (self.chart,self.lang,self.scale,self.axis,self.unit,self.theta_unit): controls.addWidget(control)
        plot_actions = QHBoxLayout(); lay.addLayout(plot_actions)
        self.plot_selection_label = QLabel("显示模型：—"); plot_actions.addWidget(self.plot_selection_label)
        plot_actions.addStretch(1)
        self.plot_settings_btn = QPushButton("绘图设置 / 显示模型…"); plot_actions.addWidget(self.plot_settings_btn)
        self.plot_export_btn = QPushButton("导出论文插图…"); plot_actions.addWidget(self.plot_export_btn)
        self.plot_area = QWidget(); self.plot_layout = QVBoxLayout(self.plot_area); lay.addWidget(self.plot_area,1)
        self.plot_hint = QLabel("完成拟合后显示科研图表"); self.plot_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plot_layout.addWidget(self.plot_hint)
        self.tabs.addTab(page,"科研绘图")
        file_menu = self.menuBar().addMenu("文件")
        self.import_action = file_menu.addAction("导入数据…",self.import_data,"Ctrl+I")
        self.open_action = file_menu.addAction("打开项目…",self.open_project,"Ctrl+O")
        self.save_action = file_menu.addAction("保存项目",self.save_current,"Ctrl+S")
        self.save_as_action = file_menu.addAction("项目另存为…",self.save_as,"Ctrl+Shift+S")
        file_menu.addAction("打开工作目录",self.open_workspace)
        file_menu.addSeparator(); file_menu.addAction("退出",self.close)
        export = self.menuBar().addMenu("结果导出")
        self.excel_action = export.addAction("Excel 工作簿…",self.do_excel)
        self.csv_action = export.addAction("CSV 数据表…",self.do_csv)
        self.image_action = export.addAction("当前图表 (PNG / TIFF / PDF / SVG)…",self.do_image)
        self.plot_settings_btn.clicked.connect(self.edit_plot_settings)
        self.plot_export_btn.clicked.connect(self.do_image)
        self.import_btn.clicked.connect(self.import_data); self.demo_btn.clicked.connect(self.load_demo)
        self.fit_button.clicked.connect(self.start_fit)
        self.models.itemChanged.connect(self._invalidate)
        self.starts.valueChanged.connect(self._invalidate); self.seed.valueChanged.connect(self._invalidate)
        self.de_popsize.valueChanged.connect(self._invalidate); self.de_maxiter.valueChanged.connect(self._invalidate)
        self.optimizer.currentIndexChanged.connect(self._optimizer_changed)
        self.loss.currentIndexChanged.connect(self._objective_changed)
        self.fscale_mode.currentIndexChanged.connect(self._objective_changed)
        self.fscale_value.valueChanged.connect(self._invalidate)
        self.weighting.currentIndexChanged.connect(self._objective_changed)
        self.editor_model.currentIndexChanged.connect(self._populate_editor)
        self.editor.cellChanged.connect(self._edit_changed)
        self.editor.currentCellChanged.connect(self._parameter_selected)
        self.rank.currentIndexChanged.connect(self._rerank)
        self.chart.currentIndexChanged.connect(self.refresh_plot)
        for control in (self.lang,self.scale,self.axis,self.unit,self.theta_unit):
            control.currentIndexChanged.connect(self._plot_changed)
        self._update_optimizer_controls()
        self._update_objective_controls()
        self._enable()

    def _update_optimizer_controls(self):
        is_trf = self.optimizer.currentData() == "multi_start_trf"
        self.starts.setEnabled(is_trf)
        self.de_popsize.setEnabled(not is_trf)
        self.de_maxiter.setEnabled(not is_trf)

    def _update_objective_controls(self):
        robust = self.loss.currentData() != "linear"
        manual = self.fscale_mode.currentData() == "manual"
        self.fscale_mode.setEnabled(robust)
        self.fscale_value.setEnabled(robust and manual)
        if (robust or self.weighting.currentData() == "wls") and self.rank.currentData() in ("AIC", "AICc", "BIC", "AIC_SWRC"):
            self.loading = True
            try:
                set_choice(self.rank, "RMSE")
            finally:
                self.loading = False

    def _objective_changed(self, *args):
        self._update_objective_controls()
        self._invalidate()

    def _optimizer_changed(self, *args):
        self._update_optimizer_controls()
        self._invalidate()

    def _enable(self):
        busy = self.worker is not None
        self.sidebar.setEnabled(not busy); self.rank.setEnabled(not busy)
        self._update_optimizer_controls()
        if busy:
            self.starts.setEnabled(False); self.de_popsize.setEnabled(False); self.de_maxiter.setEnabled(False)
        self.fit_button.setEnabled(not busy and self.data is not None and bool(self.selected_ids()))
        self.fit_button.setText("正在拟合，请稍候…" if busy else "开始拟合 / 模型比较")
        self.selected_label.setText(f"已选 {len(self.selected_ids())}/{self.models.count()} 种模型")
        for action in (self.import_action,self.open_action): action.setEnabled(not busy)
        for action in (self.save_action,self.save_as_action): action.setEnabled(not busy and self.data is not None)
        for action in (self.excel_action,self.csv_action): action.setEnabled(not busy and self.comparison is not None)
        self.image_action.setEnabled(not busy and self.figure is not None)
        self.plot_export_btn.setEnabled(not busy and self.figure is not None)
        self.plot_settings_btn.setEnabled(not busy and self.comparison is not None and bool(self.comparison.n_successful))
        self.progress.setVisible(busy)

    def selected_ids(self):
        return [self.models.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.models.count())
                if self.models.item(i).checkState() == Qt.CheckState.Checked]

    def _check_all(self,state):
        for i in range(self.models.count()): self.models.item(i).setCheckState(state)

    def _ask_discard(self):
        if not self.dirty: return True
        answer = QMessageBox.question(self,"未保存的项目","当前项目有未保存的变更。是否放弃这些变更？",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def _error(self, title, exc): QMessageBox.warning(self,title,str(exc))

    def import_data(self):
        if not self._ask_discard(): return
        path, _ = QFileDialog.getOpenFileName(self,"选择实验数据",str(self.root / "data"),"实验数据 (*.csv *.xlsx)")
        if not path: return
        try:
            dialog = ImportDialog(path,self)
            if dialog.exec(): self.set_data(dialog.data)
        except Exception as exc: self._error("导入失败",exc)

    def load_demo(self):
        if not self._ask_discard(): return
        try:
            data = load_swrc_data(self.resource_root / "data/examples/demo_import.csv", "suction_mpa", "water_percent",
                       suction_type="total",suction_unit="MPa",water_content_kind="gravimetric_percent",dry_density=1.5)
            self.set_data(data)
        except Exception as exc: self._error("示例加载失败",exc)

    def open_workspace(self):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.root.resolve()))):
            self._error("无法打开工作目录",self.root)

    def set_data(self,data):
        self.loading = True
        self.data = data; self.comparison = None; self.raw_settings = {}
        if getattr(data, "weights", None) is None:
            set_choice(self.weighting, "none")
        self.visible_plot_ids = None
        self.project_path = None; self.project_name = data.name; self.project_notes = ""; self.dirty = True
        self._check_all(Qt.CheckState.Checked)
        self.loading = False
        self._show_data(); self._populate_editor(); self._show_results(); self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage("数据已导入。选择模型后开始拟合。")

    def _show_data(self):
        d = self.data
        self.data_label.setText(f"{d.name}\n{len(d.theta)} 个数据点 · {d.suction_type_name}\n原始单位：{d.suction_unit} / {d.water_content_kind}\n警告：{len(d.warnings)} 条（见诊断）")
        weights = getattr(d, "weights", None)
        rows = []
        for i, values in enumerate(zip(d.source_rows,d.raw_suction,d.raw_water_content,d.suction_kpa,d.theta)):
            rows.append(tuple(values) + (None if weights is None else float(weights[i]),))
        fill(self.observations, rows)

    def _populate_editor(self):
        self._editor_id = self.editor_model.currentData()
        self.editor.blockSignals(True)
        try:
            self.editor.setRowCount(0)
            self.parameter_tip.setText("导入数据后查看参数说明。")
            if self.data is None: return
            rows = describe_parameters(self._editor_id,self.data.suction_kpa,self.data.theta)
            self.editor.setRowCount(len(rows))
            for i,r in enumerate(rows):
                vals = [r['name']]
                vals += [self.raw_settings.get(self._editor_id,{}).get(r['name'],{}).get(k,"") for k in FIELDS]
                tip = (f"{r['name']} · {r['unit']}\n{r['description']}\n"
                       f"默认初值：{fmt(r['initial'])}，范围：{fmt(r['lower'])} ~ {fmt(r['upper'])}")
                for j,val in enumerate(vals):
                    item = QTableWidgetItem("" if val is None else str(val)); item.setToolTip(tip)
                    if j == 0: item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.editor.setItem(i,j,item)
            if rows:
                self.editor.setCurrentCell(0,0)
                self._parameter_selected(0)
        except Exception as exc: self.statusBar().showMessage(f"参数默认值无法计算：{exc}")
        finally: self.editor.blockSignals(False)

    def _parameter_selected(self,row,*args):
        item = self.editor.item(row,0) if row >= 0 else None
        if item is not None: self.parameter_tip.setText(item.toolTip())

    def _edit_changed(self,row,col):
        if col < 1 or not self._editor_id: return
        name = self.editor.item(row,0).text()
        self.raw_settings.setdefault(self._editor_id,{}).setdefault(name,{})[FIELDS[col-1]] = self.editor.item(row,col).text()
        self._invalidate()

    def _reset_parameters(self):
        self.raw_settings.pop(self._editor_id,None); self._populate_editor(); self._invalidate()

    def _invalidate(self,*args):
        if self.loading: return
        if self.data is not None: self.dirty = True
        if self.comparison is not None:
            self.comparison = None; self._show_results(); self.statusBar().showMessage("拟合设置已修改，请重新拟合。")
        self._enable()

    def _rerank(self):
        if self.loading: return
        if (self.loss.currentData() != "linear" or self.weighting.currentData() == "wls") and self.rank.currentData() in ("AIC", "AICc", "BIC", "AIC_SWRC"):
            self.loading = True
            try: set_choice(self.rank, "RMSE")
            finally: self.loading = False
            self.statusBar().showMessage("鲁棒/WLS 拟合不使用常规高斯信息准则，排名指标已切换为 RMSE。")
            return
        if self.data is not None: self.dirty = True
        if self.comparison is not None:
            self.comparison = replace(self.comparison,ranking_metric=self.rank.currentData()); self._show_results()

    def settings(self, ids):
        return parse_settings(self.raw_settings,ids)

    def start_fit(self):
        if self.worker is not None or self.data is None: return
        ids = self.selected_ids()
        if not ids: return
        try:
            settings = self.settings(ids)
            for model_id, controls in settings.items():
                describe_parameters(model_id,self.data.suction_kpa,self.data.theta,controls)
        except Exception as exc: self._error("参数设置无效",exc); return
        optimizer = self.optimizer.currentData()
        loss = self.loss.currentData()
        weighting = self.weighting.currentData()
        if weighting == "wls" and getattr(self.data, "weights", None) is None:
            self._error("缺少 WLS 权重", "当前数据没有导入权重列。请重新导入 CSV/Excel，并在导入窗口选择‘权重列（可选，WLS）’。")
            return
        if (loss != "linear" or weighting == "wls") and self.rank.currentData() in ("AIC", "AICc", "BIC", "AIC_SWRC"):
            set_choice(self.rank, "RMSE")
        f_scale = self.fscale_value.value() if loss != "linear" and self.fscale_mode.currentData() == "manual" else None
        de_options = {"popsize": self.de_popsize.value(), "maxiter": self.de_maxiter.value()} if optimizer == "de_trf" else None
        trf_options = {"max_nfev": 3000} if optimizer == "de_trf" else None
        self.worker = FitThread(self.data,ids,settings,self.starts.value(),self.seed.value(),
                                self.rank.currentData(),optimizer,de_options,trf_options,
                                loss,f_scale,weighting,self)
        self.worker.completed.connect(self._fit_completed); self.worker.failed.connect(self._fit_failed)
        self.worker.finished.connect(self._fit_finished)
        self._enable(); self.statusBar().showMessage("正在后台拟合，请稍候……"); self.worker.start()

    def _fit_completed(self,comparison):
        self.comparison = comparison; self.dirty = True; self._show_results(); self.tabs.setCurrentIndex(1)
        self.statusBar().showMessage(f"拟合完成：{comparison.n_successful}/{comparison.n_models} 个模型成功")

    def _fit_failed(self,message): self._error("拟合失败",message)

    def _fit_finished(self):
        worker = self.worker; self.worker = None; worker.deleteLater(); self._enable()

    def _show_results(self):
        c = self.comparison; diagnostics = []
        if self.data is not None: diagnostics.extend(self.data.warnings)
        if c is None:
            self.result_label.setText("尚未计算 / 需要重新拟合"); fill(self.summary,[]); fill(self.parameters,[])
        else:
            best = c.best_model.model_id.upper() if c.best_model else "无可排名模型"
            n_ranked = len(c.ranked())
            self.result_label.setText(f"拟合成功 {c.n_successful}/{c.n_models}   |   {c.ranking_metric} 可排名 {n_ranked}/{c.n_models}   |   最优：{best}")
            keys = ("rank","model_id","success","N","n_params","R2","RMSE","MAE","MBE","SSE","AIC","AICc","BIC","AIC_SWRC")
            fill(self.summary,[tuple(r.get(k) for k in keys)+(r.get('error') or r.get('ranking_note'),) for r in c.summary_rows()])
            params = []
            for e in c.entries:
                if not e.success:
                    diagnostics.append(f"{e.model_id.upper()}：{e.error or '拟合失败'}"); continue
                specs = {s.name:s for s in registry.get(e.model_id).parameter_specs}
                for k,v in e.result.parameters.items():
                    params.append((e.model_id.upper(),k,v,specs[k].unit,"固定" if k in e.result.fixed_parameters else "拟合"))
                message = e.result.message
                translated = {"`gtol` termination condition is satisfied.":"梯度收敛 (gtol)",
                              "`ftol` termination condition is satisfied.":"目标函数收敛 (ftol)",
                              "`xtol` termination condition is satisfied.":"参数变化量收敛 (xtol)",
                              "Both `ftol` and `xtol` termination conditions are satisfied.":"目标函数与参数变化量收敛 (ftol / xtol)"}.get(message,message)
                diagnostics.append(f"{e.model_id.upper()}：{e.result.algorithm}；{translated}")
                diagnostics.append(f"  目标函数：{e.result.loss}；权重：{e.result.weighting}；f_scale：{fmt(e.result.f_scale)}；归一化权重范围：{fmt(e.result.weight_min)}～{fmt(e.result.weight_max)}；objective cost：{fmt(e.result.objective_cost)}")
                if e.result.de_success is not None:
                    diagnostics.append(
                        f"  DE：{'收敛' if e.result.de_success else '达到迭代上限/未收敛'}；"
                        f"迭代 {e.result.de_nit}；函数评估 {e.result.de_nfev}；"
                        f"DE 最优原始 SSE {fmt(e.result.de_best_sse)}；DE cost {fmt(e.result.de_best_cost)}"
                    )
                if e.result.algorithm == "DE + TRF":
                    diagnostics.append(
                        f"  TRF：{'收敛' if e.result.trf_success else '未收敛'}；"
                        f"函数评估 {e.result.trf_nfev}；TRF cost {fmt(e.result.trf_final_cost)}；最终采用："
                        f"{e.result.optimizer_options.get('selected_stage', 'DE/TRF 比较')}"
                    )
                elif e.result.algorithm == "Multi-start TRF":
                    diagnostics.append(
                        f"  TRF：收敛起点 {e.result.converged_starts}/{e.result.n_starts}；"
                        f"最佳起点函数评估 {e.result.trf_nfev}"
                    )
                diagnostics.extend(f"  {w}" for w in e.result.warnings)
                n = e.result.metrics.get('N'); p = e.result.metrics.get('n_params')
                if e.result.metrics.get('AICc') is None and n is not None and p is not None and n <= p+2:
                    diagnostics.append(f"  N={n}，自由参数={p}，AICc 要求 N > {p+2}；不是拟合失败。")
            fill(self.parameters,params)
        self.diagnostics.setPlainText("\n".join(str(d) for d in diagnostics) or "暂无诊断信息")
        self.refresh_plot(); self._enable()

    def _plot_changed(self):
        if self.loading: return
        try:
            self.options = self.plot_options()
        except ValueError as exc:
            self.loading = True
            try:
                for control,value in [(self.lang,self.options.language),(self.scale,self.options.suction_scale),
                  (self.axis,self.options.suction_axis),(self.unit,self.options.suction_unit),(self.theta_unit,self.options.theta_unit)]:
                    set_choice(control,value)
            finally: self.loading = False
            self._error("绘图设置无效",str(exc)+"\n请先在绘图设置中调整吸力范围。")
            return
        if self.data is not None: self.dirty = True
        self.refresh_plot()

    def plot_options(self):
        return replace(self.options,language=self.lang.currentData(),suction_scale=self.scale.currentData(),
                       suction_axis=self.axis.currentData(),suction_unit=self.unit.currentData(),theta_unit=self.theta_unit.currentData())

    def plot_ids(self):
        if self.comparison is None: return []
        successful = [e.model_id for e in self.comparison.entries if e.success]
        if self.visible_plot_ids is None: return successful
        visible = [key for key in successful if key in self.visible_plot_ids]
        return visible or successful

    def edit_plot_settings(self):
        if self.comparison is None: return
        try:
            ids = [e.model_id for e in self.comparison.entries if e.success]
            dialog = PlotSettingsDialog(self.plot_options(),ids,self.plot_ids(),self)
            if dialog.exec():
                self.options = dialog.options
                self.visible_plot_ids = set(dialog.visible_ids)
                self.dirty = True; self.refresh_plot()
        except Exception as exc: self._error("绘图设置失败",exc)

    def _build_plot(self):
        o = self.plot_options(); kind = self.chart.currentData(); ids = self.plot_ids()
        plots = {"swrc":plot_swrc,"residuals":plot_residuals,"parity":plot_observed_predicted}
        return plots[kind](self.comparison,o,model_ids=ids) if kind in plots else plot_metric(self.comparison,kind,o,model_ids=ids)

    def refresh_plot(self):
        if self.loading: return
        self.figure = None
        self.plot_selection_label.setText(f"显示模型：{len(self.plot_ids())}/{self.comparison.n_successful}" if self.comparison else "显示模型：—")
        while self.plot_layout.count():
            item = self.plot_layout.takeAt(0)
            if item.widget(): item.widget().hide(); item.widget().deleteLater()
        if self.comparison is None or not self.comparison.n_successful:
            hint = QLabel("完成有效拟合后显示科研图表"); self.plot_layout.addWidget(hint)
        else:
            try:
                figure = self._build_plot()
                canvas = FigureCanvasQTAgg(figure); toolbar = NavigationToolbar2QT(canvas,self.plot_area)
                self.plot_layout.addWidget(toolbar); self.plot_layout.addWidget(canvas,1); canvas.draw()
                self.figure = figure
            except Exception as exc: self.plot_layout.addWidget(QLabel(f"无法绘图：{exc}"))
        self._enable()

    def restore_project(self,project,path):
        self.loading = True
        try:
            self.data = project.data; self.comparison = project.comparison if project.comparison.entries else None
            self.visible_plot_ids = None
            self.raw_settings = project.parameter_settings
            self.project_name = project.name; self.project_notes = project.notes; self.project_path = Path(path)
            self.options = project.plot_options
            ids = {e.model_id for e in project.comparison.entries} or set(project.parameter_settings) or set(DEFAULT_MODEL_IDS)
            for i in range(self.models.count()):
                item = self.models.item(i); item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) in ids else Qt.CheckState.Unchecked)
            self.starts.setValue(max(1, project.comparison.n_starts)); self.seed.setValue(project.comparison.random_seed)
            set_choice(self.optimizer, project.comparison.optimizer)
            self.de_popsize.setValue(int(project.comparison.de_options.get("popsize", 10)))
            self.de_maxiter.setValue(int(project.comparison.de_options.get("maxiter", 200)))
            set_choice(self.rank,project.comparison.ranking_metric)
            set_choice(self.loss, project.comparison.loss)
            set_choice(self.weighting, project.comparison.weighting)
            if project.comparison.f_scale is None:
                set_choice(self.fscale_mode, "auto")
            else:
                set_choice(self.fscale_mode, "manual")
                self.fscale_value.setValue(float(project.comparison.f_scale))
            for control, value in [(self.lang,self.options.language),(self.scale,self.options.suction_scale),
                 (self.axis,self.options.suction_axis),(self.unit,self.options.suction_unit),(self.theta_unit,self.options.theta_unit)]: set_choice(control,value)
        finally: self.loading = False
        self._update_objective_controls()
        self.dirty = False; self._show_data(); self._populate_editor(); self._show_results(); self.tabs.setCurrentIndex(1 if self.comparison else 0)

    def open_project(self):
        if not self._ask_discard(): return
        path,_ = QFileDialog.getOpenFileName(self,"打开项目",str(self.root / "projects"),"SWRC 项目 (*.swrcproj)")
        if path:
            try: self.restore_project(load_project(path),path); self.statusBar().showMessage(f"已打开 {path}")
            except Exception as exc: self._error("打开失败",exc)

    def _save(self,path,overwrite):
        ids = self.selected_ids()
        if not ids: raise ValueError("至少选择一个模型后保存项目。")
        settings = self.settings(DEFAULT_MODEL_IDS)
        optimizer = self.optimizer.currentData()
        loss = self.loss.currentData()
        weighting = self.weighting.currentData()
        if weighting == "wls" and getattr(self.data, "weights", None) is None:
            raise ValueError("当前数据没有导入权重列。请重新导入 CSV/Excel，并在导入窗口选择‘权重列（可选，WLS）’。")
        if (loss != "linear" or weighting == "wls") and self.rank.currentData() in ("AIC", "AICc", "BIC", "AIC_SWRC"):
            set_choice(self.rank, "RMSE")
        f_scale = self.fscale_value.value() if loss != "linear" and self.fscale_mode.currentData() == "manual" else None
        de_options = {"popsize": self.de_popsize.value(), "maxiter": self.de_maxiter.value()} if optimizer == "de_trf" else {}
        trf_options = {"max_nfev": 3000} if optimizer == "de_trf" else {"max_nfev": 2000}
        c = self.comparison or ComparisonResult(
            self.data, (), self.rank.currentData(), self.starts.value(), self.seed.value(),
            optimizer=optimizer, de_options=de_options, trf_options=trf_options,
            loss=loss, f_scale=f_scale, weighting=weighting,
        )
        if not c.entries: settings = {k:settings.get(k,{}) for k in ids}
        save_project(c,path,name=self.project_name,notes=self.project_notes,parameter_settings=settings,
                     plot_options=self.plot_options(),overwrite=overwrite)
        self.project_path = Path(path); self.dirty = False; self.statusBar().showMessage(f"项目已保存：{path}")

    def save_current(self):
        if self.project_path is None: self.save_as(); return
        try: self._save(self.project_path, True)
        except Exception as exc: self._error("保存失败",exc)

    def save_as(self):
        path,_ = QFileDialog.getSaveFileName(self,"另存项目",str(self.root / "projects" / "SWRC_project.swrcproj"),"SWRC 项目 (*.swrcproj)")
        if path:
            if not path.lower().endswith(".swrcproj"): path += ".swrcproj"
            try:
                if self._confirm_overwrite(path): self._save(path,Path(path).exists())
            except Exception as exc: self._error("保存失败",exc)

    def _confirm_overwrite(self,path):
        return not Path(path).exists() or QMessageBox.question(self,"确认覆盖",f"文件已存在，是否覆盖？\n{path}") == QMessageBox.StandardButton.Yes

    def do_excel(self):
        path,_ = QFileDialog.getSaveFileName(self,"导出 Excel",str(self.root / "outputs" / "SWRC_results.xlsx"),"Excel (*.xlsx)")
        if not path: return
        if not path.lower().endswith(".xlsx"): path += ".xlsx"
        try:
            if self._confirm_overwrite(path):
                export_excel(self.comparison,path,overwrite=Path(path).exists()); self.statusBar().showMessage(f"Excel 已导出：{path}")
        except Exception as exc: self._error("导出失败",exc)

    def do_csv(self):
        path = QFileDialog.getExistingDirectory(self,"选择 CSV 输出文件夹",str(self.root / "outputs"))
        if not path: return
        directory = Path(path)
        names = ("metadata","observations","parameters","model_ranking","fitted_curves","diagnostics")
        conflicts = [name for name in names if (directory/(name+".csv")).exists()]
        if conflicts and QMessageBox.question(self,"确认覆盖","将覆盖同名 CSV 表。继续吗？") != QMessageBox.StandardButton.Yes: return
        try:
            export_csv(self.comparison,directory,overwrite=bool(conflicts)); self.statusBar().showMessage(f"CSV 已导出至：{directory}")
        except Exception as exc: self._error("导出失败",exc)

    def do_image(self):
        if self.figure is None: return
        path, selected = QFileDialog.getSaveFileName(self,"导出论文插图（按照绘图设置尺寸）",str(self.root / "outputs" / "SWRC_curve.png"),"PNG (*.png);;TIFF (*.tiff);;PDF (*.pdf);;SVG (*.svg)")
        if not path: return
        if not Path(path).suffix: path += {"PNG (*.png)":".png","TIFF (*.tiff)":".tiff","PDF (*.pdf)":".pdf","SVG (*.svg)":".svg"}.get(selected,".png")
        try:
            if self._confirm_overwrite(path):
                # Create a fresh non-Qt figure: resizing the window cannot alter export dimensions.
                o = self.plot_options()
                if Path(path).suffix.lower() in (".png",".tif",".tiff") and o.figsize[0]*o.figsize[1]*o.dpi**2 > 100_000_000:
                    raise ValueError("位图像素超过 1 亿，请减小图宽、高或 DPI。")
                save_figure(self._build_plot(),path,dpi=o.dpi); self.statusBar().showMessage(f"图表已导出：{path}")
        except Exception as exc: self._error("导出失败",exc)

    def closeEvent(self,event):
        if self.worker is not None:
            self.statusBar().showMessage("请等待后台拟合完成后退出。"); event.ignore()
        elif self._ask_discard(): event.accept()
        else: event.ignore()


def smoke_test(window, app):
    data = load_swrc_data(window.resource_root / "data/examples/demo_import.csv", "suction_mpa", "water_percent",
                          suction_type="total",suction_unit="MPa",water_content_kind="gravimetric_percent",dry_density=1.5)
    window.set_data(data)
    assert window.observations.rowCount() == len(data.theta)
    window.raw_settings = {"vg4":{"theta_s":{"fixed":"0.45"}}}
    controls = window.settings(window.selected_ids())
    from PySide6.QtCore import QEventLoop
    loop = QEventLoop()
    worker = FitThread(data,window.selected_ids(),controls,12,42,"AICc",
                       "multi_start_trf",None,None,loss="linear", weighting="none", parent=window)
    worker.completed.connect(window._fit_completed)
    errors = []
    worker.failed.connect(errors.append)
    worker.finished.connect(loop.quit)
    worker.start()
    loop.exec()
    worker.wait()
    assert not errors, errors
    assert window.summary.rowCount() == 10 and window.comparison.n_successful == 10
    assert window.figure is not None
    window.visible_plot_ids = {"vg4","vg5"}; window.refresh_plot()
    assert window.plot_ids() == ["vg4","vg5"]
    assert len(window.figure.axes[0].lines) == 2
    dialog = PlotSettingsDialog(window.plot_options(),window.selected_ids(),window.plot_ids(),window)
    dialog.width.setValue(16); dialog.height.setValue(10); dialog.dpi.setValue(600)
    dialog.style_widgets[0][1].setText("#123456")
    dialog._accept()
    assert dialog.visible_ids == ("vg4","vg5") and dialog.options.dpi == 600
    assert dialog.options.curve_styles["vg4"].color == "#123456"
    window.options = dialog.options
    fresh = window._build_plot()
    assert abs(fresh.get_size_inches()[0]*2.54-16) < .001
    window.visible_plot_ids = None; window.refresh_plot()
    assert window.comparison.entries[0].result.fixed_parameters['theta_s'] == .45
    set_choice(window.chart,"residuals"); assert window.figure is not None
    set_choice(window.chart,"swrc"); assert window.figure is not None
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.swrcproj"
        from openpyxl import Workbook
        import numpy as np
        book = Workbook(); sheet = book.active; sheet.title = "Data"
        sheet.append(["suction_mpa","water_percent"])
        for h,w in zip(data.raw_suction,data.raw_water_content): sheet.append([float(h),float(w)])
        workbook_path = Path(tmp)/"import.xlsx"; book.save(workbook_path); book.close()
        excel_data = load_swrc_data(workbook_path,"suction_mpa","water_percent",sheet_name="Data",
                         suction_type="total",suction_unit="MPa",water_content_kind="gravimetric_percent",dry_density=1.5)
        assert np.allclose(excel_data.suction_kpa,data.suction_kpa) and np.allclose(excel_data.theta,data.theta)
        window._save(path,False)
        window.restore_project(load_project(path),path)
        assert window.comparison.n_successful == 10
        assert window.plot_options().dpi == 600
        assert window.plot_options().curve_styles['vg4'].color == '#123456'
        export_excel(window.comparison,Path(tmp)/"result.xlsx")
        export_csv(window.comparison,Path(tmp)/"csv")
        save_figure(window.figure,Path(tmp)/"plot.png")
    window.dirty = False; window.close(); app.processEvents()
    print("GUI integration smoke test passed: data, 10 fits, plot, project, Excel, CSV.")
