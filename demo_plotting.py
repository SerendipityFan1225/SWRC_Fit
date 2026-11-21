"""演示科研绘图功能；运行 python demo_plotting.py 或 --show。"""

import argparse
from pathlib import Path

from core.data_io import load_swrc_data
from core.comparison import compare_models
from core.plotting import (PlotOptions, plot_swrc, plot_residuals,
                           plot_observed_predicted, plot_metric, save_figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="显示交互式 Qt 窗口")
    args = parser.parse_args()
    # 必须在导入 Qt 或 pyplot Qt 后端前调用。
    if args.show:
        from utils.qt_runtime import prepare_qt_runtime
        prepare_qt_runtime()
        from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

    root = Path(__file__).resolve().parent
    data = load_swrc_data(root / "data/examples/demo_import.csv",
                          "suction_mpa", "water_percent",
                          suction_type="total", suction_unit="MPa",
                          water_content_kind="gravimetric_percent",
                          dry_density=1.5)
    comparison = compare_models(data, n_starts=12, random_seed=42, rank_by="AICc")
    options = PlotOptions(language="en", suction_scale="log", dpi=300)
    figures = {
        "SWRC_comparison": plot_swrc(comparison, options),
        "Residuals": plot_residuals(comparison, options),
        "Observed_predicted": plot_observed_predicted(comparison, options),
        "AICc_comparison": plot_metric(comparison, "AICc", options),
        "RMSE_comparison": plot_metric(comparison, "RMSE", options),
        "SWRC_comparison_CN": plot_swrc(comparison, PlotOptions(language="zh", suction_scale="symlog")),
    }
    output = root / "outputs" / "plotting_demo"
    for name, fig in figures.items():
        for suffix in (".png", ".svg", ".pdf"):
            save_figure(fig, output / (name + suffix), dpi=options.dpi)
    print(f"Models: {comparison.n_successful}/{comparison.n_models} successful")
    print(f"Saved {len(figures)} figures × 3 formats to {output}")
    if args.show:
        app = QApplication.instance() or QApplication([])
        window = QMainWindow()
        window.setWindowTitle("SWRC Fit - Scientific plotting")
        tabs = QTabWidget()
        window.setCentralWidget(tabs)
        for name, fig in figures.items():
            page = QWidget()
            layout = QVBoxLayout(page)
            canvas = FigureCanvasQTAgg(fig)
            layout.addWidget(NavigationToolbar2QT(canvas, page))
            layout.addWidget(canvas)
            tabs.addTab(page, name)
        window.resize(1100, 780)
        window.show()
        app.exec()


if __name__ == "__main__":
    main()
