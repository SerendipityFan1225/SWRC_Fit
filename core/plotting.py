"""SWRC 科研绘图：独立于 GUI，不修改原始数据或拟合结果。"""

from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Mapping

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib import font_manager, rc_context
from matplotlib.colors import is_color_like

from models import registry


MODEL_IDS = ("vg4", "vg5", "bc", "gardner", "kosugi", "fx", "tw", "rn", "durner", "seki")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
          "#56B4E9", "#332288", "#882255", "#117733", "#666666")
LINES = ("-", "--", "-.", ":", "-", "--", "-.", ":", "--", "-.")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")
SUCTION_FACTORS = {"kPa": 1.0, "MPa": 0.001, "Pa": 1000.0}
TEXT = {
    "en": {"matric": "Matric suction", "total": "Total suction", "osmotic": "Osmotic suction",
           "unknown": "Suction", "theta": "Volumetric water content",
           "observed": "Observed data", "fit": "SWRC model comparison",
           "residual": "Residual (predicted − observed)", "residual_title": "Residual analysis",
           "prediction": "Predicted", "observation": "Observed", "parity": "Observed vs. predicted",
           "zero": "Zero-suction point(s) omitted on log axis: ",
           "metric": "Model comparison", "none": "No finite metric values",
           "unavailable": "Unavailable", "omitted": "Unavailable model(s): "},
    "zh": {"matric": "基质吸力", "total": "总吸力", "osmotic": "渗透吸力",
           "unknown": "吸力", "theta": "体积含水率",
           "observed": "实测数据", "fit": "SWRC 模型对比",
           "residual": "残差（预测值 − 实测值）", "residual_title": "残差分析",
           "prediction": "预测值", "observation": "实测值", "parity": "实测值与预测值对比",
           "zero": "对数轴未显示零吸力数据点：",
           "metric": "模型评价指标对比", "none": "无有效评价指标",
           "unavailable": "不可用", "omitted": "指标不可用的模型："},
}
METRICS = {"R2": "R²", "SSE": "SSE", "RMSE": "RMSE", "MAE": "MAE", "MBE": "MBE",
           "AIC": "AIC", "AICc": "AICc", "BIC": "BIC", "AIC_SWRC": "AIC_SWRC"}


@dataclass(frozen=True)
class CurveStyle:
    color: str | None = None
    linestyle: str | None = None
    linewidth: float | None = None
    label: str | None = None
    marker: str | None = None


@dataclass(frozen=True)
class PlotOptions:
    language: str = "en"
    suction_unit: str = "kPa"
    theta_unit: str = "fraction"
    suction_scale: str = "log"
    suction_axis: str = "x"
    suction_min_kpa: float | None = None
    suction_max_kpa: float | None = None
    curve_points: int = 500
    figsize: tuple = (8.2, 5.6)
    dpi: int = 300
    fontsize: float = 11
    linewidth: float = 1.8
    marker_size: float = 5.0
    grid: bool = True
    legend: bool = True
    legend_location: str = "auto"
    title: str | None = None
    font_family: str | None = None
    curve_styles: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if self.language not in TEXT:
            raise ValueError("language must be en or zh")
        if self.suction_unit not in SUCTION_FACTORS:
            raise ValueError("Unsupported suction unit")
        if self.theta_unit not in ("fraction", "percent"):
            raise ValueError("theta_unit must be fraction or percent")
        if self.suction_scale not in ("log", "linear", "symlog"):
            raise ValueError("Unsupported suction scale")
        if self.suction_axis not in ("x", "y"):
            raise ValueError("suction_axis must be x or y")
        if not isinstance(self.curve_points, int) or not 2 <= self.curve_points <= 100000:
            raise ValueError("curve_points must be 2–100000")
        if not isinstance(self.dpi, int) or not 36 <= self.dpi <= 1200:
            raise ValueError("dpi must be 36–1200")
        if len(self.figsize) != 2 or any(not np.isfinite(v) or v <= 0 for v in self.figsize):
            raise ValueError("Invalid figure dimensions")
        if any(not np.isfinite(v) or v <= 0 for v in (self.fontsize, self.linewidth, self.marker_size)):
            raise ValueError("Font, line and marker sizes must be positive")
        for value in (self.suction_min_kpa, self.suction_max_kpa):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError("Invalid suction limit")
        if self.suction_min_kpa is not None and self.suction_max_kpa is not None and self.suction_min_kpa >= self.suction_max_kpa:
            raise ValueError("Suction limits must be strictly increasing")
        if self.suction_scale == "log" and self.suction_min_kpa == 0:
            raise ValueError("A logarithmic axis cannot start at zero")
        if not isinstance(self.curve_styles, Mapping):
            raise ValueError("curve_styles must be a mapping")
        if self.legend_location not in ("auto", "best", "outside", "upper right", "upper left",
                                         "lower right", "lower left"):
            raise ValueError("Invalid legend location")


def _font(options):
    available = {f.name for f in font_manager.fontManager.ttflist}
    if options.font_family:
        if options.font_family not in available:
            raise ValueError(f"Font not installed: {options.font_family}")
        return options.font_family
    candidates = ("SimSun", "Microsoft YaHei", "Noto Serif CJK SC", "Noto Sans CJK SC",
                  "Noto Sans CJK JP", "SimHei") if options.language == "zh" else (
                      "Times New Roman", "Liberation Serif", "DejaVu Serif")
    for name in candidates:
        if name in available:
            return name
    return "DejaVu Sans"


def _data(comparison, model_ids):
    h = np.asarray(comparison.data.suction_kpa, dtype=float)
    theta = np.asarray(comparison.data.theta, dtype=float)
    if h.ndim != 1 or h.shape != theta.shape or not h.size or np.any(h < 0) or not np.all(np.isfinite(h)) or not np.all(np.isfinite(theta)):
        raise ValueError("Invalid observation arrays")
    entries = {e.model_id: e for e in comparison.entries}
    if isinstance(model_ids, str):
        model_ids = [model_ids]
    selected = list(entries) if model_ids is None else list(model_ids)
    if len(set(selected)) != len(selected) or any(k not in entries for k in selected):
        raise ValueError("Invalid or duplicate model ID")
    successful = [entries[k] for k in selected if entries[k].success]
    if not successful:
        raise ValueError("No successful model to plot")
    return h, theta, successful


def _style(entry, options):
    i = MODEL_IDS.index(entry.model_id) if entry.model_id in MODEL_IDS else 0
    custom = options.curve_styles.get(entry.model_id, CurveStyle())
    if isinstance(custom, Mapping):
        custom = CurveStyle(**custom)
    if not isinstance(custom, CurveStyle):
        raise ValueError("Invalid curve style")
    color = custom.color if custom.color is not None else COLORS[i]
    if not is_color_like(color):
        raise ValueError("Invalid color")
    width = options.linewidth if custom.linewidth is None else custom.linewidth
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Invalid line width")
    return dict(color=color, linestyle=custom.linestyle or LINES[i], linewidth=width,
                label=custom.label or entry.model_id.upper(), marker=custom.marker or MARKERS[i])


def _figure(options):
    font = _font(options)
    with rc_context({"font.family": font, "font.size": options.fontsize,
                     "axes.unicode_minus": True, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig = Figure(figsize=options.figsize, dpi=100, layout="constrained")
        fig._swrc_export_dpi = options.dpi
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
    return fig, ax, font


def _labels(comparison, options):
    strings = TEXT[options.language]
    kind = str(getattr(comparison.data, "suction_type", "")).lower()
    if kind not in ("matric", "total", "osmotic"):
        kind = "unknown"
    suction = f"{strings[kind]} ({options.suction_unit})"
    unit = "%" if options.theta_unit == "percent" else "m³/m³"
    theta = f"{strings['theta']} ({unit})"
    return strings, suction, theta


def _finish(ax, options, font, xlabel, ylabel, title, *, legend=True):
    ax.set_xlabel(xlabel, fontfamily=font, fontsize=options.fontsize)
    ax.set_ylabel(ylabel, fontfamily=font, fontsize=options.fontsize)
    ax.set_title(title if options.title is None else options.title, fontfamily=font,
                 fontsize=options.fontsize + 2)
    ax.tick_params(direction="in", top=True, right=True, labelsize=options.fontsize)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(font)
    if options.grid:
        ax.grid(True, which="major", color="#D6D6D6", linewidth=.6, alpha=.7)
    ax.set_axisbelow(True)
    if legend and options.legend:
        loc = options.legend_location
        if loc == "auto":
            loc = "outside" if len(ax.get_legend_handles_labels()[0]) > 6 else "best"
        position = ({"loc": "center left", "bbox_to_anchor": (1.02, .5)}
                    if loc == "outside" else {"loc": loc})
        ax.legend(prop={"family": font, "size": max(6, options.fontsize-1)},
                  frameon=True, **position)


def _suction_limits(h, options):
    valid = h > 0 if options.suction_scale == "log" else np.ones(h.shape, dtype=bool)
    if not np.any(valid):
        raise ValueError("A log axis requires positive suction; use linear or symlog")
    lo = float(np.min(h[valid])) if options.suction_min_kpa is None else options.suction_min_kpa
    hi = float(np.max(h[valid])) if options.suction_max_kpa is None else options.suction_max_kpa
    if hi < lo or (options.suction_scale == "log" and lo <= 0):
        raise ValueError("Invalid plotting range")
    # The default range never requests extrapolation.
    return valid & (h >= lo) & (h <= hi), lo, hi


def _grid(h, options, lo, hi):
    if lo == hi:
        return np.array([lo])
    if options.suction_scale == "log":
        return np.geomspace(lo, hi, options.curve_points)
    if options.suction_scale == "symlog":
        positive = h[h > 0]
        threshold = min(float(np.min(positive)), hi) if positive.size else hi
        if lo < threshold < hi and options.curve_points >= 3:
            a = np.linspace(lo, threshold, max(2, options.curve_points//5))
            b = np.geomspace(threshold, hi, options.curve_points-len(a)+1)
            return np.r_[a, b[1:]]
        if lo > 0:
            return np.geomspace(lo, hi, options.curve_points)
    return np.linspace(lo, hi, options.curve_points)


def _scale(ax, h, options, lo, hi, axis):
    factor = SUCTION_FACTORS[options.suction_unit]
    set_scale = ax.set_xscale if axis == "x" else ax.set_yscale
    set_lim = ax.set_xlim if axis == "x" else ax.set_ylim
    if options.suction_scale == "symlog":
        positive = h[h > 0]
        threshold = float(np.min(positive)) if positive.size else 1.
        set_scale("symlog", linthresh=threshold*factor)
    else:
        set_scale(options.suction_scale)
    if lo != hi:
        set_lim(lo*factor, hi*factor)


def _zero_note(ax, h, options, strings, font):
    count = int(np.count_nonzero(h == 0))
    if options.suction_scale == "log" and count:
        ax.text(.01, .015, strings["zero"] + str(count), transform=ax.transAxes,
                fontsize=max(6, options.fontsize-2), fontfamily=font,
                va="bottom", color="#555555")


def _theta_factor(options):
    return 100. if options.theta_unit == "percent" else 1.


def plot_swrc(comparison, options=None, model_ids=None):
    """Continuous curves from model equations, plus observed data."""
    o = options or PlotOptions()
    h, theta, entries = _data(comparison, model_ids)
    valid, lo, hi = _suction_limits(h, o)
    grid = _grid(h, o, lo, hi)
    sf, tf = SUCTION_FACTORS[o.suction_unit], _theta_factor(o)
    strings, slabel, tlabel = _labels(comparison, o)
    fig, ax, font = _figure(o)
    def xy(x, y):
        return (x, y) if o.suction_axis == "x" else (y, x)
    ax.scatter(*xy(h[valid]*sf, theta[valid]*tf), s=o.marker_size**2,
               color="black", label=strings["observed"], zorder=5, clip_on=False)
    for entry in entries:
        predicted = registry.get(entry.model_id).evaluate(grid, entry.result.parameters)
        if not np.all(np.isfinite(predicted)):
            raise ValueError(f"Nonfinite curve: {entry.model_id}")
        style = _style(entry, o)
        marker = style.pop("marker")
        ax.plot(*xy(grid*sf, predicted*tf), marker=marker if len(grid)==1 else None, **style)
    _scale(ax, h, o, lo, hi, o.suction_axis)
    _finish(ax, o, font, *xy(slabel, tlabel), strings["fit"])
    _zero_note(ax, h, o, strings, font)
    return fig


def plot_residuals(comparison, options=None, model_ids=None):
    """Residuals are predicted minus observed, using the original observation order."""
    o = options or PlotOptions()
    h, theta, entries = _data(comparison, model_ids)
    valid, lo, hi = _suction_limits(h, o)
    sf, tf = SUCTION_FACTORS[o.suction_unit], _theta_factor(o)
    strings, slabel, _ = _labels(comparison, o)
    fig, ax, font = _figure(o)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    for entry in entries:
        r = entry.result
        if not np.array_equal(r.suction, h) or not np.array_equal(r.observed, theta):
            raise ValueError("Fit result does not match observation order")
        style = _style(entry, o)
        ax.scatter(h[valid]*sf, np.asarray(r.residuals)[valid]*tf,
                   marker=style["marker"], color=style["color"], label=style["label"],
                   s=o.marker_size**2, clip_on=False)
    unit = "%" if o.theta_unit == "percent" else "m³/m³"
    _scale(ax, h, o, lo, hi, "x")
    _finish(ax, o, font, slabel, f"{strings['residual']} ({unit})", strings["residual_title"])
    _zero_note(ax, h, o, strings, font)
    return fig


def plot_observed_predicted(comparison, options=None, model_ids=None):
    """Observed/predicted water contents with equal scaling and a 1:1 reference."""
    o = options or PlotOptions()
    h, theta, entries = _data(comparison, model_ids)
    tf = _theta_factor(o)
    strings, _, tlabel = _labels(comparison, o)
    fig, ax, font = _figure(o)
    values = [theta*tf]
    for entry in entries:
        r = entry.result
        if not np.array_equal(r.suction, h) or not np.array_equal(r.observed, theta):
            raise ValueError("Fit result does not match observation order")
        predicted = np.asarray(r.predicted)*tf
        values.append(predicted)
        style = _style(entry, o)
        ax.scatter(theta*tf, predicted, marker=style["marker"], color=style["color"],
                   label=style["label"], s=o.marker_size**2)
    lo = min(float(v.min()) for v in values)
    hi = max(float(v.max()) for v in values)
    margin = max((hi-lo)*.06, tf*.001)
    ax.plot([lo-margin, hi+margin], [lo-margin, hi+margin],
            color="black", linestyle="--", linewidth=1, label="1:1")
    ax.set_xlim(lo-margin, hi+margin)
    ax.set_ylim(lo-margin, hi+margin)
    ax.set_aspect("equal", adjustable="box")
    _finish(ax, o, font, f"{strings['observation']} {tlabel}", f"{strings['prediction']} {tlabel}", strings["parity"])
    return fig


def plot_metric(comparison, metric="AICc", options=None, model_ids=None):
    """A single metric chart, respecting undefined values, including AICc."""
    if metric not in METRICS:
        raise ValueError("Unsupported evaluation metric")
    o = options or PlotOptions()
    _, _, entries = _data(comparison, model_ids)
    strings = TEXT[o.language]
    fig, ax, font = _figure(o)
    available, absent = [], []
    for entry in entries:
        value = entry.result.metrics.get(metric)
        if value is None or not np.isfinite(value):
            absent.append(entry.model_id.upper())
        else:
            available.append((entry, float(value)))
    if metric != "MBE":
        available.sort(key=lambda item: item[1], reverse=metric=="R2")
    # Metrics stay in the fitting engine's original units for reproducibility.
    if available:
        y = np.arange(len(available))
        ax.barh(y, [v for _, v in available], color=[_style(e,o)["color"] for e,_ in available])
        ax.set_yticks(y, [_style(e,o)["label"] for e,_ in available])
        ax.invert_yaxis()
        ax.axvline(0, color="#555555", linewidth=.7)
    else:
        ax.text(.5, .5, strings["none"], ha="center", va="center",
                transform=ax.transAxes, fontfamily=font)
        ax.set_yticks([])
    title = strings["metric"] + " — " + METRICS[metric]
    if absent:
        title += "\n" + strings["omitted"] + ", ".join(absent)
    _finish(ax, o, font, METRICS[metric], "", title, legend=False)
    return fig


def save_figure(figure, path, *, dpi=None):
    """Save one figure as PNG, TIFF, SVG or PDF; never opens a GUI."""
    p = Path(path)
    if p.suffix.lower() not in (".png", ".tiff", ".tif", ".svg", ".pdf"):
        raise ValueError("Supported figure formats: PNG, TIFF, SVG, PDF")
    if dpi is None:
        dpi = getattr(figure, "_swrc_export_dpi", 300)
    if not isinstance(dpi, int) or not 36 <= dpi <= 1200:
        raise ValueError("Invalid DPI")
    p.parent.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        figure.savefig(p, dpi=dpi, facecolor="white")
    return p
