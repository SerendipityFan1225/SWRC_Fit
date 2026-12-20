"""Export SWRC comparison results without refitting or changing the source data."""

import csv
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from models import registry


METRICS = ("N", "n_params", "R2", "SSE", "RMSE", "MAE", "MBE",
           "AIC", "AICc", "BIC", "AIC_SWRC")


def _cell(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _csv_cell(value):
    value = _cell(value)
    # Protect spreadsheet applications from interpreting untrusted text as formulas.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _append_optional_columns(data, size):
    optional = []
    for attr, label in (("source_rows", "source_row"),
                        ("raw_suction", "raw_suction"),
                        ("raw_water_content", "raw_water_content"),
                        ("weights", "wls_weight")):
        values = getattr(data, attr, None)
        if values is not None:
            if len(values) != size:
                raise ValueError(f"{attr} does not match observation length")
            optional.append((label, values))
    return optional


def build_export_tables(comparison, *, curve_points=500, suction_min_kpa=None,
                        suction_max_kpa=None):
    """Return ordered named tables as (headers, rows).

    All fitted contents are volume fractions, suction in kPa. Curve endpoints
    default to the observed range; zero is kept exactly, not replaced by epsilon.
    Only successful models have parameters/predictions. Missing metrics stay blank.
    """
    if isinstance(curve_points, bool) or not isinstance(curve_points, int) or not 2 <= curve_points <= 100000:
        raise ValueError("curve_points must be 2–100000")
    data = comparison.data
    h = np.asarray(data.suction_kpa, dtype=float)
    theta = np.asarray(data.theta, dtype=float)
    if h.ndim != 1 or h.shape != theta.shape or h.size == 0 or not np.all(np.isfinite(h)) or not np.all(np.isfinite(theta)) or np.any(h < 0) or np.any(theta < 0) or np.any(theta > 1):
        raise ValueError("Invalid observation arrays")
    entries = tuple(comparison.entries)
    ids = [e.model_id for e in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate model IDs")
    successful = [e for e in entries if e.success]
    for entry in successful:
        r = entry.result
        if not np.array_equal(r.suction, h) or not np.array_equal(r.observed, theta):
            raise ValueError(f"Observation order mismatch: {entry.model_id}")
        if (np.shape(r.predicted) != h.shape or np.shape(r.residuals) != h.shape
                or not np.all(np.isfinite(r.predicted)) or
                not np.allclose(r.residuals, r.predicted-theta, rtol=1e-10, atol=1e-12)):
            raise ValueError(f"Invalid fitted values: {entry.model_id}")
    lo = float(h.min()) if suction_min_kpa is None else float(suction_min_kpa)
    hi = float(h.max()) if suction_max_kpa is None else float(suction_max_kpa)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo < 0 or hi < lo:
        raise ValueError("Invalid suction range")
    if lo == hi:
        grid = np.array([lo])
    elif lo > 0:
        grid = np.geomspace(lo, hi, curve_points)
    else:
        positive = h[(h > 0) & (h <= hi)]
        start = float(positive.min()) if positive.size else hi / 1000
        if start == hi or curve_points == 2:
            grid = np.linspace(lo, hi, curve_points)
        else:
            grid = np.r_[0., np.geomspace(start, hi, curve_points-1)]
    grid = np.unique(grid)

    source_path = getattr(data, "source_path", None)
    metadata = [
        ("dataset_name", getattr(data, "name", "")),
        ("source_file", Path(source_path).name if source_path else None),
        ("source_sheet", getattr(data, "sheet_name", None)),
        ("suction_type", getattr(data, "suction_type", None)),
        ("input_suction_unit", getattr(data, "suction_unit", None)),
        ("input_water_content_kind", getattr(data, "water_content_kind", None)),
        ("dry_density_g_cm3", getattr(data, "dry_density", None)),
        ("particle_density_g_cm3", getattr(data, "particle_density", None)),
        ("water_density_g_cm3", getattr(data, "water_density", None)),
        ("standard_suction_unit", "kPa"),
        ("standard_water_content_unit", "m3/m3"),
        ("residual_definition", "predicted - observed"),
        ("ranking_metric", comparison.ranking_metric),
        ("data_points", int(h.size)),
        ("models_total", len(entries)),
        ("models_successful", len(successful)),
        ("models_failed", len(entries)-len(successful)),
        ("optimizer", getattr(comparison, "optimizer", "multi_start_trf")),
        ("loss_function", getattr(comparison, "loss", "linear")),
        ("f_scale", getattr(comparison, "f_scale", None)),
        ("weighting_method", getattr(comparison, "weighting", "none")),
        ("n_starts_requested", comparison.n_starts if getattr(comparison, "optimizer", "multi_start_trf") == "multi_start_trf" else None),
        ("random_seed", comparison.random_seed),
        ("de_options", str(getattr(comparison, "de_options", {}))),
        ("trf_options", str(getattr(comparison, "trf_options", {}))),
        ("curve_min_kpa", lo),
        ("curve_max_kpa", hi),
        ("curve_points_actual", len(grid)),
        ("curve_extrapolation", bool(lo < h.min() or hi > h.max())),
        ("metric_note", "Blank = unavailable; n_params = free fitted parameters"),
    ]
    warnings = getattr(data, "warnings", ()) or ()
    metadata.extend((f"data_warning_{i}", str(w)) for i, w in enumerate(warnings,1))

    ranking_headers = ("rank", "model_id", "model_name", "success", *METRICS, "ranking_note", "error")
    ranking = [tuple(row.get(k) for k in ranking_headers) for row in comparison.summary_rows()]

    params = []
    diagnostics = []
    for entry in entries:
        r = entry.result
        diagnostics.append((entry.model_id, entry.model_name, bool(entry.success),
                            getattr(r, "model_version", None), getattr(r, "algorithm", None),
                            getattr(r, "n_starts", None), getattr(r, "converged_starts", None),
                            getattr(r, "nfev", None), getattr(r, "random_seed", None),
                            getattr(r, "de_success", None), getattr(r, "de_nit", None),
                            getattr(r, "de_nfev", None), getattr(r, "de_best_sse", None),
                            getattr(r, "de_best_cost", None), getattr(r, "trf_success", None),
                            getattr(r, "trf_nfev", None), getattr(r, "trf_final_cost", None),
                            getattr(r, "loss", "linear"), getattr(r, "f_scale", None),
                            getattr(r, "weighting", "none"), getattr(r, "weight_min", None),
                            getattr(r, "weight_max", None), getattr(r, "objective_cost", None),
                            getattr(r, "message", None),
                            " | ".join(getattr(r, "warnings", ()) or ()), entry.error))
        if not entry.success:
            continue
        model = registry.get(entry.model_id)
        specs = {spec.name: spec for spec in model.parameter_specs}
        fixed = getattr(r, "fixed_parameters", {})
        values = dict(r.parameters)
        if entry.model_id == "vg4":
            values["m"] = 1.0 - 1.0 / values["n"]
        elif entry.model_id == "durner":
            values["m1"] = 1.0 - 1.0 / values["n1"]
            values["m2"] = 1.0 - 1.0 / values["n2"]
            values["w2"] = 1.0 - values["w1"]
        elif entry.model_id == "seki":
            values["w2"] = 1.0 - values["w1"]
        for name, value in values.items():
            spec = specs.get(name)
            status = "fixed" if name in fixed else ("free" if spec else "derived")
            params.append((entry.model_id, entry.model_name, name,
                           spec.symbol if spec else name,
                           spec.unit if spec else "dimensionless",
                           float(value), status, spec.description if spec else "Derived parameter"))

    optional = _append_optional_columns(data, len(h))
    obs_headers = ["point", "suction_kpa", "theta_observed_m3_m3"]
    obs_headers.extend(label for label, _ in optional)
    for entry in successful:
        obs_headers.extend((f"{entry.model_id}_predicted", f"{entry.model_id}_residual"))
    obs = []
    for i in range(len(h)):
        row = [i+1, h[i], theta[i]]
        row.extend(values[i] for _, values in optional)
        for entry in successful:
            row.extend((entry.result.predicted[i], entry.result.residuals[i]))
        obs.append(row)

    curves = [grid]
    for entry in successful:
        values = registry.get(entry.model_id).evaluate(grid, entry.result.parameters)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Nonfinite curve: {entry.model_id}")
        curves.append(values)
    curve_headers = ("suction_kpa", *(e.model_id+"_theta_m3_m3" for e in successful))
    return {
        "Metadata": (("field", "value"), metadata),
        "Model_ranking": (ranking_headers, ranking),
        "Parameters": (("model_id","model_name","parameter","symbol","unit","value","status","description"), params),
        "Observations": (tuple(obs_headers), obs),
        "Fitted_curves": (curve_headers, list(zip(*curves))),
        "Diagnostics": (("model_id","model_name","success","version","algorithm","n_starts",
                         "converged_starts","nfev","random_seed","de_success","de_iterations",
                         "de_nfev","de_best_sse","de_best_cost","trf_success","trf_nfev","trf_final_cost",
        "loss","f_scale","weighting","weight_min","weight_max","objective_cost",
        "message","warnings","error"), diagnostics),
    }


def _check_target(path, overwrite):
    if path.exists() and (not path.is_file() or not overwrite):
        raise FileExistsError(str(path))


def _write_atomic(path, writer, overwrite):
    _check_target(path, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        writer(tmp)
        _check_target(path, overwrite)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def export_excel(comparison, path, *, overwrite=False, **curve_options):
    """Write a six-sheet XLSX workbook with numeric values, not rounded strings."""
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Excel output must use .xlsx")
    _check_target(path, overwrite)
    tables = build_export_tables(comparison, **curve_options)
    def write(p):
        wb = Workbook()
        wb.remove(wb.active)
        try:
            for name, (headers, rows) in tables.items():
                ws = wb.create_sheet(name)
                ws.append(headers)
                for cell in ws[1]:
                    cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
                    cell.fill = PatternFill("solid", fgColor="24476B")
                    cell.alignment = Alignment(vertical="center", wrap_text=True)
                ws.row_dimensions[1].height = 30
                widths = [len(str(h)) for h in headers]
                for index, row in enumerate(rows, 2):
                    for col, value in enumerate(row, 1):
                        value = _cell(value)
                        cell = ws.cell(index, col)
                        cell.value = value
                        if isinstance(value, str):
                            cell.data_type = "s"
                        if isinstance(value, float):
                            cell.number_format = "0.000000E+00" if value and abs(value)<.0001 else "0.00000000"
                        widths[col-1] = max(widths[col-1], len(str(value or "")))
                for col, width in enumerate(widths,1):
                    ws.column_dimensions[get_column_letter(col)].width = min(62,max(14,width+2))
                ws.freeze_panes = "A2"
                ws.auto_filter.ref = ws.dimensions
            wb.save(p)
        finally:
            wb.close()
    _write_atomic(path, write, overwrite)
    return path


def export_csv(comparison, directory, *, overwrite=False, **curve_options):
    """Write six UTF-8 BOM CSV files, readable by Excel, Origin and Python."""
    directory = Path(directory)
    tables = build_export_tables(comparison, **curve_options)
    paths = [directory / (name.lower()+".csv") for name in tables]
    for path in paths:
        _check_target(path, overwrite)
    for path, (headers, rows) in zip(paths, tables.values()):
        def write(p):
            with p.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                writer.writerows([_csv_cell(v) for v in row] for row in rows)
        _write_atomic(path, write, overwrite)
    return tuple(paths)
