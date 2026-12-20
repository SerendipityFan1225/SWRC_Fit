"""Self-contained, versioned SWRC project files (JSON, never pickle)."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
import json
import math
import os

import numpy as np

from core.comparison import ComparisonEntry, ComparisonResult, RANKING_METRICS
from core.data_io import SWRCData
from core.evaluation import calculate_metrics
from core.fitting import FitResult
from core.optimizers import normalize_de_options, normalize_optimizer_name, normalize_trf_options
from core.objectives import normalize_loss_name, normalize_weighting_name, validate_f_scale
from core.plotting import CurveStyle, PlotOptions
from models import registry


FORMAT = "SWRC_Fit_project"
SCHEMA_VERSION = 3
EXTENSION = ".swrcproj"
MAX_BYTES = 100 * 1024 * 1024
DATA_FIELDS = (
    "name", "source_path", "sheet_name", "suction_type", "suction_unit",
    "water_content_kind", "raw_suction", "raw_water_content", "suction_kpa",
    "theta", "source_rows", "dry_density", "particle_density", "water_density",
    "warnings", "weights",
)
ARRAY_FIELDS = ("raw_suction", "raw_water_content", "suction_kpa", "theta")


@dataclass(frozen=True)
class SWRCProject:
    name: str
    saved_at: str
    comparison: ComparisonResult
    parameter_settings: dict
    plot_options: PlotOptions
    notes: str = ""

    @property
    def data(self):
        return self.comparison.data


def _json_value(value):
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) for k in value):
            raise ValueError("Project dictionary keys must be strings")
        return {k: _json_value(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite project value")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError(f"Unsupported project value: {type(value).__name__}")


def _basename(value):
    # Save only the source filename, not a potentially private absolute path.
    return PureWindowsPath(str(value).replace("/", "\\")).name if value else ""


def _data_payload(data):
    out = {name: getattr(data, name, None) for name in DATA_FIELDS}
    out["source_path"] = _basename(out["source_path"])
    return _json_value(out)


def _vector(values, name):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"Invalid {name} array")
    a = a.copy()
    a.setflags(write=False)
    return a


def _load_data(payload):
    if not isinstance(payload, dict):
        raise ValueError("Invalid project data fields")
    legacy_fields = set(DATA_FIELDS) - {"weights"}
    if set(payload) not in (set(DATA_FIELDS), legacy_fields):
        raise ValueError("Invalid project data fields")
    d = dict(payload)
    d.setdefault("weights", None)
    for name in ARRAY_FIELDS:
        d[name] = _vector(d[name], name)
    n = len(d["theta"])
    if any(len(d[name]) != n for name in ARRAY_FIELDS):
        raise ValueError("Project data array length mismatch")
    if np.any(d["suction_kpa"] < 0) or np.any(d["theta"] < 0) or np.any(d["theta"] > 1):
        raise ValueError("Invalid standardized suction or water content")
    rows = d["source_rows"]
    if not isinstance(rows, list) or len(rows) != n or any(type(i) is not int or i < 1 for i in rows):
        raise ValueError("Invalid original source rows")
    d["source_rows"] = tuple(rows)
    if d["weights"] is not None:
        d["weights"] = _vector(d["weights"], "weights")
        if len(d["weights"]) != n or np.any(d["weights"] <= 0):
            raise ValueError("Invalid project weights")
    for key in ("name", "suction_type", "suction_unit", "water_content_kind"):
        if not isinstance(d[key], str):
            raise ValueError(f"Invalid {key}")
    for key in ("dry_density", "particle_density", "water_density"):
        v = d[key]
        if v is not None and (type(v) not in (int,float) or not math.isfinite(v) or v <= 0):
            raise ValueError(f"Invalid {key}")
    if not isinstance(d["warnings"], list) or any(not isinstance(w,str) for w in d["warnings"]):
        raise ValueError("Invalid data warnings")
    d["warnings"] = tuple(d["warnings"])
    d["source_path"] = Path(_basename(d["source_path"]))
    return SWRCData(**d)


def _fit_payload(result):
    if result is None:
        return None
    return _json_value({f.name: getattr(result,f.name) for f in fields(FitResult)})


def _load_fit(payload, data, model_id):
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError("Invalid fit result fields")
    all_fields = {f.name for f in fields(FitResult)}
    de_defaults = {
        "de_success": None,
        "de_message": "",
        "de_nit": 0,
        "de_nfev": 0,
        "de_best_sse": None,
        "trf_success": None,
        "trf_message": "",
        "trf_nfev": 0,
        "optimizer_options": {},
    }
    robust_defaults = {
        "loss": "linear",
        "f_scale": None,
        "weighting": "none",
        "weight_min": None,
        "weight_max": None,
        "objective_cost": None,
        "de_best_cost": None,
        "trf_final_cost": None,
    }
    v1_fields = all_fields - set(de_defaults) - set(robust_defaults)
    v2_fields = all_fields - set(robust_defaults)
    if set(payload) == all_fields:
        d = dict(payload)
    elif set(payload) == v2_fields:
        d = dict(payload)
        d.update(robust_defaults)
    elif set(payload) == v1_fields:
        d = dict(payload)
        d.update(de_defaults)
        d.update(robust_defaults)
    else:
        raise ValueError("Invalid fit result fields")
    if d["model_id"] != model_id:
        raise ValueError("Model ID mismatch")
    model = registry.get(model_id)
    if d["model_version"] != model.version:
        raise ValueError(f"Model version changed: {model_id}; cannot safely restore this result")
    for key in ("suction", "observed", "predicted", "residuals"):
        d[key] = _vector(d[key], key)
    h, theta = data.suction_kpa, data.theta
    if not np.array_equal(d["suction"],h) or not np.array_equal(d["observed"],theta):
        raise ValueError("Fit observations differ from project data")
    if d["predicted"].shape != h.shape or d["residuals"].shape != h.shape:
        raise ValueError("Fit array length mismatch")
    if not isinstance(d["parameters"],dict) or not isinstance(d["fixed_parameters"],dict):
        raise ValueError("Invalid parameter mapping")
    specs = {s.name for s in model.parameter_specs}
    if set(d["parameters"]) != specs:
        raise ValueError("Parameter names differ from model specification")
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in d["parameters"].values()):
        raise ValueError("Invalid numeric parameter")
    fixed = d["fixed_parameters"]
    if any(k not in specs or v != d["parameters"][k] for k,v in fixed.items()):
        raise ValueError("Invalid fixed parameter")
    names = d["free_parameter_names"]
    if not isinstance(names,list) or set(names) != specs-set(fixed) or len(names) != len(set(names)):
        raise ValueError("Invalid free parameter names")
    d["free_parameter_names"] = tuple(names)
    d["loss"] = normalize_loss_name(d["loss"])
    d["weighting"] = normalize_weighting_name(d["weighting"])
    d["f_scale"] = validate_f_scale(d["f_scale"])
    model.validate_parameters(d["parameters"])
    expected = model.evaluate(h,d["parameters"])
    if not np.allclose(d["predicted"],expected,rtol=1e-10,atol=1e-12):
        raise ValueError("Stored model predictions are inconsistent")
    if not np.allclose(d["residuals"],d["predicted"]-theta,rtol=1e-10,atol=1e-12):
        raise ValueError("Stored residuals are inconsistent")
    metrics = calculate_metrics(theta,d["predicted"],len(names))
    if d["loss"] != "linear" or d["weighting"] != "none":
        for key in ("AIC", "AICc", "BIC", "AIC_SWRC"):
            metrics[key] = None
    if not isinstance(d["metrics"],dict) or set(d["metrics"]) != set(metrics):
        raise ValueError("Invalid metrics fields")
    for key, expected in metrics.items():
        value = d["metrics"][key]
        if expected is None:
            if value is not None:
                raise ValueError(f"Inconsistent metric: {key}")
        elif type(value) not in (int,float) or not math.isclose(value,expected,rel_tol=1e-9,abs_tol=1e-12):
            raise ValueError(f"Inconsistent metric: {key}")
    if type(d["success"]) is not bool or any(type(d[k]) is not int or d[k]<0 for k in
                ("n_starts","converged_starts","random_seed","nfev")):
        raise ValueError("Invalid fit diagnostics")
    for key in ("de_success", "trf_success"):
        if d[key] is not None and type(d[key]) is not bool:
            raise ValueError("Invalid optimizer stage status")
    for key in ("de_nit", "de_nfev", "trf_nfev"):
        if type(d[key]) is not int or d[key] < 0:
            raise ValueError("Invalid optimizer stage count")
    for key in ("de_message", "trf_message"):
        if not isinstance(d[key], str):
            raise ValueError("Invalid optimizer stage message")
    value = d["de_best_sse"]
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ValueError("Invalid DE best SSE")
    if not isinstance(d["optimizer_options"], dict):
        raise ValueError("Invalid optimizer options")
    for key in ("weight_min", "weight_max", "objective_cost", "de_best_cost", "trf_final_cost"):
        value = d[key]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid fit diagnostic: {key}")
    if d["weighting"] == "wls" and data.weights is None:
        raise ValueError("WLS fit result requires project observation weights")
    return FitResult(**d)


def _restore(payload):
    if not isinstance(payload,dict) or payload.get("format") != FORMAT:
        raise ValueError("Not a SWRC Fit project")
    schema_version = payload.get("schema_version")
    if type(schema_version) is not int or schema_version not in (1, 2, SCHEMA_VERSION):
        raise ValueError("Unsupported project schema version")
    data = _load_data(payload["data"])
    if payload["ranking_metric"] not in RANKING_METRICS:
        raise ValueError("Invalid ranking metric")
    for key in ("n_starts","random_seed"):
        if type(payload[key]) is not int or payload[key] < (1 if key=="n_starts" else 0):
            raise ValueError(f"Invalid {key}")
    entries = []
    seen = set()
    for item in payload["entries"]:
        model_id = item["model_id"]
        if model_id in seen:
            raise ValueError("Duplicate model in project")
        seen.add(model_id)
        registry.get(model_id)
        r = _load_fit(item["result"],data,model_id)
        error = item["error"]
        if error is not None and not isinstance(error,str):
            raise ValueError("Invalid error message")
        if r is None and error is None:
            raise ValueError("Missing fit result or error")
        entries.append(ComparisonEntry(model_id,item["model_name"],r,error))
    settings = payload["parameter_settings"]
    if not isinstance(settings,dict):
        raise ValueError("Invalid parameter settings")
    for model_id, controls in settings.items():
        model = registry.get(model_id)
        if not isinstance(controls,dict) or set(controls)-{s.name for s in model.parameter_specs}:
            raise ValueError("Invalid model parameter settings")
        for control in controls.values():
            if not isinstance(control,dict) or set(control)-{"initial","lower","upper","fixed"}:
                raise ValueError("Invalid parameter control")
            if any(v is not None and type(v) not in (int,float) for v in control.values()):
                raise ValueError("Invalid parameter control value")
    opts = dict(payload["plot_options"])
    if "figsize" in opts:
        opts["figsize"] = tuple(opts["figsize"])
    if "curve_styles" in opts:
        if not isinstance(opts["curve_styles"],dict):
            raise ValueError("Invalid curve styles")
        opts["curve_styles"] = {key:CurveStyle(**value) for key,value in opts["curve_styles"].items()}
    plot_options = PlotOptions(**opts)
    for k in ("name","saved_at","notes"):
        if not isinstance(payload[k],str):
            raise ValueError(f"Invalid project {k}")
    optimizer = normalize_optimizer_name(payload.get("optimizer", "multi_start_trf"))
    loss = normalize_loss_name(payload.get("loss", "linear"))
    weighting = normalize_weighting_name(payload.get("weighting", "none"))
    f_scale = validate_f_scale(payload.get("f_scale"))
    if weighting == "wls" and data.weights is None:
        raise ValueError("WLS 项目缺少实验权重数据。")
    raw_de_options = payload.get("de_options", {})
    raw_trf_options = payload.get("trf_options", {})
    de_options = normalize_de_options(raw_de_options) if optimizer in ("de", "de_trf") else {}
    trf_options = normalize_trf_options(
        raw_trf_options,
        default_max_nfev=3000 if optimizer == "de_trf" else 2000,
    )
    comparison = ComparisonResult(
        data, tuple(entries), payload["ranking_metric"],
        payload["n_starts"], payload["random_seed"],
        optimizer=optimizer, de_options=de_options, trf_options=trf_options,
        loss=loss, f_scale=f_scale, weighting=weighting,
    )
    return SWRCProject(payload["name"],payload["saved_at"],comparison,settings,
                       plot_options,payload["notes"])


def save_project(comparison, path, *, name=None, notes="", parameter_settings=None,
                 plot_options=None, overwrite=False):
    """Save data, fit results and settings atomically without altering the source."""
    path = Path(path)
    if path.suffix.lower() != EXTENSION:
        raise ValueError(f"Project file must end in {EXTENSION}")
    if path.exists() and (not overwrite or not path.is_file()):
        raise FileExistsError(str(path))
    payload = _json_value({
        "format": FORMAT, "schema_version": SCHEMA_VERSION,
        "name": name if name is not None else comparison.data.name,
        "notes": notes, "saved_at": datetime.now(timezone.utc).isoformat(),
        "data": _data_payload(comparison.data),
        "ranking_metric": comparison.ranking_metric,
        "n_starts": comparison.n_starts, "random_seed": comparison.random_seed,
        "optimizer": comparison.optimizer,
        "de_options": comparison.de_options,
        "trf_options": comparison.trf_options,
        "loss": getattr(comparison, "loss", "linear"),
        "f_scale": getattr(comparison, "f_scale", None),
        "weighting": getattr(comparison, "weighting", "none"),
        "entries": [{"model_id":e.model_id,"model_name":e.model_name,
                     "result":_fit_payload(e.result),"error":e.error} for e in comparison.entries],
        "parameter_settings": parameter_settings if parameter_settings is not None else {},
        "plot_options": plot_options if plot_options is not None else PlotOptions(),
    })
    _restore(payload)
    body = json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2).encode("utf-8")
    if len(body) > MAX_BYTES:
        raise ValueError("Project file is too large")
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,suffix=EXTENSION,delete=False) as temp:
        tmp = Path(temp.name)
        temp.write(body)
    try:
        if path.exists() and (not overwrite or not path.is_file()):
            raise FileExistsError(str(path))
        os.replace(tmp,path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def _reject_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def _unique_keys(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_project(path):
    """Read a project, validate data and results, and return an independent snapshot."""
    path = Path(path)
    if path.suffix.lower() != EXTENSION:
        raise ValueError(f"Project file must end in {EXTENSION}")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Project file is too large")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"),parse_constant=_reject_constant,
                             object_pairs_hook=_unique_keys)
        return _restore(_json_value(payload))
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError, AttributeError) as exc:
        raise ValueError(f"Cannot load project: {exc}") from exc
