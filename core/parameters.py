"""Physical parameter controls and feasible optimization coordinates."""

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np

from models import registry


@dataclass(frozen=True)
class ParameterSetting:
    initial: float | None = None
    lower: float | None = None
    upper: float | None = None
    fixed: float | None = None


@dataclass
class ParameterSpace:
    x0: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    decode: object
    free_names: tuple[str, ...]
    fixed_parameters: dict
    physical_bounds: dict


def _number(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} 必须为有限数值。")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} 必须为有限数值。") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} 必须为有限数值。")
    return number


def _default_bounds(model):
    bounds = {s.name: (float(s.lower), float(s.upper))
              for s in model.parameter_specs}
    # VG4/VG5 declare mathematical ranges; use original finite fit limits.
    if model.model_id in ("vg4", "vg5"):
        bounds.update(theta_s=(1e-8, 1.0), alpha=(1e-12, 1e6),
                      n=(1.000001, 100.0))
    if any(not (math.isfinite(lo) and math.isfinite(hi))
           for lo, hi in bounds.values()):
        raise ValueError("模型缺少有限的物理优化边界。")
    return bounds


def _scale_offset(model_id, name):
    if name in ("theta_s", "theta_r", "D", "w1"):
        return None  # linear interpolation
    if (model_id in ("vg4", "vg5") and name == "n") or (
            model_id == "durner" and name in ("n1", "n2")):
        return 1.0
    return 0.0  # logarithmic interpolation


def _to_fraction(value, lo, hi, offset):
    if lo == hi:
        return 0.5
    if value <= lo:
        return 0.0
    if value >= hi:
        return 1.0
    if offset is None:
        return (value - lo) / (hi - lo)
    a, b = math.log(lo - offset), math.log(hi - offset)
    if b == a:
        return (value - lo) / (hi - lo)
    return (math.log(value - offset) - a) / (b - a)


def _from_fraction(z, lo, hi, offset):
    if z <= 0 or lo == hi:
        return lo
    if z >= 1:
        return hi
    if offset is None:
        return min(hi, max(lo, lo + z * (hi - lo)))
    a, b = math.log(lo - offset), math.log(hi - offset)
    if b == a:
        return min(hi, max(lo, lo + z * (hi - lo)))
    return min(hi, max(lo, offset + math.exp(a + z * (b - a))))


def build_parameter_space(model, suction, theta, settings):
    """Map a unit box onto feasible physical parameters; fixed values are eliminated.

    ``settings`` maps physical parameter names to ParameterSetting or a dict
    with initial/lower/upper/fixed. Limits are in physical units, not log units.
    """
    if not isinstance(settings, Mapping):
        raise ValueError("参数设置必须为字典。")
    bounds = _default_bounds(model)
    names = tuple(bounds)
    unknown = set(settings) - set(names)
    if unknown:
        raise ValueError(f"未知参数：{', '.join(map(str, unknown))}")
    initials = {}
    for name in names:
        setting = settings.get(name, ParameterSetting())
        if isinstance(setting, Mapping):
            try:
                setting = ParameterSetting(**setting)
            except TypeError as exc:
                raise ValueError(f"{name} 设置字段错误。") from exc
        if not isinstance(setting, ParameterSetting):
            raise ValueError(f"{name} 参数设置格式错误。")
        default_lo, default_hi = bounds[name]
        lo = default_lo if setting.lower is None else _number(setting.lower, name)
        hi = default_hi if setting.upper is None else _number(setting.upper, name)
        if not default_lo <= lo <= hi <= default_hi:
            raise ValueError(f"{name} 上下限不在允许范围 [{default_lo}, {default_hi}] 内。")
        if setting.fixed is not None:
            value = _number(setting.fixed, name)
            if not lo <= value <= hi:
                raise ValueError(f"{name} 固定值超出上下限。")
            lo = hi = value
        if setting.initial is not None:
            value = _number(setting.initial, name)
            if not lo <= value <= hi:
                raise ValueError(f"{name} 初始值超出上下限或与固定值冲突。")
            initials[name] = value
        bounds[name] = (lo, hi)

    # Tighten *marginal* bounds before constructing conditional intervals.
    # theta_r < theta_s, alpha2 <= alpha1, h_m1 <= h_m2.
    def ordered_pair(small, large, strict=False):
        slo, shi = bounds[small]
        llo, lhi = bounds[large]
        shi = min(shi, float(np.nextafter(lhi, -np.inf)) if strict else lhi)
        llo = max(llo, float(np.nextafter(slo, np.inf)) if strict else slo)
        bounds[small] = (slo, shi)
        bounds[large] = (llo, lhi)

    if "theta_r" in bounds:
        ordered_pair("theta_r", "theta_s", strict=True)
    if model.model_id == "durner":
        ordered_pair("alpha2", "alpha1")
    if model.model_id == "seki":
        ordered_pair("h_m1", "h_m2")

    def rn_cap(lam):
        # Reuse the model's strict junction separation and safety margin.
        return min(model.H_D, math.exp(model._log_h0_upper(lam)))

    if model.model_id == "rn":
        hlo, hhi = bounds["h_0"]
        llo, lhi = bounds["lambda"]
        hhi = min(hhi, rn_cap(lhi))
        if hlo > hhi:
            raise ValueError("RN 参数设置无法满足连接点 h_i < h_j。")
        if rn_cap(llo) < hlo:
            # The cap increases monotonically with lambda. Keep the feasible
            # side of the bisection, including at machine precision.
            a, b = llo, lhi
            for _ in range(64):
                mid = a + (b - a) / 2
                if rn_cap(mid) < hlo:
                    a = mid
                else:
                    b = mid
            llo = b
        bounds["h_0"] = (hlo, hhi)
        bounds["lambda"] = (llo, lhi)

    for name, (lo, hi) in bounds.items():
        if lo > hi:
            raise ValueError(f"{name} 的参数约束无可行解。")
        if name in initials and not lo <= initials[name] <= hi:
            raise ValueError(f"{name} 初始值与关联约束冲突。")

    order = list(names)
    if model.model_id == "rn":
        order = ["theta_s", "lambda", "h_0"]

    def interval(name, params):
        lo, hi = bounds[name]
        if name == "theta_r":
            hi = min(hi, float(np.nextafter(params["theta_s"], -np.inf)))
        elif model.model_id == "durner" and name == "alpha2":
            hi = min(hi, params["alpha1"])
        elif model.model_id == "seki" and name == "h_m2":
            lo = max(lo, params["h_m1"])
        elif model.model_id == "rn" and name == "h_0":
            hi = min(hi, rn_cap(params["lambda"]))
        if lo > hi:
            raise ValueError(f"{name} 的关联约束无可行解。")
        return lo, hi

    fixed = {name: lo for name, (lo, hi) in bounds.items() if lo == hi}
    free_names = tuple(name for name in order if name not in fixed)
    index = {name: i for i, name in enumerate(free_names)}

    def decode(x):
        x = np.asarray(x, dtype=float)
        if x.shape != (len(free_names),) or not np.all(np.isfinite(x)):
            raise ValueError("无效优化变量。")
        if np.any(x < 0) or np.any(x > 1):
            raise ValueError("优化变量超出 [0, 1]。")
        params = {}
        for name in order:
            lo, hi = interval(name, params)
            if name in fixed:
                params[name] = fixed[name]
            else:
                params[name] = _from_fraction(x[index[name]], lo, hi,
                                               _scale_offset(model.model_id, name))
        return {name: params[name] for name in names}

    # Retain existing initial-guess policy; all-fixed mode needs no optimizer.
    auto = {}
    if free_names:
        original_x, _, _, original_decode = model.fit_space(suction, theta)
        auto = original_decode(original_x)

    # If a child has an explicit initial value, choose an automatic parent
    # that can accommodate it without changing that explicit value.
    parents = {}
    if "theta_r" in initials:
        parents["theta_s"] = (float(np.nextafter(initials["theta_r"], np.inf)), None)
    if model.model_id == "durner" and "alpha2" in initials:
        parents["alpha1"] = (initials["alpha2"], None)
    if model.model_id == "seki" and "h_m2" in initials:
        parents["h_m1"] = (None, initials["h_m2"])
    if model.model_id == "rn" and "h_0" in initials and "lambda" not in initials:
        lo, hi = bounds["lambda"]
        if rn_cap(lo) < initials["h_0"]:
            a, b = lo, hi
            for _ in range(64):
                mid = a + (b - a) / 2
                if rn_cap(mid) < initials["h_0"]:
                    a = mid
                else:
                    b = mid
            parents["lambda"] = (b, None)

    params = {}
    x0 = np.empty(len(free_names), dtype=float)
    for name in order:
        lo, hi = interval(name, params)
        if name in fixed:
            params[name] = fixed[name]
            continue
        value = initials.get(name, auto[name])
        if name not in initials and name in parents:
            p_lo, p_hi = parents[name]
            if p_lo is not None:
                value = max(value, p_lo)
            if p_hi is not None:
                value = min(value, p_hi)
        if name in initials and not lo <= value <= hi:
            raise ValueError(f"{name} 初始值与关联参数初值冲突。")
        value = min(hi, max(lo, value))
        offset = _scale_offset(model.model_id, name)
        z = min(1.0, max(0.0, _to_fraction(value, lo, hi, offset)))
        # Preserve representable explicit-parent feasibility after log roundtrip.
        if name in parents and name not in initials:
            p_lo, p_hi = parents[name]
            for _ in range(8):
                decoded = _from_fraction(z, lo, hi, offset)
                if p_lo is not None and decoded < p_lo and z < 1:
                    z = float(np.nextafter(z, 1.0))
                elif p_hi is not None and decoded > p_hi and z > 0:
                    z = float(np.nextafter(z, 0.0))
                else:
                    break
        x0[index[name]] = z
        params[name] = _from_fraction(z, lo, hi, offset)

    model.validate_parameters(decode(x0))
    return ParameterSpace(x0, np.zeros(len(free_names)), np.ones(len(free_names)),
                          decode, free_names, fixed, dict(bounds))


def describe_parameters(model_id, suction, theta, settings=None):
    """Rows for the parameter editor, showing physical values and units."""
    model = registry.get(model_id)
    space = build_parameter_space(model, suction, theta, {} if settings is None else settings)
    initial = space.decode(space.x0)
    return [dict(name=s.name, symbol=s.symbol, description=s.description,
                 unit=s.unit, initial=initial[s.name],
                 lower=space.physical_bounds[s.name][0],
                 upper=space.physical_bounds[s.name][1],
                 fixed=s.name in space.fixed_parameters)
            for s in model.parameter_specs]
