"""Global and local optimizers used by the SWRC fitting engine.

The differential-evolution optimizers operate on the normalized feasible
parameter coordinates supplied by ``core.parameters.ParameterSpace``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import re

import numpy as np
from scipy.optimize import differential_evolution, least_squares

from .objectives import normalize_loss_name, robust_cost, validate_f_scale


DEFAULT_DE_OPTIONS = {
    "strategy": "best1bin",
    "popsize": 10,
    "maxiter": 200,
    "mutation": (0.5, 1.0),
    "recombination": 0.7,
    "tol": 1e-6,
    "atol": 0.0,
    "init": "latinhypercube",
}

DEFAULT_TRF_OPTIONS = {
    "max_nfev": 3000,
    "ftol": 1e-10,
    "xtol": 1e-10,
    "gtol": 1e-10,
}

_PENALTY = 1e100


@dataclass
class HybridResult:
    """Result and stage diagnostics for DE followed by TRF."""

    x: np.ndarray
    residuals: np.ndarray
    sse: float
    success: bool
    message: str
    selected_stage: str
    de_success: bool
    de_message: str
    de_nit: int
    de_nfev: int
    de_best_sse: float
    trf_success: bool | None = None
    trf_message: str = ""
    trf_nfev: int = 0
    nfev: int = 0
    warnings: list[str] = field(default_factory=list)
    de_best_cost: float | None = None
    trf_final_cost: float | None = None
    objective_cost: float | None = None


def normalize_optimizer_name(value):
    """Return a canonical optimizer name."""
    if not isinstance(value, str):
        raise ValueError("optimizer 必须为字符串。")
    key = re.sub(r"[\s+\-]+", "_", value.strip().lower()).strip("_")
    aliases = {
        "trf": "multi_start_trf",
        "multi_start_trf": "multi_start_trf",
        "multistart_trf": "multi_start_trf",
        "de": "de",
        "differential_evolution": "de",
        "de_trf": "de_trf",
        "differential_evolution_trf": "de_trf",
    }
    if key not in aliases:
        raise ValueError("优化算法必须为 Multi-start TRF、DE 或 DE-TRF。")
    return aliases[key]


def _finite_number(value, name, *, minimum=None, maximum=None, strict_min=False):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 必须为有限数值。")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} 必须为有限数值。") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须为有限数值。")
    if minimum is not None and (number <= minimum if strict_min else number < minimum):
        op = ">" if strict_min else ">="
        raise ValueError(f"{name} 必须{op} {minimum}。")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} 必须不大于 {maximum}。")
    return number


def normalize_de_options(options=None):
    """Validate and complete the supported SciPy DE options."""
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError("de_options 必须为字典。")
    unknown = set(options) - set(DEFAULT_DE_OPTIONS)
    if unknown:
        raise ValueError(f"未知 DE 参数：{', '.join(sorted(map(str, unknown)))}")
    result = dict(DEFAULT_DE_OPTIONS)
    result.update(dict(options))

    if not isinstance(result["strategy"], str) or not result["strategy"].strip():
        raise ValueError("DE strategy 必须为非空字符串。")
    result["strategy"] = result["strategy"].strip()

    for name in ("popsize", "maxiter"):
        value = result[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"DE {name} 必须为整数。")
        if value < (1 if name == "popsize" else 0):
            raise ValueError(f"DE {name} 设置无效。")
        result[name] = int(value)

    mutation = result["mutation"]
    if isinstance(mutation, (tuple, list)):
        if len(mutation) != 2:
            raise ValueError("DE mutation 范围必须包含两个数值。")
        lo = _finite_number(mutation[0], "mutation 下限", minimum=0.0)
        hi = _finite_number(mutation[1], "mutation 上限", minimum=0.0)
        if lo > hi or hi >= 2.0:
            raise ValueError("DE mutation 必须满足 0 ≤ 下限 ≤ 上限 < 2。")
        result["mutation"] = (lo, hi)
    else:
        result["mutation"] = _finite_number(mutation, "mutation", minimum=0.0, maximum=2.0, strict_min=True)

    result["recombination"] = _finite_number(
        result["recombination"], "recombination", minimum=0.0, maximum=1.0
    )
    result["tol"] = _finite_number(result["tol"], "DE tol", minimum=0.0)
    result["atol"] = _finite_number(result["atol"], "DE atol", minimum=0.0)
    if result["init"] not in ("latinhypercube", "random", "sobol", "halton"):
        raise ValueError("DE init 必须为 latinhypercube、random、sobol 或 halton。")
    return result


def normalize_trf_options(options=None, *, default_max_nfev=3000):
    """Validate TRF tolerances and evaluation budget."""
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError("trf_options 必须为字典。")
    defaults = dict(DEFAULT_TRF_OPTIONS)
    defaults["max_nfev"] = int(default_max_nfev)
    unknown = set(options) - set(defaults)
    if unknown:
        raise ValueError(f"未知 TRF 参数：{', '.join(sorted(map(str, unknown)))}")
    result = dict(defaults)
    result.update(dict(options))
    value = result["max_nfev"]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("TRF max_nfev 必须为正整数。")
    result["max_nfev"] = int(value)
    for name in ("ftol", "xtol", "gtol"):
        result[name] = _finite_number(result[name], f"TRF {name}", minimum=0.0, strict_min=True)
    return result


def _validate_search_box(lower, upper):
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.ndim != 1 or upper.shape != lower.shape or lower.size == 0:
        raise ValueError("DE 优化边界格式不正确。")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("DE 要求所有自由参数具有有限边界。")
    if np.any(upper <= lower):
        raise ValueError("DE 每个自由参数的上限必须大于下限。")
    return lower, upper


def _residuals_or_none(residual_function, x):
    try:
        residuals = np.asarray(residual_function(x), dtype=float)
    except (ArithmeticError, ValueError, FloatingPointError, OverflowError):
        return None
    if residuals.ndim != 1 or residuals.size == 0 or not np.all(np.isfinite(residuals)):
        return None
    return residuals


def _objective(residual_function, *, loss="linear", f_scale=1.0):
    loss = normalize_loss_name(loss)
    if loss != "linear":
        f_scale = validate_f_scale(f_scale)

    def scalar_objective(x):
        residuals = _residuals_or_none(residual_function, x)
        if residuals is None:
            return _PENALTY
        value = robust_cost(residuals, loss=loss, f_scale=1.0 if loss == "linear" else f_scale)
        return value if math.isfinite(value) else _PENALTY
    return scalar_objective


def run_de(residual_function, x0, lower, upper, *, random_seed=42, options=None,
           loss="linear", f_scale=1.0):
    """Run differential evolution on the supplied bounded coordinates.

    ``x0`` is inserted into the initial population while the remaining
    population is generated using the selected SciPy initialization scheme.
    """
    lower, upper = _validate_search_box(lower, upper)
    x0 = np.asarray(x0, dtype=float)
    if x0.shape != lower.shape or not np.all(np.isfinite(x0)):
        raise ValueError("DE 初始参数格式不正确。")
    if np.any(x0 < lower) or np.any(x0 > upper):
        raise ValueError("DE 初始参数超出搜索边界。")
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer)) or random_seed < 0:
        raise ValueError("random_seed 必须为非负整数。")

    settings = normalize_de_options(options)
    loss = normalize_loss_name(loss)
    if loss != "linear":
        f_scale = validate_f_scale(f_scale)
    bounds = list(zip(lower.tolist(), upper.tolist()))
    return differential_evolution(
        _objective(residual_function, loss=loss, f_scale=f_scale),
        bounds=bounds,
        x0=x0,
        rng=np.random.default_rng(int(random_seed)),
        polish=False,
        **settings,
    )


def run_de_trf(residual_function, x0, lower, upper, *, random_seed=42,
               de_options=None, trf_options=None, loss="linear", f_scale=1.0,
               raw_residual_function=None):
    """Run DE global search and refine its best candidate with bounded TRF.

    ``residual_function`` is the residual vector actually optimized (and may
    include sqrt(WLS weights)). ``raw_residual_function`` is used only to
    report the conventional, unweighted SSE in diagnostics.
    """
    lower, upper = _validate_search_box(lower, upper)
    de_settings = normalize_de_options(de_options)
    trf_settings = normalize_trf_options(trf_options)
    loss = normalize_loss_name(loss)
    if loss != "linear":
        f_scale = validate_f_scale(f_scale)
    raw_function = raw_residual_function or residual_function

    de_result = run_de(
        residual_function, x0, lower, upper,
        random_seed=random_seed, options=de_settings,
        loss=loss, f_scale=f_scale,
    )
    de_residuals = _residuals_or_none(residual_function, de_result.x)
    de_raw = _residuals_or_none(raw_function, de_result.x)
    if de_residuals is None or de_raw is None:
        raise RuntimeError("DE 未能找到有效的有限残差候选解。")
    de_sse = float(np.dot(de_raw, de_raw))
    de_cost = float(de_result.fun)
    if not math.isfinite(de_sse) or de_sse >= _PENALTY or not math.isfinite(de_cost) or de_cost >= _PENALTY:
        raise RuntimeError("DE 未能找到有效的有限残差候选解。")

    warnings = []
    if not bool(de_result.success):
        warnings.append(f"DE 未满足收敛条件：{de_result.message}")

    selected_x = np.asarray(de_result.x, dtype=float).copy()
    selected_raw = de_raw.copy()
    selected_sse = de_sse
    selected_cost = de_cost
    selected_stage = "DE"
    trf_success = None
    trf_message = "TRF 未执行。"
    trf_nfev = 0
    trf_cost = None

    try:
        trf_result = least_squares(
            residual_function,
            x0=de_result.x,
            bounds=(lower, upper),
            method="trf",
            loss=loss,
            f_scale=1.0 if loss == "linear" else f_scale,
            x_scale="jac",
            **trf_settings,
        )
        trf_success = bool(trf_result.success)
        trf_message = str(trf_result.message)
        trf_nfev = int(trf_result.nfev)
        trf_cost = float(trf_result.cost) if math.isfinite(float(trf_result.cost)) else None
        trf_raw = _residuals_or_none(raw_function, trf_result.x)
        if trf_raw is not None and trf_cost is not None:
            trf_sse = float(np.dot(trf_raw, trf_raw))
            if math.isfinite(trf_sse) and trf_cost < selected_cost:
                selected_x = np.asarray(trf_result.x, dtype=float).copy()
                selected_raw = trf_raw.copy()
                selected_sse = trf_sse
                selected_cost = trf_cost
                selected_stage = "TRF"
        if not trf_success:
            warnings.append(f"TRF 未满足收敛条件：{trf_message}")
    except Exception as exc:  # preserve the valid global candidate if local refinement fails
        trf_message = f"{type(exc).__name__}: {exc}"
        warnings.append(f"TRF 精修异常，保留 DE 候选解：{trf_message}")

    message = (
        f"DE: {de_result.message}; TRF: {trf_message}; "
        f"selected={selected_stage}; final objective cost={selected_cost:.12g}"
    )
    return HybridResult(
        x=selected_x,
        residuals=selected_raw,
        sse=selected_sse,
        success=True,
        message=message,
        selected_stage=selected_stage,
        de_success=bool(de_result.success),
        de_message=str(de_result.message),
        de_nit=int(getattr(de_result, "nit", 0)),
        de_nfev=int(getattr(de_result, "nfev", 0)),
        de_best_sse=de_sse,
        trf_success=trf_success,
        trf_message=trf_message,
        trf_nfev=trf_nfev,
        nfev=int(getattr(de_result, "nfev", 0)) + trf_nfev,
        warnings=warnings,
        de_best_cost=de_cost,
        trf_final_cost=trf_cost,
        objective_cost=selected_cost,
    )
