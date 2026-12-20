"""Unified SWRC model fitting engine."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from models import registry
from .evaluation import calculate_metrics
from .optimizers import (
    normalize_de_options,
    normalize_optimizer_name,
    normalize_trf_options,
    run_de,
    run_de_trf,
)
from .parameters import build_parameter_space
from .objectives import (normalize_loss_name, normalize_weighting_name, normalize_weights,
                         validate_f_scale, estimate_f_scale, weighted_residuals, robust_cost)


@dataclass
class FitResult:
    """Unified fit result, including optimizer-stage diagnostics."""

    model_id: str
    model_name: str
    model_version: str

    parameters: dict
    metrics: dict

    suction: np.ndarray
    observed: np.ndarray
    predicted: np.ndarray
    residuals: np.ndarray

    algorithm: str
    success: bool
    message: str

    n_starts: int
    converged_starts: int
    random_seed: int

    nfev: int
    warnings: list[str]

    fixed_parameters: dict = field(default_factory=dict)
    free_parameter_names: tuple[str, ...] = ()

    # Added in project schema v2. Defaults keep old in-memory constructors valid.
    de_success: bool | None = None
    de_message: str = ""
    de_nit: int = 0
    de_nfev: int = 0
    de_best_sse: float | None = None
    trf_success: bool | None = None
    trf_message: str = ""
    trf_nfev: int = 0
    optimizer_options: dict = field(default_factory=dict)
    loss: str = "linear"
    f_scale: float | None = None
    weighting: str = "none"
    weight_min: float | None = None
    weight_max: float | None = None
    objective_cost: float | None = None
    de_best_cost: float | None = None
    trf_final_cost: float | None = None


def _validate_data(suction, theta):
    suction = np.asarray(suction, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if (suction.ndim != 1 or theta.ndim != 1 or suction.shape != theta.shape
            or suction.size == 0):
        raise ValueError("吸力与含水率数据格式不正确。")
    if not np.all(np.isfinite(suction)) or not np.all(np.isfinite(theta)):
        raise ValueError("试验数据中存在无效数值。")
    if np.any(suction < 0):
        raise ValueError("吸力不能小于 0。")
    if np.any(theta < 0) or np.any(theta > 1):
        raise ValueError("体积含水率必须位于 0 至 1 之间。")
    return suction, theta


def _fit_result(model, suction, theta, params, free_names, fixed_parameters,
                algorithm, success, message, random_seed, nfev, warnings,
                *, n_starts=0, converged_starts=0, de_success=None,
                de_message="", de_nit=0, de_nfev=0, de_best_sse=None,
                trf_success=None, trf_message="", trf_nfev=0,
                optimizer_options=None, loss="linear", f_scale=None, weighting="none",
                weight_min=None, weight_max=None, objective_cost=None,
                de_best_cost=None, trf_final_cost=None):
    params = {name: float(value) for name, value in params.items()}
    predicted = np.asarray(model.evaluate(suction, params), dtype=float)
    if predicted.shape != theta.shape or not np.all(np.isfinite(predicted)):
        raise RuntimeError("最优参数产生了无效的预测含水率。")
    residuals = predicted - theta
    metrics = calculate_metrics(theta, predicted, len(free_names))
    warnings = list(warnings)
    if metrics["AICc"] is None:
        warnings.append("当前数据条件下 AICc 无法有效计算。")
    if loss != "linear" or weighting != "none":
        # Conventional Gaussian information criteria are not valid for the
        # robust M-estimator / arbitrary relative-weight objective implemented here.
        for key in ("AIC", "AICc", "BIC", "AIC_SWRC"):
            metrics[key] = None
        warnings.append("采用鲁棒损失或 WLS：常规高斯残差信息准则（AIC/AICc/BIC）不用于本次拟合排名；请使用 SSE、RMSE、MAE 或 R²。")
    return FitResult(
        model_id=model.model_id,
        model_name=model.name,
        model_version=model.version,
        parameters=dict(params),
        metrics=metrics,
        suction=suction.copy(),
        observed=theta.copy(),
        predicted=predicted,
        residuals=residuals,
        algorithm=algorithm,
        success=bool(success),
        message=str(message),
        n_starts=int(n_starts),
        converged_starts=int(converged_starts),
        random_seed=int(random_seed),
        nfev=int(nfev),
        warnings=warnings,
        fixed_parameters=dict(fixed_parameters),
        free_parameter_names=tuple(free_names),
        de_success=de_success,
        de_message=str(de_message),
        de_nit=int(de_nit),
        de_nfev=int(de_nfev),
        de_best_sse=None if de_best_sse is None else float(de_best_sse),
        trf_success=trf_success,
        trf_message=str(trf_message),
        trf_nfev=int(trf_nfev),
        optimizer_options=dict(optimizer_options or {}),
        loss=str(loss),
        f_scale=None if f_scale is None else float(f_scale),
        weighting=str(weighting),
        weight_min=None if weight_min is None else float(weight_min),
        weight_max=None if weight_max is None else float(weight_max),
        objective_cost=None if objective_cost is None else float(objective_cost),
        de_best_cost=None if de_best_cost is None else float(de_best_cost),
        trf_final_cost=None if trf_final_cost is None else float(trf_final_cost),
    )


def fit_model(
    model_id,
    suction,
    theta,
    n_starts=12,
    random_seed=42,
    max_nfev=2000,
    *,
    parameter_settings=None,
    optimizer="multi_start_trf",
    de_options=None,
    trf_options=None,
    loss="linear",
    f_scale=None,
    weighting="none",
    weights=None,
):
    """Fit one model using multi-start TRF, DE, or DE-TRF.

    DE-based modes use the common normalized feasible parameter space so that
    global and local stages obey the same fixed, marginal and coupled bounds.
    The legacy multi-start TRF path remains unchanged by default.
    """
    model = registry.get(model_id)
    suction, theta = _validate_data(suction, theta)

    if isinstance(n_starts, (bool, np.bool_)) or not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
        raise ValueError("优化次数设置必须为正整数。")
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer)) or random_seed < 0:
        raise ValueError("random_seed 必须为非负整数。")
    if isinstance(max_nfev, (bool, np.bool_)) or not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
        raise ValueError("max_nfev 必须为正整数。")

    optimizer = normalize_optimizer_name(optimizer)
    loss = normalize_loss_name(loss)
    weighting = normalize_weighting_name(weighting)
    normalized_weight_values = None
    if weighting == "wls":
        normalized_weight_values = normalize_weights(weights, suction.size)
    elif weights is not None:
        # Supplying a weight vector without selecting WLS is almost certainly
        # a configuration mistake; do not silently ignore it.
        raise ValueError("提供了权重数据，但 weighting 未设置为 wls。")
    f_scale = validate_f_scale(f_scale)
    weight_min = float(np.min(normalized_weight_values)) if normalized_weight_values is not None else None
    weight_max = float(np.max(normalized_weight_values)) if normalized_weight_values is not None else None
    de_settings = normalize_de_options(de_options) if optimizer in ("de", "de_trf") else {}
    if optimizer == "de_trf":
        default_trf_nfev = 3000 if int(max_nfev) == 2000 else int(max_nfev)
    else:
        default_trf_nfev = int(max_nfev)
    trf_settings = normalize_trf_options(trf_options, default_max_nfev=default_trf_nfev)
    optimizer_metadata = {
        "optimizer": optimizer,
        "de": dict(de_settings),
        "trf": dict(trf_settings),
        "loss": loss,
        "f_scale_mode": "auto" if (loss != "linear" and f_scale is None) else "manual" if loss != "linear" else "not_used",
        "weighting": weighting,
        "weight_min": weight_min,
        "weight_max": weight_max,
    }

    # The original default TRF path keeps each model's established coordinates.
    # DE modes always use the normalized, shared feasible parameter mapping.
    fixed_parameters = {}
    if optimizer in ("de", "de_trf"):
        space = build_parameter_space(
            model, suction, theta,
            {} if parameter_settings is None else parameter_settings,
        )
        x0, lower, upper, decode = space.x0, space.lower, space.upper, space.decode
        fixed_parameters = dict(space.fixed_parameters)
        free_names = space.free_names
    elif parameter_settings is None:
        x0, lower, upper, decode = model.fit_space(suction, theta)
        free_names = tuple(spec.name for spec in model.parameter_specs)
    else:
        space = build_parameter_space(model, suction, theta, parameter_settings)
        x0, lower, upper, decode = space.x0, space.lower, space.upper, space.decode
        fixed_parameters = dict(space.fixed_parameters)
        free_names = space.free_names

    n_params = len(x0)
    if n_params > 0 and suction.size <= n_params:
        raise ValueError("数据数量不足以进行参数拟合。")
    if n_params > 0 and np.unique(suction).size < n_params:
        raise ValueError("独立吸力水平数量不足。")
    if n_params > 0 and np.ptp(theta) == 0:
        raise ValueError("含水率完全相同，无法有效拟合。")

    # All-fixed mode is evaluation-only for every optimizer.
    if n_params == 0:
        params = decode(x0)
        fixed_predicted = np.asarray(model.evaluate(suction, params), dtype=float)
        fixed_raw_residuals = fixed_predicted - theta
        fixed_weighted_residuals = weighted_residuals(fixed_raw_residuals, normalized_weight_values)
        if loss != "linear" and f_scale is None:
            f_scale = estimate_f_scale(fixed_weighted_residuals)
        optimizer_metadata["f_scale"] = f_scale
        fixed_cost = robust_cost(
            fixed_weighted_residuals, loss=loss,
            f_scale=1.0 if loss == "linear" else f_scale,
        )
        return _fit_result(
            model, suction, theta, params, free_names, fixed_parameters,
            "Fixed parameters (evaluation)", True, "参数已固定，无需优化。",
            random_seed, 0, ["所有模型参数均已固定，仅进行曲线计算。"],
            optimizer_options=optimizer_metadata,
            loss=loss, f_scale=f_scale, weighting=weighting,
            weight_min=weight_min, weight_max=weight_max,
            objective_cost=fixed_cost,
        )

    def raw_residual_function(x):
        params = decode(x)
        predicted = np.asarray(model.evaluate(suction, params), dtype=float)
        if predicted.shape != theta.shape or not np.all(np.isfinite(predicted)):
            raise FloatingPointError("模型产生非有限预测值。")
        return predicted - theta

    def residual_function(x):
        return weighted_residuals(
            raw_residual_function(x), normalized_weight_values
        )

    # Resolve the robust scale once from the initial weighted residual vector.
    # The same fixed scale is used by DE and every TRF start/refinement.
    if loss != "linear" and f_scale is None:
        f_scale = estimate_f_scale(residual_function(x0))
    if loss == "linear":
        f_scale = None
    optimizer_metadata["f_scale"] = f_scale

    # 1) Global DE search.
    if optimizer == "de":
        de_result = run_de(
            residual_function, x0, lower, upper,
            random_seed=int(random_seed), options=de_settings,
            loss=loss, f_scale=1.0 if loss == "linear" else f_scale,
        )
        params = decode(de_result.x)
        raw_residual = raw_residual_function(de_result.x)
        raw_sse = float(np.dot(raw_residual, raw_residual))
        warnings = []
        if not bool(de_result.success):
            warnings.append(f"DE 未满足收敛条件：{de_result.message}")
        return _fit_result(
            model, suction, theta, params, free_names, fixed_parameters,
            "Differential Evolution (DE)", True, str(de_result.message),
            random_seed, int(de_result.nfev), warnings,
            de_success=bool(de_result.success), de_message=str(de_result.message),
            de_nit=int(de_result.nit), de_nfev=int(de_result.nfev),
            de_best_sse=raw_sse, objective_cost=float(de_result.fun),
            optimizer_options=optimizer_metadata,
            loss=loss, f_scale=f_scale, weighting=weighting,
            weight_min=weight_min, weight_max=weight_max,
            de_best_cost=float(de_result.fun),
        )

    # 2) Global DE followed by local TRF refinement.
    if optimizer == "de_trf":
        result = run_de_trf(
            residual_function, x0, lower, upper,
            random_seed=int(random_seed),
            de_options=de_settings,
            trf_options=trf_settings,
            loss=loss,
            f_scale=1.0 if loss == "linear" else f_scale,
            raw_residual_function=raw_residual_function,
        )
        params = decode(result.x)
        optimizer_metadata["selected_stage"] = result.selected_stage
        return _fit_result(
            model, suction, theta, params, free_names, fixed_parameters,
            "DE + TRF", result.success, result.message,
            random_seed, result.nfev, result.warnings,
            de_success=result.de_success, de_message=result.de_message,
            de_nit=result.de_nit, de_nfev=result.de_nfev,
            de_best_sse=result.de_best_sse,
            trf_success=result.trf_success, trf_message=result.trf_message,
            trf_nfev=result.trf_nfev, optimizer_options=optimizer_metadata,
            loss=loss, f_scale=f_scale, weighting=weighting,
            weight_min=weight_min, weight_max=weight_max,
            objective_cost=result.objective_cost,
            de_best_cost=result.de_best_cost,
            trf_final_cost=result.trf_final_cost,
        )

    # 3) Multi-start TRF. The default Linear/equal-weight path is numerically
    # equivalent to the legacy SSE selection; robust/WLS modes select by cost.
    rng = np.random.default_rng(int(random_seed))
    initial_points = [x0]
    span = upper - lower
    for i in range(int(n_starts) - 1):
        if i % 2 == 0:
            candidate = x0 + rng.normal(0.0, 0.15, size=len(x0)) * span
        else:
            candidate = rng.uniform(lower, upper)
        initial_points.append(np.clip(candidate, lower, upper))

    best_result = None
    best_cost = np.inf
    converged_starts = 0
    for initial in initial_points:
        result = least_squares(
            residual_function,
            x0=initial,
            bounds=(lower, upper),
            method="trf",
            loss=loss,
            f_scale=1.0 if loss == "linear" else f_scale,
            x_scale="jac",
            **trf_settings,
        )
        if not result.success:
            continue
        current_cost = float(result.cost)
        if not np.isfinite(current_cost):
            continue
        converged_starts += 1
        if current_cost < best_cost:
            best_cost = current_cost
            best_result = result

    if best_result is None:
        raise RuntimeError("所有初始值均未成功收敛。")

    warnings = []
    if np.any(best_result.active_mask != 0):
        warnings.append("部分优化变量位于搜索边界附近。")
    if np.linalg.matrix_rank(best_result.jac) < n_params:
        warnings.append("雅可比矩阵秩不足，参数可能无法唯一识别。")
    raw_residual = raw_residual_function(best_result.x)
    raw_sse = float(np.dot(raw_residual, raw_residual))
    return _fit_result(
        model, suction, theta, decode(best_result.x), free_names,
        fixed_parameters, "Multi-start TRF", True, str(best_result.message),
        random_seed, int(best_result.nfev), warnings,
        n_starts=int(n_starts), converged_starts=converged_starts,
        trf_success=True, trf_message=str(best_result.message),
        trf_nfev=int(best_result.nfev), optimizer_options=optimizer_metadata,
        loss=loss, f_scale=f_scale, weighting=weighting,
        weight_min=weight_min, weight_max=weight_max,
        objective_cost=best_cost, trf_final_cost=best_cost,
    )
