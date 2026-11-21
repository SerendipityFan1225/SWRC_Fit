"""SWRC 多模型统一参数拟合引擎。"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from models import registry
from .evaluation import calculate_metrics
from .parameters import build_parameter_space


@dataclass
class FitResult:
    """统一拟合结果数据结构。"""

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


def fit_model(
    model_id,
    suction,
    theta,
    n_starts=12,
    random_seed=42,
    max_nfev=2000,
    *,
    parameter_settings=None,
):
    """使用多初始值 TRF 算法进行模型拟合。"""

    # 1. 从模型库读取模型

    model = registry.get(model_id)

    suction = np.asarray(suction, dtype=float)
    theta = np.asarray(theta, dtype=float)

    # 2. 检查试验数据

    if (
        suction.ndim != 1
        or theta.ndim != 1
        or suction.shape != theta.shape
        or suction.size == 0
    ):
        raise ValueError("吸力与含水率数据格式不正确。")

    if (
        not np.all(np.isfinite(suction))
        or not np.all(np.isfinite(theta))
    ):
        raise ValueError("试验数据中存在无效数值。")

    if np.any(suction < 0):
        raise ValueError("吸力不能小于 0。")

    if np.any(theta < 0) or np.any(theta > 1):
        raise ValueError(
            "体积含水率必须位于 0 至 1 之间。"
        )

    if n_starts < 1 or max_nfev < 1:
        raise ValueError("优化次数设置必须为正数。")

    # 3. 获取模型优化空间

    fixed_parameters = {}
    free_names = tuple(spec.name for spec in model.parameter_specs)
    if parameter_settings is None:
        x0, lower, upper, decode = model.fit_space(suction, theta)
    else:
        space = build_parameter_space(model, suction, theta, parameter_settings)
        x0, lower, upper, decode = space.x0, space.lower, space.upper, space.decode
        fixed_parameters = dict(space.fixed_parameters)
        free_names = space.free_names

    n_params = len(x0)

    if suction.size <= n_params:
        raise ValueError("数据数量不足以进行参数拟合。")

    if np.unique(suction).size < n_params:
        raise ValueError("独立吸力水平数量不足。")

    if n_params > 0 and np.ptp(theta) == 0:
        raise ValueError(
            "含水率完全相同，无法有效拟合。"
        )

    # All parameters are fixed: evaluate directly, without calling TRF.
    if n_params == 0:
        params = decode(x0)
        predicted = model.evaluate(suction, params)
        metrics = calculate_metrics(theta, predicted, 0)
        warnings = ["所有模型参数均已固定，仅进行曲线计算。"]
        if metrics["AICc"] is None:
            warnings.append("当前数据条件下 AICc 无法有效计算。")
        return FitResult(
            model_id=model.model_id, model_name=model.name,
            model_version=model.version, parameters=params, metrics=metrics,
            suction=suction.copy(), observed=theta.copy(), predicted=predicted,
            residuals=predicted - theta, algorithm="Fixed parameters (evaluation)",
            success=True, message="参数已固定，无需优化。", n_starts=0,
            converged_starts=0, random_seed=random_seed, nfev=0,
            warnings=warnings, fixed_parameters=fixed_parameters,
            free_parameter_names=free_names,
        )

    # 4. 定义残差函数

    def residual_function(x):

        params = decode(x)

        predicted = model.evaluate(
            suction, params
        )

        return predicted - theta

    # 5. 生成多组参数初始值

    rng = np.random.default_rng(random_seed)

    initial_points = [x0]

    span = upper - lower

    for i in range(n_starts - 1):

        if i % 2 == 0:

            candidate = x0 + rng.normal(
                0.0, 0.15, size=len(x0)
            ) * span

        else:

            candidate = rng.uniform(
                lower, upper
            )

        candidate = np.clip(
            candidate, lower, upper
        )

        initial_points.append(candidate)

    # 6. 执行多初始值 TRF 非线性优化

    best_result = None
    best_sse = np.inf

    converged_starts = 0

    for initial in initial_points:

        result = least_squares(
            residual_function,
            x0=initial,
            bounds=(lower, upper),
            method="trf",
            loss="linear",
            x_scale="jac",
            max_nfev=max_nfev,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )

        if not result.success:
            continue

        current_sse = float(
            np.sum(result.fun ** 2)
        )

        if not np.isfinite(current_sse):
            continue

        converged_starts += 1

        if current_sse < best_sse:

            best_sse = current_sse
            best_result = result

    if best_result is None:
        raise RuntimeError(
            "所有初始值均未成功收敛。"
        )

    # 7. 获取最优模型参数

    best_params = decode(best_result.x)

    predicted = model.evaluate(
        suction, best_params
    )

    residuals = predicted - theta

    # 8. 计算模型评价指标

    metrics = calculate_metrics(
        theta,
        predicted,
        n_params,
    )

    # 9. 检查拟合中的潜在问题

    warnings = []

    if np.any(best_result.active_mask != 0):
        warnings.append(
            "部分优化变量位于搜索边界附近。"
        )

    if np.linalg.matrix_rank(
        best_result.jac
    ) < n_params:
        warnings.append(
            "雅可比矩阵秩不足，参数可能无法唯一识别。"
        )

    if metrics["AICc"] is None:
        warnings.append(
            "当前数据条件下 AICc 无法有效计算。"
        )

    # 10. 返回统一拟合结果

    return FitResult(

        model_id=model.model_id,
        model_name=model.name,
        model_version=model.version,

        parameters=best_params,
        metrics=metrics,

        suction=suction.copy(),
        observed=theta.copy(),
        predicted=predicted,
        residuals=residuals,

        algorithm="Multi-start TRF",
        success=True,
        message=str(best_result.message),

        n_starts=n_starts,
        converged_starts=converged_starts,
        random_seed=random_seed,

        nfev=int(best_result.nfev),
        warnings=warnings,
        fixed_parameters=fixed_parameters,
        free_parameter_names=free_names,
    )
