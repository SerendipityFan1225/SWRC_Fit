"""Unified robust loss and residual-weight utilities for SWRC fitting.

The robust objective follows scipy.optimize.least_squares exactly:

    cost = 0.5 * f_scale**2 * sum(rho((r / f_scale)**2))

For WLS, the residual passed to the optimizer is sqrt(w_i) * raw_residual_i.
Weights are normalized to have arithmetic mean one, preserving their relative
importance while avoiding an arbitrary global scaling of the objective.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np


LOSS_FUNCTIONS = ("linear", "soft_l1", "huber", "cauchy")
LOSS_LABELS = {
    "linear": "Linear（普通最小二乘）",
    "soft_l1": "Soft-L1",
    "huber": "Huber",
    "cauchy": "Cauchy",
}
WEIGHTING_METHODS = ("none", "wls")


def normalize_loss_name(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("loss 必须为字符串。")
    key = re.sub(r"[\s\-]+", "_", value.strip().lower()).strip("_")
    aliases = {
        "linear": "linear", "least_squares": "linear", "ordinary_least_squares": "linear",
        "soft_l1": "soft_l1", "softl1": "soft_l1",
        "huber": "huber", "cauchy": "cauchy",
    }
    if key not in aliases:
        raise ValueError("损失函数必须为 Linear、Soft-L1、Huber 或 Cauchy。")
    return aliases[key]


def normalize_weighting_name(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("weighting 必须为字符串。")
    key = value.strip().lower().replace("-", "_")
    aliases = {"none": "none", "equal": "none", "equal_weight": "none",
               "wls": "wls", "weighted_least_squares": "wls"}
    if key not in aliases:
        raise ValueError("权重方法必须为 none 或 wls。")
    return aliases[key]


def validate_f_scale(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("f_scale 必须为有限正数。")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("f_scale 必须为有限正数。") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError("f_scale 必须为有限正数。")
    return result


def normalize_weights(weights, n_points: int) -> np.ndarray:
    """Validate and mean-normalize a positive observation-weight vector."""
    if weights is None:
        raise ValueError("选择 WLS 时必须提供实验数据中的权重列。")
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or values.size != int(n_points):
        raise ValueError("WLS 权重数量必须与实验数据点数量一致。")
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("WLS 权重必须全部为有限正数。")
    mean = float(np.mean(values))
    if not math.isfinite(mean) or mean <= 0:
        raise ValueError("WLS 权重均值无效。")
    normalized = np.asarray(values / mean, dtype=float)
    normalized.setflags(write=False)
    return normalized


def estimate_f_scale(residuals) -> float:
    """Estimate a fixed robust scale using the normal-consistent MAD.

    The estimate is calculated once from the initial weighted residual vector,
    before optimization. A small numerical floor prevents zero scale for exact
    or highly quantized data.
    """
    r = np.asarray(residuals, dtype=float)
    if r.ndim != 1 or r.size == 0 or not np.all(np.isfinite(r)):
        raise ValueError("无法从无效初始残差估计 f_scale。")
    center = float(np.median(r))
    mad = float(np.median(np.abs(r - center)))
    scale = 1.482602218505602 * mad
    if not math.isfinite(scale) or scale <= 0:
        # Fallbacks for small samples, repeated residuals or exact synthetic data.
        scale = float(np.sqrt(np.mean((r - center) ** 2)))
    if not math.isfinite(scale) or scale <= 0:
        scale = float(np.max(np.abs(r)))
    reference = max(1.0, float(np.max(np.abs(r))))
    floor = 1e-12 * reference
    return max(scale, floor)


def rho_values(z, loss: str):
    """Return SciPy-compatible rho(z) values for non-negative z."""
    z = np.asarray(z, dtype=float)
    if np.any(z < 0) or not np.all(np.isfinite(z)):
        raise ValueError("标准化平方残差必须为有限非负数。")
    loss = normalize_loss_name(loss)
    if loss == "linear":
        return z
    if loss == "soft_l1":
        return 2.0 * (np.sqrt(1.0 + z) - 1.0)
    if loss == "huber":
        root = np.sqrt(z)
        return np.where(z <= 1.0, z, 2.0 * root - 1.0)
    if loss == "cauchy":
        return np.log1p(z)
    raise AssertionError("unreachable")


def robust_cost(residuals, loss: str = "linear", f_scale: float = 1.0) -> float:
    """Calculate the scalar objective used by SciPy least_squares."""
    r = np.asarray(residuals, dtype=float)
    if r.ndim != 1 or r.size == 0 or not np.all(np.isfinite(r)):
        return math.inf
    loss = normalize_loss_name(loss)
    if loss == "linear":
        return 0.5 * float(np.dot(r, r))
    scale = validate_f_scale(f_scale)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = (r / scale) ** 2
        if not np.all(np.isfinite(z)):
            return math.inf
        value = 0.5 * scale**2 * float(np.sum(rho_values(z, loss)))
    return value if math.isfinite(value) else math.inf


def weighted_residuals(raw_residuals, normalized_weights=None):
    r = np.asarray(raw_residuals, dtype=float)
    if normalized_weights is None:
        return r
    w = np.asarray(normalized_weights, dtype=float)
    if r.shape != w.shape:
        raise ValueError("残差与权重数组长度不一致。")
    return np.sqrt(w) * r
