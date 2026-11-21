"""Kosugi 对数正态孔径分布模型（1996）。"""

import numpy as np
from scipy.special import erfc

from .base import SWRCModel, ParameterSpec


class KosugiModel(SWRCModel):
    """Kosugi 四参数模型。"""

    model_id = "kosugi"
    name = "Kosugi (4 parameters)"
    version = "1.0"

    reference = (
        "Kosugi, K. (1996). Lognormal Distribution "
        "Model for Unsaturated Soil Hydraulic Properties. "
        "Water Resources Research, 32(9), 2697-2703. "
        "DOI: 10.1029/96WR01776"
    )

    # 1. 模型参数定义
    parameter_specs = (
        ParameterSpec(
            name="theta_s",
            symbol="θs",
            description="饱和体积含水率",
            unit="m³/m³",
            lower=1e-8,
            upper=1.0,
        ),
        ParameterSpec(
            name="theta_r",
            symbol="θr",
            description="残余体积含水率",
            unit="m³/m³",
            lower=0.0,
            upper=1.0,
        ),
        ParameterSpec(
            name="h_m",
            symbol="hm",
            description="中值特征吸力",
            unit="kPa",
            lower=1e-8,
            upper=1e12,
        ),
        ParameterSpec(
            name="sigma",
            symbol="σ",
            description="对数孔径分布标准差",
            unit="-",
            lower=1e-3,
            upper=100.0,
        ),
    )

    # 2. 参数合法性检查
    def validate_parameters(self, params):

        super().validate_parameters(params)

        if params["theta_r"] >= params["theta_s"]:
            raise ValueError(
                "残余含水率必须小于饱和含水率。"
            )

    # 3. 模型数学方程
    def _evaluate(self, suction, params):

        theta_s = float(params["theta_s"])
        theta_r = float(params["theta_r"])
        h_m = float(params["h_m"])
        sigma = float(params["sigma"])

        # 将零吸力的对数设置为负无穷
        log_h = np.full(suction.shape, -np.inf)

        np.log(
            suction,
            out=log_h,
            where=suction > 0,
        )

        # 对数正态分布变量
        z = (
            (log_h - np.log(h_m))
            / (np.sqrt(2.0) * sigma)
        )

        # 有效饱和度
        se = 0.5 * erfc(z)

        return theta_r + (theta_s - theta_r) * se

    # 4. 参数初始值估计
    def initial_guess(self, suction, theta):

        suction = np.asarray(suction, dtype=float)
        theta = np.asarray(theta, dtype=float)

        if suction.ndim != 1 or theta.ndim != 1:
            raise ValueError("试验数据必须为一维数组。")

        if suction.size != theta.size or theta.size == 0:
            raise ValueError("吸力与含水率数据长度不正确。")

        if not np.all(np.isfinite(suction)):
            raise ValueError("吸力包含无效数值。")

        if not np.all(np.isfinite(theta)):
            raise ValueError("含水率包含无效数值。")

        if np.any(suction < 0):
            raise ValueError("吸力必须为非负数。")

        if np.any((theta < 0) | (theta > 1)):
            raise ValueError("体积含水率必须在0至1之间。")

        mask = suction > 0

        if not np.any(mask):
            raise ValueError("至少需要一个正吸力数据。")

        positive = suction[mask]
        positive_theta = theta[mask]

        theta_s = float(
            np.clip(np.max(theta), 0.01, 1.0)
        )

        theta_r = float(
            np.clip(
                0.8 * np.min(theta),
                0.0,
                theta_s * (1.0 - 1e-8),
            )
        )

        # 寻找接近有效饱和度0.5的试验点
        target = theta_r + 0.5 * (theta_s - theta_r)

        index = np.argmin(
            np.abs(positive_theta - target)
        )

        h_m = float(
            np.clip(positive[index], 1e-8, 1e12)
        )

        return {
            "theta_s": theta_s,
            "theta_r": theta_r,
            "h_m": h_m,
            "sigma": 2.0,
        }

    # 5. 有约束的优化参数空间
    def fit_space(self, suction, theta):

        p = self.initial_guess(suction, theta)

        x0 = np.array([
            p["theta_s"],
            p["theta_r"] / p["theta_s"],
            np.log(p["h_m"]),
            np.log(p["sigma"]),
        ])

        lower = np.array([
            1e-8,
            0.0,
            np.log(1e-8),
            np.log(1e-3),
        ])

        upper = np.array([
            1.0,
            1.0 - 1e-8,
            np.log(1e12),
            np.log(100.0),
        ])

        x0 = np.clip(x0, lower, upper)

        # 将优化变量转换为物理参数
        def decode(x):

            theta_s = float(x[0])

            return {
                "theta_s": theta_s,
                "theta_r": float(theta_s * x[1]),
                "h_m": float(
                    np.clip(np.exp(x[2]), 1e-8, 1e12)
                ),
                "sigma": float(
                    np.clip(np.exp(x[3]), 1e-3, 100.0)
                ),
            }

        return x0, lower, upper, decode