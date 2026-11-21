"""Fredlund-Xing 广吸力范围土水特征曲线模型。"""

import numpy as np

from .base import SWRCModel, ParameterSpec


class FXModel(SWRCModel):
    """Fredlund-Xing 模型，高吸力修正形式。"""

    model_id = "fx"
    name = "Fredlund-Xing (corrected, hr=3000 kPa)"
    version = "1.0"

    reference = (
        "Fredlund, D.G. and Xing, A. (1994). "
        "Equations for the soil-water characteristic curve. "
        "Canadian Geotechnical Journal, 31(4), 521-532. "
        "DOI: 10.1139/T94-061"
    )

    # 固定的高吸力修正参数
    h_r = 3000.0

    # 模型适用吸力上限，单位kPa
    h_max = 1e6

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
            name="a",
            symbol="a",
            description="吸力尺度参数",
            unit="kPa",
            lower=1e-8,
            upper=1e8,
        ),
        ParameterSpec(
            name="n",
            symbol="n",
            description="脱饱和曲线形状参数",
            unit="-",
            lower=1e-6,
            upper=100.0,
        ),
        ParameterSpec(
            name="m",
            symbol="m",
            description="高吸力区曲线形状参数",
            unit="-",
            lower=1e-6,
            upper=100.0,
        ),
    )

    # 2. 高吸力修正函数
    def correction(self, suction):

        suction = np.asarray(suction, dtype=float)

        if not np.all(np.isfinite(suction)):
            raise ValueError("吸力包含无效数值。")

        if np.any(suction < 0):
            raise ValueError("吸力必须为非负数。")

        if np.any(suction > self.h_max):
            raise ValueError(
                "Fredlund-Xing 修正模型的吸力上限为1e6 kPa。"
            )

        correction = (
            1.0
            - np.log1p(suction / self.h_r)
            / np.log1p(self.h_max / self.h_r)
        )

        return np.clip(correction, 0.0, 1.0)

    # 3. 模型数学方程
    def _evaluate(self, suction, params):

        theta_s = float(params["theta_s"])
        a = float(params["a"])
        n = float(params["n"])
        m = float(params["m"])

        # 高吸力修正系数
        c = self.correction(suction)

        # 避免零吸力取对数
        log_h = np.full(suction.shape, -np.inf)

        np.log(
            suction,
            out=log_h,
            where=suction > 0,
        )

        # 对数空间计算，避免幂运算溢出
        z = n * (log_h - np.log(a))

        log_term = np.logaddexp(1.0, z)

        retention = np.exp(
            -m * np.log(log_term)
        )

        return theta_s * c * retention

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

        if np.any(suction > self.h_max):
            raise ValueError("吸力超出FX模型适用范围。")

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

        target = 0.75 * theta_s

        index = np.argmin(
            np.abs(positive_theta - target)
        )

        a = float(
            np.clip(positive[index], 1e-8, 1e8)
        )

        return {
            "theta_s": theta_s,
            "a": a,
            "n": 1.5,
            "m": 1.0,
        }

    # 5. 有约束的优化参数空间
    def fit_space(self, suction, theta):

        p = self.initial_guess(suction, theta)

        x0 = np.array([
            p["theta_s"],
            np.log(p["a"]),
            np.log(p["n"]),
            np.log(p["m"]),
        ])

        lower = np.array([
            1e-8,
            np.log(1e-8),
            np.log(1e-6),
            np.log(1e-6),
        ])

        upper = np.array([
            1.0,
            np.log(1e8),
            np.log(100.0),
            np.log(100.0),
        ])

        x0 = np.clip(x0, lower, upper)

        # 将优化变量转换为物理参数
        def decode(x):

            return {
                "theta_s": float(x[0]),
                "a": float(
                    np.clip(np.exp(x[1]), 1e-8, 1e8)
                ),
                "n": float(
                    np.clip(np.exp(x[2]), 1e-6, 100.0)
                ),
                "m": float(
                    np.clip(np.exp(x[3]), 1e-6, 100.0)
                ),
            }

        return x0, lower, upper, decode