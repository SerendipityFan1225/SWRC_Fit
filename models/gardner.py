"""Gardner 四参数土水特征曲线模型。"""

import numpy as np

from .base import SWRCModel, ParameterSpec


class GardnerModel(SWRCModel):
    """Gardner 四参数模型。"""

    model_id = "gardner"
    name = "Gardner (4 parameters)"
    version = "1.0"

    reference = (
        "Gardner-type SWRC, "
        "Performance Evaluation of Four-Parameter "
        "Models of the Soil-Water Characteristic Curve (2014)"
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
            name="alpha",
            symbol="α",
            description="吸力尺度参数",
            unit="kPa^-1",
            lower=1e-12,
            upper=1e6,
        ),
        ParameterSpec(
            name="n",
            symbol="n",
            description="曲线形状参数",
            unit="-",
            lower=1e-6,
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
        alpha = float(params["alpha"])
        n = float(params["n"])

        # 使用对数空间计算，避免幂运算溢出
        log_h = np.full(suction.shape, -np.inf)

        np.log(
            suction,
            out=log_h,
            where=suction > 0,
        )

        z = n * (np.log(alpha) + log_h)

        se = np.exp(-np.logaddexp(0.0, z))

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

        # 寻找接近有效饱和度0.5的数据点
        target = theta_r + 0.5 * (theta_s - theta_r)

        index = np.argmin(
            np.abs(positive_theta - target)
        )

        h_char = float(
            np.clip(positive[index], 1e-6, 1e12)
        )

        alpha = 1.0 / h_char

        return {
            "theta_s": theta_s,
            "theta_r": theta_r,
            "alpha": alpha,
            "n": 1.0,
        }

    # 5. 有约束的优化参数空间
    def fit_space(self, suction, theta):

        p = self.initial_guess(suction, theta)

        x0 = np.array([
            p["theta_s"],
            p["theta_r"] / p["theta_s"],
            np.log(p["alpha"]),
            np.log(p["n"]),
        ])

        lower = np.array([
            1e-8,
            0.0,
            np.log(1e-12),
            np.log(1e-6),
        ])

        upper = np.array([
            1.0,
            1.0 - 1e-8,
            np.log(1e6),
            np.log(100.0),
        ])

        x0 = np.clip(x0, lower, upper)

        # 将优化变量转换为物理参数
        def decode(x):
            theta_s = float(x[0])

            return {
                "theta_s": theta_s,
                "theta_r": float(theta_s * x[1]),
                "alpha": float(
                    np.clip(np.exp(x[2]), 1e-12, 1e6)
                ),
                "n": float(
                    np.clip(np.exp(x[3]), 1e-6, 100.0)
                ),
            }

        return x0, lower, upper, decode