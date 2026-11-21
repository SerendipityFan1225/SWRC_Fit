"""Tyler-Wheatcraft 三维分形土水特征曲线模型。"""

import numpy as np

from .base import SWRCModel, ParameterSpec


class TWModel(SWRCModel):
    """Tyler-Wheatcraft 三参数分形模型。"""

    model_id = "tw"
    name = "Tyler-Wheatcraft (3D fractal)"
    version = "1.0"

    reference = (
        "Tyler, S.W. and Wheatcraft, S.W. (1990). "
        "Fractal processes in soil water retention. "
        "Water Resources Research, 26(5), 1047-1054. "
        "DOI: 10.1029/WR026i005p01047. "
        "Three-dimensional generalization."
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
            name="h_b",
            symbol="ψb",
            description="进气值",
            unit="kPa",
            lower=1e-8,
            upper=1e8,
        ),
        ParameterSpec(
            name="D",
            symbol="D",
            description="三维孔径分布分形维数",
            unit="-",
            lower=1e-6,
            upper=3.0 - 1e-6,
        ),
    )

    # 2. 模型数学方程
    def _evaluate(self, suction, params):

        theta_s = float(params["theta_s"])
        h_b = float(params["h_b"])
        D = float(params["D"])

        # 饱和区保持饱和含水率
        effective_h = np.maximum(suction, h_b)

        # 对数空间计算
        log_ratio = (
            np.log(effective_h)
            - np.log(h_b)
        )

        retention = np.exp(
            (D - 3.0) * log_ratio
        )

        return theta_s * retention

    # 3. 参数初始值估计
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

        # 估计进气值
        target = 0.95 * theta_s

        index = np.argmin(
            np.abs(positive_theta - target)
        )

        h_b = float(
            np.clip(positive[index], 1e-8, 1e8)
        )

        return {
            "theta_s": theta_s,
            "h_b": h_b,
            "D": 2.5,
        }

    # 4. 有约束的优化参数空间
    def fit_space(self, suction, theta):

        p = self.initial_guess(suction, theta)

        x0 = np.array([
            p["theta_s"],
            np.log(p["h_b"]),
            p["D"],
        ])

        lower = np.array([
            1e-8,
            np.log(1e-8),
            1e-6,
        ])

        upper = np.array([
            1.0,
            np.log(1e8),
            3.0 - 1e-6,
        ])

        x0 = np.clip(x0, lower, upper)

        # 将优化变量转换为物理参数
        def decode(x):

            return {
                "theta_s": float(x[0]),
                "h_b": float(
                    np.clip(np.exp(x[1]), 1e-8, 1e8)
                ),
                "D": float(x[2]),
            }

        return x0, lower, upper, decode