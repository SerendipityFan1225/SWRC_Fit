"""Rossi-Nimmo 三段连接 SWRC 模型。"""

import numpy as np

from .base import ParameterSpec, SWRCModel


class RNModel(SWRCModel):
    """Rossi-Nimmo junction model."""

    model_id = "rn"
    name = "Rossi-Nimmo (junction)"
    version = "1.0.0"

    reference = (
        "Rossi, C., and Nimmo, J. R. (1994). "
        "Modeling of soil water retention from "
        "saturation to oven dryness. "
        "Water Resources Research, 30(3), 701-708. "
        "DOI: 10.1029/93WR03238"
    )

    # 固定烘干吸力，单位 kPa
    H_D = 1e6

    # 软件数值优化边界
    H0_MIN = 1e-8
    LAMBDA_MIN = 0.05
    LAMBDA_MAX = 100.0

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
            name="h_0",
            symbol="h₀",
            description="特征吸力",
            unit="kPa",
            lower=1e-8,
            upper=1e6,
        ),
        ParameterSpec(
            name="lambda",
            symbol="λ",
            description="模型形状参数",
            unit="-",
            lower=0.05,
            upper=100.0,
        ),
    )

    def _log_junctions(self, params):
        """计算两个连接点的自然对数。"""

        h_0 = float(params["h_0"])
        lam = float(params["lambda"])

        log_hi = (
            np.log(h_0)
            + np.log1p(lam / 2.0) / lam
        )

        log_hj = np.log(self.H_D) - 1.0 / lam

        return log_hi, log_hj

    def validate_parameters(self, params):
        """检查参数及连接点顺序。"""

        super().validate_parameters(params)

        log_hi, log_hj = self._log_junctions(params)

        if log_hi >= log_hj:
            raise ValueError(
                "RN 模型必须满足 h_i < h_j。"
            )

    def junctions(self, params):
        """返回两个连接点，单位 kPa。"""

        self.validate_parameters(params)

        log_hi, log_hj = self._log_junctions(params)

        return (
            float(np.exp(log_hi)),
            float(np.exp(log_hj)),
        )

    def _evaluate(self, suction, params):
        """计算 Rossi-Nimmo 三段含水率。"""

        if np.any(suction > self.H_D):
            raise ValueError(
                "RN 模型吸力不能超过 1e6 kPa。"
            )

        theta_s = float(params["theta_s"])
        h_0 = float(params["h_0"])
        lam = float(params["lambda"])

        log_h0 = np.log(h_0)
        log_hd = np.log(self.H_D)

        log_hi, log_hj = self._log_junctions(params)

        h_i = np.exp(log_hi)
        h_j = np.exp(log_hj)

        se = np.empty_like(suction, dtype=float)

        # 第一段：近饱和区抛物线
        mask1 = suction <= h_i

        se[mask1] = (
            1.0
            - lam / (lam + 2.0)
            * (suction[mask1] / h_i) ** 2
        )

        # 第二段：幂函数
        mask2 = (
            (suction > h_i)
            & (suction <= h_j)
        )

        se[mask2] = np.exp(
            -lam
            * (np.log(suction[mask2]) - log_h0)
        )

        # 第三段：干燥区对数函数
        mask3 = suction > h_j

        coefficient = lam * np.exp(
            -lam * (log_hj - log_h0)
        )

        se[mask3] = coefficient * (
            log_hd - np.log(suction[mask3])
        )

        return theta_s * np.clip(se, 0.0, 1.0)

    def _log_h0_upper(self, lam):
        """根据 lambda 确定 h_0 的可行上限。"""

        return (
            np.log(self.H_D)
            - (1.0 + np.log1p(lam / 2.0)) / lam
            - 1e-6
        )

    def initial_guess(self, suction, theta):
        """根据实验数据生成初始参数。"""

        suction = np.asarray(suction, dtype=float)
        theta = np.asarray(theta, dtype=float)

        if suction.ndim != 1 or theta.ndim != 1:
            raise ValueError("输入必须是一维数组。")

        if suction.size != theta.size or theta.size == 0:
            raise ValueError("数据长度不一致或为空。")

        if not np.all(np.isfinite(suction)):
            raise ValueError("吸力包含无效数值。")

        if not np.all(np.isfinite(theta)):
            raise ValueError("含水率包含无效数值。")

        if np.any(suction < 0):
            raise ValueError("吸力必须为非负数。")

        if np.any(suction > self.H_D):
            raise ValueError("吸力不能超过 1e6 kPa。")

        if np.any((theta < 0) | (theta > 1)):
            raise ValueError("体积含水率必须在 0 到 1 之间。")

        mask = suction > 0

        if not np.any(mask):
            raise ValueError("至少需要一个正吸力数据。")

        positive = suction[mask]
        positive_theta = theta[mask]

        theta_s = float(
            np.clip(np.max(theta), 0.01, 1.0)
        )

        index = np.argmin(
            np.abs(positive_theta - 0.95 * theta_s)
        )

        lam = 0.5

        h_0 = float(
            np.clip(
                positive[index],
                self.H0_MIN,
                np.exp(self._log_h0_upper(lam)),
            )
        )

        return {
            "theta_s": theta_s,
            "h_0": h_0,
            "lambda": lam,
        }

    def fit_space(self, suction, theta):
        """构建满足连接点约束的优化空间。"""

        p = self.initial_guess(suction, theta)

        log_min = np.log(self.H0_MIN)

        log_max = self._log_h0_upper(
            p["lambda"]
        )

        fraction = (
            (np.log(p["h_0"]) - log_min)
            / (log_max - log_min)
        )

        x0 = np.array([
            p["theta_s"],
            fraction,
            np.log(p["lambda"]),
        ])

        lower = np.array([
            1e-8,
            0.0,
            np.log(self.LAMBDA_MIN),
        ])

        upper = np.array([
            1.0,
            1.0,
            np.log(self.LAMBDA_MAX),
        ])

        x0 = np.clip(x0, lower, upper)

        def decode(x):
            """将优化变量转换为物理参数。"""

            lam = float(
                np.clip(
                    np.exp(x[2]),
                    self.LAMBDA_MIN,
                    self.LAMBDA_MAX,
                )
            )

            log_max = self._log_h0_upper(lam)

            log_h0 = (
                log_min
                + x[1] * (log_max - log_min)
            )

            h_0 = float(
                np.clip(
                    np.exp(log_h0),
                    self.H0_MIN,
                    self.H_D,
                )
            )

            return {
                "theta_s": float(x[0]),
                "h_0": h_0,
                "lambda": lam,
            }

        return x0, lower, upper, decode