"""Durner 双峰 van Genuchten SWRC 模型。"""

import numpy as np

from .base import ParameterSpec, SWRCModel


class DurnerModel(SWRCModel):
    """Durner bimodal van Genuchten model."""

    model_id = "durner"
    name = "Durner (bimodal VG)"
    version = "1.0.0"

    reference = (
        "Durner, W. (1994). "
        "Hydraulic conductivity estimation for soils "
        "with heterogeneous pore structure. "
        "Water Resources Research, 30(2), 211-223. "
        "DOI: 10.1029/93WR02676"
    )

    ALPHA_MIN = 1e-12
    ALPHA_MAX = 1e6

    N_MIN = 1.000001
    N_MAX = 100.0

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
            name="alpha1",
            symbol="α₁",
            description="第一子曲线吸力尺度参数",
            unit="1/kPa",
            lower=1e-12,
            upper=1e6,
        ),
        ParameterSpec(
            name="n1",
            symbol="n₁",
            description="第一子曲线形状参数",
            unit="-",
            lower=1.000001,
            upper=100.0,
        ),
        ParameterSpec(
            name="alpha2",
            symbol="α₂",
            description="第二子曲线吸力尺度参数",
            unit="1/kPa",
            lower=1e-12,
            upper=1e6,
        ),
        ParameterSpec(
            name="n2",
            symbol="n₂",
            description="第二子曲线形状参数",
            unit="-",
            lower=1.000001,
            upper=100.0,
        ),
        ParameterSpec(
            name="w1",
            symbol="w₁",
            description="第一子曲线权重",
            unit="-",
            lower=0.0,
            upper=1.0,
        ),
    )

    def validate_parameters(self, params):
        """检查参数范围和物理约束。"""

        super().validate_parameters(params)

        if params["theta_r"] >= params["theta_s"]:
            raise ValueError(
                "残余含水率必须小于饱和含水率。"
            )

        if params["alpha1"] < params["alpha2"]:
            raise ValueError(
                "Durner 模型必须满足 alpha1 >= alpha2。"
            )

    @staticmethod
    def _vg_component(log_h, alpha, n):
        """数值稳定的 VG 子曲线。"""

        m = 1.0 - 1.0 / n

        z = n * (
            log_h + np.log(alpha)
        )

        log_se = -m * np.logaddexp(
            0.0,
            z,
        )

        return np.exp(log_se)

    def _evaluate(self, suction, params):
        """计算双峰 VG 含水率。"""

        theta_s = float(params["theta_s"])
        theta_r = float(params["theta_r"])

        alpha1 = float(params["alpha1"])
        alpha2 = float(params["alpha2"])

        n1 = float(params["n1"])
        n2 = float(params["n2"])

        w1 = float(params["w1"])
        w2 = 1.0 - w1

        # 安全处理零吸力
        log_h = np.full_like(
            suction,
            -np.inf,
            dtype=float,
        )

        np.log(
            suction,
            out=log_h,
            where=suction > 0,
        )

        # 两个 VG 子曲线
        se1 = self._vg_component(
            log_h,
            alpha1,
            n1,
        )

        se2 = self._vg_component(
            log_h,
            alpha2,
            n2,
        )

        # 双峰加权组合
        se = (
            w1 * se1
            + w2 * se2
        )

        return (
            theta_r
            + (theta_s - theta_r) * se
        )

    def initial_guess(self, suction, theta):
        """根据实验数据估计七个参数的初始值。"""

        suction = np.asarray(
            suction,
            dtype=float,
        )

        theta = np.asarray(
            theta,
            dtype=float,
        )

        if suction.ndim != 1 or theta.ndim != 1:
            raise ValueError(
                "输入必须是一维数组。"
            )

        if suction.size != theta.size or theta.size == 0:
            raise ValueError(
                "数据长度不一致或为空。"
            )

        if not np.all(np.isfinite(suction)):
            raise ValueError(
                "吸力包含无效数值。"
            )

        if not np.all(np.isfinite(theta)):
            raise ValueError(
                "含水率包含无效数值。"
            )

        if np.any(suction < 0):
            raise ValueError(
                "吸力必须为非负数。"
            )

        if np.any((theta < 0) | (theta > 1)):
            raise ValueError(
                "体积含水率必须在 0 到 1 之间。"
            )

        positive = suction[suction > 0]

        if positive.size == 0:
            raise ValueError(
                "至少需要一个正吸力数据。"
            )

        theta_s = float(
            np.clip(
                np.max(theta),
                0.01,
                1.0,
            )
        )

        theta_r = float(
            np.clip(
                0.8 * np.min(theta),
                0.0,
                theta_s * (1.0 - 1e-8),
            )
        )

        # 利用对数吸力分位数估计两个吸力尺度
        log_h1, log_h2 = np.quantile(
            np.log(positive),
            [0.25, 0.75],
        )

        log_min = np.log(self.ALPHA_MIN)
        log_max = np.log(self.ALPHA_MAX)

        alpha1 = float(
            np.clip(
                np.exp(
                    np.clip(-log_h1, log_min, log_max)
                ),
                self.ALPHA_MIN,
                self.ALPHA_MAX,
            )
        )

        alpha2 = float(
            np.clip(
                np.exp(
                    np.clip(-log_h2, log_min, log_max)
                ),
                self.ALPHA_MIN,
                self.ALPHA_MAX,
            )
        )

        return {
            "theta_s": theta_s,
            "theta_r": theta_r,
            "alpha1": alpha1,
            "n1": 1.5,
            "alpha2": alpha2,
            "n2": 1.5,
            "w1": 0.5,
        }

    def fit_space(self, suction, theta):
        """构建满足物理约束的七维优化空间。"""

        p = self.initial_guess(
            suction,
            theta,
        )

        log_min = np.log(self.ALPHA_MIN)
        log_max = np.log(self.ALPHA_MAX)

        log_alpha1 = np.log(p["alpha1"])
        log_alpha2 = np.log(p["alpha2"])

        # 将 alpha2 转换为相对位置变量
        span = log_alpha1 - log_min

        if span > 0:
            fraction = (
                (log_alpha2 - log_min)
                / span
            )
        else:
            fraction = 0.0

        x0 = np.array([
            p["theta_s"],
            p["theta_r"] / p["theta_s"],
            log_alpha1,
            fraction,
            np.log(p["n1"] - 1.0),
            np.log(p["n2"] - 1.0),
            p["w1"],
        ])

        lower = np.array([
            1e-8,
            0.0,
            log_min,
            0.0,
            np.log(1e-6),
            np.log(1e-6),
            0.0,
        ])

        upper = np.array([
            1.0,
            1.0 - 1e-8,
            log_max,
            1.0,
            np.log(99.0),
            np.log(99.0),
            1.0,
        ])

        x0 = np.clip(
            x0,
            lower,
            upper,
        )

        def decode(x):
            """将优化变量转换为物理参数。"""

            theta_s = float(x[0])

            theta_r = float(
                theta_s * x[1]
            )

            log_alpha1 = x[2]

            log_alpha2 = (
                log_min
                + x[3] * (log_alpha1 - log_min)
            )

            alpha1 = float(
                np.clip(
                    np.exp(log_alpha1),
                    self.ALPHA_MIN,
                    self.ALPHA_MAX,
                )
            )

            alpha2 = float(
                np.clip(
                    np.exp(log_alpha2),
                    self.ALPHA_MIN,
                    alpha1,
                )
            )

            n1 = float(
                np.clip(
                    1.0 + np.exp(x[4]),
                    self.N_MIN,
                    self.N_MAX,
                )
            )

            n2 = float(
                np.clip(
                    1.0 + np.exp(x[5]),
                    self.N_MIN,
                    self.N_MAX,
                )
            )

            return {
                "theta_s": theta_s,
                "theta_r": theta_r,
                "alpha1": alpha1,
                "n1": n1,
                "alpha2": alpha2,
                "n2": n2,
                "w1": float(x[6]),
            }

        return x0, lower, upper, decode