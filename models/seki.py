"""Seki 双峰对数正态 SWRC 模型。"""

import numpy as np
from scipy.special import erfc

from .base import ParameterSpec, SWRCModel


class SekiModel(SWRCModel):
    """Seki bimodal lognormal model."""

    model_id = "seki"
    name = "Seki (bimodal lognormal)"
    version = "1.0.0"

    reference = (
        "Seki, K. (2007). "
        "SWRC fit - a nonlinear fitting program "
        "with a water retention curve for soils "
        "having unimodal and bimodal pore structure. "
        "Hydrology and Earth System Sciences "
        "Discussions, 4, 407-437. "
        "DOI: 10.5194/hessd-4-407-2007"
    )

    HM_MIN = 1e-8
    HM_MAX = 1e12

    SIGMA_MIN = 1e-3
    SIGMA_MAX = 100.0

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
            name="h_m1",
            symbol="hm₁",
            description="第一孔隙组中值吸力",
            unit="kPa",
            lower=1e-8,
            upper=1e12,
        ),
        ParameterSpec(
            name="sigma1",
            symbol="σ₁",
            description="第一孔隙组对数标准差",
            unit="-",
            lower=1e-3,
            upper=100.0,
        ),
        ParameterSpec(
            name="h_m2",
            symbol="hm₂",
            description="第二孔隙组中值吸力",
            unit="kPa",
            lower=1e-8,
            upper=1e12,
        ),
        ParameterSpec(
            name="sigma2",
            symbol="σ₂",
            description="第二孔隙组对数标准差",
            unit="-",
            lower=1e-3,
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

        if params["h_m1"] > params["h_m2"]:
            raise ValueError(
                "Seki 模型必须满足 h_m1 <= h_m2。"
            )

    @staticmethod
    def _lognormal_component(log_h, h_m, sigma):
        """计算单个 Kosugi 对数正态子曲线。"""

        z = (
            log_h - np.log(h_m)
        ) / (
            np.sqrt(2.0) * sigma
        )

        return 0.5 * erfc(z)

    def _evaluate(self, suction, params):
        """计算 Seki 双峰对数正态含水率。"""

        theta_s = float(params["theta_s"])
        theta_r = float(params["theta_r"])

        h_m1 = float(params["h_m1"])
        h_m2 = float(params["h_m2"])

        sigma1 = float(params["sigma1"])
        sigma2 = float(params["sigma2"])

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

        # 第一对数正态子曲线
        se1 = self._lognormal_component(
            log_h,
            h_m1,
            sigma1,
        )

        # 第二对数正态子曲线
        se2 = self._lognormal_component(
            log_h,
            h_m2,
            sigma2,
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
        """根据实验数据生成初始参数。"""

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

        # 对数吸力的两个分位数
        log_hm1, log_hm2 = np.quantile(
            np.log(positive),
            [0.25, 0.75],
        )

        log_min = np.log(self.HM_MIN)
        log_max = np.log(self.HM_MAX)

        h_m1 = float(
            np.clip(
                np.exp(
                    np.clip(
                        log_hm1,
                        log_min,
                        log_max,
                    )
                ),
                self.HM_MIN,
                self.HM_MAX,
            )
        )

        h_m2 = float(
            np.clip(
                np.exp(
                    np.clip(
                        log_hm2,
                        log_min,
                        log_max,
                    )
                ),
                h_m1,
                self.HM_MAX,
            )
        )

        return {
            "theta_s": theta_s,
            "theta_r": theta_r,
            "h_m1": h_m1,
            "sigma1": 2.0,
            "h_m2": h_m2,
            "sigma2": 2.0,
            "w1": 0.5,
        }

    def fit_space(self, suction, theta):
        """构建满足物理约束的七维优化空间。"""

        p = self.initial_guess(
            suction,
            theta,
        )

        log_min = np.log(self.HM_MIN)
        log_max = np.log(self.HM_MAX)

        log_hm1 = np.log(p["h_m1"])
        log_hm2 = np.log(p["h_m2"])

        span = log_max - log_hm1

        if span > 0:

            fraction = (
                (log_hm2 - log_hm1)
                / span
            )

        else:

            fraction = 0.0

        x0 = np.array([
            p["theta_s"],
            p["theta_r"] / p["theta_s"],
            log_hm1,
            fraction,
            np.log(p["sigma1"]),
            np.log(p["sigma2"]),
            p["w1"],
        ])

        lower = np.array([
            1e-8,
            0.0,
            log_min,
            0.0,
            np.log(self.SIGMA_MIN),
            np.log(self.SIGMA_MIN),
            0.0,
        ])

        upper = np.array([
            1.0,
            1.0 - 1e-8,
            log_max,
            1.0,
            np.log(self.SIGMA_MAX),
            np.log(self.SIGMA_MAX),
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

            log_hm1 = x[2]

            log_hm2 = (
                log_hm1
                + x[3] * (log_max - log_hm1)
            )

            h_m1 = float(
                np.clip(
                    np.exp(log_hm1),
                    self.HM_MIN,
                    self.HM_MAX,
                )
            )

            h_m2 = float(
                np.clip(
                    np.exp(log_hm2),
                    h_m1,
                    self.HM_MAX,
                )
            )

            sigma1 = float(
                np.clip(
                    np.exp(x[4]),
                    self.SIGMA_MIN,
                    self.SIGMA_MAX,
                )
            )

            sigma2 = float(
                np.clip(
                    np.exp(x[5]),
                    self.SIGMA_MIN,
                    self.SIGMA_MAX,
                )
            )

            return {
                "theta_s": theta_s,
                "theta_r": theta_r,
                "h_m1": h_m1,
                "sigma1": sigma1,
                "h_m2": h_m2,
                "sigma2": sigma2,
                "w1": float(x[6]),
            }

        return x0, lower, upper, decode