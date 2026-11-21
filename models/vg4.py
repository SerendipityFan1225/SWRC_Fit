"""van Genuchten 四参数 SWRC 模型。"""

import numpy as np

from .base import SWRCModel, ParameterSpec


class VG4Model(SWRCModel):

    model_id = "vg4"
    name = "van Genuchten (4 parameters)"
    version = "1.0"

    reference = (
        "van Genuchten, M. Th. (1980). "
        "Soil Science Society of America Journal, "
        "44(5), 892-898. "
        "DOI: 10.2136/sssaj1980.03615995004400050002x"
    )

    parameter_specs = (
        ParameterSpec(
            "theta_s", "θs",
            "饱和体积含水率",
            "m³/m³", 0.0, 1.0
        ),
        ParameterSpec(
            "theta_r", "θr",
            "残余体积含水率",
            "m³/m³", 0.0, 1.0
        ),
        ParameterSpec(
            "alpha", "α",
            "特征吸力尺度参数",
            "kPa⁻¹", 0.0, np.inf
        ),
        ParameterSpec(
            "n", "n",
            "曲线形状参数",
            "-", 1.0, np.inf
        ),
    )

    def validate_parameters(self, params):

        super().validate_parameters(params)

        if params["theta_r"] >= params["theta_s"]:
            raise ValueError(
                "残余含水率必须小于饱和含水率。"
            )

        if params["alpha"] <= 0:
            raise ValueError("alpha 必须大于 0。")

        if params["n"] <= 1:
            raise ValueError("n 必须大于 1。")

    def _evaluate(self, suction, params):

        theta_s = params["theta_s"]
        theta_r = params["theta_r"]
        alpha = params["alpha"]
        n = params["n"]

        m = 1.0 - 1.0 / n

        # 对数形式提高宽吸力范围内的数值稳定性
        with np.errstate(divide="ignore"):
            log_x = np.log(alpha) + np.log(suction)

        log_denominator = np.logaddexp(
            0.0, n * log_x
        )

        effective_saturation = np.exp(
            -m * log_denominator
        )

        return (
            theta_r
            + (theta_s - theta_r)
            * effective_saturation
        )

    def initial_guess(self, suction, theta):

        suction = np.asarray(suction, dtype=float)
        theta = np.asarray(theta, dtype=float)

        if (
            suction.size == 0
            or suction.shape != theta.shape
            or not np.all(np.isfinite(suction))
            or not np.all(np.isfinite(theta))
            or np.any(suction < 0)
            or np.any(theta < 0)
            or np.any(theta > 1)
        ):
            raise ValueError("试验数据格式或范围不正确。")

        positive = suction[suction > 0]

        if positive.size == 0:
            raise ValueError("至少需要一个正吸力数据。")

        theta_s = max(0.01, float(np.max(theta)))
        theta_r = 0.8 * float(np.min(theta))

        alpha = 1.0 / float(np.median(positive))

        return {
            "theta_s": theta_s,
            "theta_r": theta_r,
            "alpha": alpha,
            "n": 1.5,
        }

    def fit_space(self, suction, theta):
        """VG4 模型的有约束优化空间。"""

        p = self.initial_guess(suction, theta)

        x0 = np.array([
            p["theta_s"],
            p["theta_r"] / p["theta_s"],
            np.log(p["alpha"]),
            np.log(p["n"] - 1.0),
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
            np.log(99.0),
        ])

        x0 = np.clip(x0, lower, upper)

        def decode(x):
            theta_s = float(x[0])

            return {
                "theta_s": theta_s,
                "theta_r": float(theta_s * x[1]),
                "alpha": float(np.exp(x[2])),
                "n": float(1.0 + np.exp(x[3])),
            }

        return x0, lower, upper, decode