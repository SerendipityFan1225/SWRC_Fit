"""van Genuchten 五参数土水特征曲线模型。"""

import numpy as np

from .base import ParameterSpec
from .vg4 import VG4Model


class VG5Model(VG4Model):
    """van Genuchten 五参数模型。"""

    model_id = "vg5"

    name = "van Genuchten (5 parameters)"

    version = "1.0"

    reference = (
        "van Genuchten, M. Th. (1980). "
        "A closed-form equation for predicting "
        "the hydraulic conductivity of unsaturated soils. "
        "SSSA Journal, 44, 892-898."
    )

    # m 参数默认优化边界
    M_LOWER = 1e-6
    M_UPPER = 100.0

    # 继承 VG4 参数，增加独立参数 m
    parameter_specs = VG4Model.parameter_specs + (
        ParameterSpec(
            name="m",
            symbol="m",
            description="独立形状参数",
            unit="-",
            lower=M_LOWER,
            upper=M_UPPER,
        ),
    )

    def _evaluate(self, suction, params):
        """计算 VG5 模型体积含水率。"""

        theta_s = float(params["theta_s"])
        theta_r = float(params["theta_r"])
        alpha = float(params["alpha"])
        n = float(params["n"])
        m = float(params["m"])

        # 在对数空间计算，减少高吸力下的溢出风险
        with np.errstate(divide="ignore"):
            log_term = n * (
                np.log(alpha) + np.log(suction)
            )

        log_se = -m * np.logaddexp(
            0.0, log_term
        )

        se = np.exp(log_se)

        return theta_r + (theta_s - theta_r) * se

    def initial_guess(self, suction, theta):
        """生成五参数模型初始值。"""

        params = super().initial_guess(suction, theta)

        params["m"] = 1.0 - 1.0 / params["n"]

        return params

    def fit_space(self, suction, theta):
        """定义 VG5 的约束优化空间。"""

        x0, lower, upper, decode_vg4 = (
            super().fit_space(suction, theta)
        )

        # 初始阶段采用 VG4 的 m 值
        p0 = decode_vg4(x0)

        m0 = 1.0 - 1.0 / p0["n"]

        # 增加一个独立优化变量 log(m)
        x0 = np.append(x0, np.log(m0))

        lower = np.append(
            lower,
            np.log(self.M_LOWER)
        )

        upper = np.append(
            upper,
            np.log(self.M_UPPER)
        )

        x0 = np.clip(x0, lower, upper)

        def decode(x):
            # 前四个参数沿用 VG4 的转换方法
            params = decode_vg4(x[:4])

            # m 作为独立参数
            params["m"] = float(
                np.clip(
                    np.exp(x[4]),
                    self.M_LOWER,
                    self.M_UPPER
                )
            )

            return params

        return x0, lower, upper, decode