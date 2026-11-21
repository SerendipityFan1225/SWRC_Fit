"""Brooks-Corey 四参数土水特征曲线模型。"""

import numpy as np

from .base import SWRCModel, ParameterSpec


class BCModel(SWRCModel):
    """Brooks-Corey 模型。"""

    model_id = "bc"

    name = "Brooks-Corey"

    version = "1.0"

    reference = (
        "Brooks, R. H., and Corey, A. T. (1964). "
        "Hydraulic Properties of Porous Media. "
        "Hydrology Paper No. 3, "
        "Colorado State University."
    )

    HB_LOWER = 1e-8
    HB_UPPER = 1e8

    LAMBDA_LOWER = 1e-6
    LAMBDA_UPPER = 100.0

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
            name="h_b",
            symbol="ψb",
            description="进气吸力",
            unit="kPa",
            lower=HB_LOWER,
            upper=HB_UPPER,
        ),

        ParameterSpec(
            name="lambda",
            symbol="λ",
            description="孔径分布指数",
            unit="-",
            lower=LAMBDA_LOWER,
            upper=LAMBDA_UPPER,
        ),
    )

    def validate_parameters(self, params):
        """检查物理参数。"""

        super().validate_parameters(params)

        if float(params["theta_r"]) >= float(params["theta_s"]):
            raise ValueError(
                "残余含水率必须小于饱和含水率。"
            )

    def _evaluate(self, suction, params):
        """计算 Brooks-Corey 模型含水率。"""

        theta_s = float(params["theta_s"])

        theta_r = float(params["theta_r"])

        h_b = float(params["h_b"])

        lam = float(params["lambda"])

        # 当吸力不大于进气吸力时，Se = 1
        effective_h = np.maximum(suction, h_b)

        # 使用对数计算，提高数值稳定性
        log_ratio = (
            np.log(effective_h) - np.log(h_b)
        )

        se = np.exp(-lam * log_ratio)

        return theta_r + (theta_s - theta_r) * se

    def initial_guess(self, suction, theta):
        """根据实验数据生成参数初始值。"""

        suction = np.asarray(suction, dtype=float)

        theta = np.asarray(theta, dtype=float)

        if (
            suction.ndim != 1
            or theta.ndim != 1
            or suction.size != theta.size
            or suction.size == 0
        ):
            raise ValueError("吸力和含水率数据格式错误。")

        if (
            not np.all(np.isfinite(suction))
            or not np.all(np.isfinite(theta))
            or np.any(suction < 0)
            or np.any(theta < 0)
            or np.any(theta > 1)
        ):
            raise ValueError("吸力或含水率数据无效。")

        positive = suction > 0

        if not np.any(positive):
            raise ValueError("至少需要一个正吸力数据。")

        theta_s = float(
            np.clip(np.max(theta), 0.01, 1.0)
        )

        theta_r = float(
            np.clip(
                0.8 * np.min(theta),
                0.0,
                theta_s * (1.0 - 1e-8)
            )
        )

        # 根据接近饱和状态的数据估计进气吸力
        target = theta_r + 0.95 * (
            theta_s - theta_r
        )

        positive_h = suction[positive]

        positive_theta = theta[positive]

        index = np.argmin(
            np.abs(positive_theta - target)
        )

        h_b = float(
            np.clip(
                positive_h[index],
                self.HB_LOWER,
                self.HB_UPPER
            )
        )

        return {
            "theta_s": theta_s,
            "theta_r": theta_r,
            "h_b": h_b,
            "lambda": 0.5,
        }

    def fit_space(self, suction, theta):
        """定义模型约束优化空间。"""

        p = self.initial_guess(suction, theta)

        x0 = np.array([
            p["theta_s"],
            p["theta_r"] / p["theta_s"],
            np.log(p["h_b"]),
            np.log(p["lambda"]),
        ])

        lower = np.array([
            1e-8,
            0.0,
            np.log(self.HB_LOWER),
            np.log(self.LAMBDA_LOWER),
        ])

        upper = np.array([
            1.0,
            1.0 - 1e-8,
            np.log(self.HB_UPPER),
            np.log(self.LAMBDA_UPPER),
        ])

        x0 = np.clip(x0, lower, upper)

        def decode(x):
            theta_s = float(x[0])

            return {
                "theta_s": theta_s,

                "theta_r": float(
                    theta_s * x[1]
                ),

                "h_b": float(
                    np.clip(
                        np.exp(x[2]),
                        self.HB_LOWER,
                        self.HB_UPPER
                    )
                ),

                "lambda": float(
                    np.clip(
                        np.exp(x[3]),
                        self.LAMBDA_LOWER,
                        self.LAMBDA_UPPER
                    )
                ),
            }

        return x0, lower, upper, decode