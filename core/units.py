"""SWRC Fit 单位转换模块。

内部标准单位：
    吸力：kPa
    体积含水率：m³/m³
    密度：g/cm³
"""

import numpy as np


# 各吸力单位转换为 kPa 的系数

SUCTION_FACTORS = {
    "pa": 0.001,
    "hpa": 0.1,
    "kpa": 1.0,
    "mpa": 1000.0,
    "bar": 100.0,
    "mbar": 0.1,
    "mmh2o": 0.00980665,
    "cmh2o": 0.0980665,
    "mh2o": 9.80665,
}


def _as_array(values):
    """转换为一维浮点数组并检查有效性。"""

    try:

        values = np.atleast_1d(
            np.asarray(values, dtype=float)
        )

    except (ValueError, TypeError) as exc:

        raise ValueError(
            "输入数据必须为数值。"
        ) from exc

    if values.ndim != 1:
        raise ValueError("输入数据必须为一维数组。")

    if values.size == 0:
        raise ValueError("输入数据不能为空。")

    if not np.all(np.isfinite(values)):
        raise ValueError("输入数据包含无效数值。")

    return values


def _positive_density(value, name):
    """检查密度参数。"""

    if value is None:
        raise ValueError(f"必须提供{name}。")

    try:

        value = float(value)

    except (ValueError, TypeError) as exc:

        raise ValueError(
            f"{name}必须为数值。"
        ) from exc

    if not np.isfinite(value) or value <= 0:

        raise ValueError(
            f"{name}必须为有限正数。"
        )

    return value


def suction_to_kpa(values, unit):
    """将非负吸力数值转换为 kPa。"""

    values = _as_array(values)

    unit = str(unit).strip().lower()

    if unit not in SUCTION_FACTORS:

        raise ValueError(
            f"不支持的吸力单位：{unit}"
        )

    if np.any(values < 0):

        raise ValueError(
            "吸力必须为非负数。"
        )

    with np.errstate(over="ignore"):

        result = (
            values * SUCTION_FACTORS[unit]
        )

    if not np.all(np.isfinite(result)):

        raise ValueError(
            "吸力转换结果超出数值范围。"
        )

    return result


def porosity_from_density(
    dry_density,
    particle_density,
):
    """根据干密度与土粒密度计算孔隙率。"""

    rho_d = _positive_density(
        dry_density,
        "干密度",
    )

    rho_s = _positive_density(
        particle_density,
        "土粒密度",
    )

    if rho_d >= rho_s:

        raise ValueError(
            "干密度必须小于土粒密度。"
        )

    return 1.0 - rho_d / rho_s


def water_content_to_theta(
    values,
    kind,
    dry_density=None,
    particle_density=None,
    water_density=1.0,
):
    """
    将不同含水状态变量转换为体积含水率。

    支持类型：
        volumetric_fraction：体积含水率小数
        volumetric_percent：体积含水率百分数
        gravimetric_fraction：质量含水率小数
        gravimetric_percent：质量含水率百分数
        saturation_fraction：饱和度小数
        saturation_percent：饱和度百分数

    所有密度单位均为 g/cm³。
    """

    values = _as_array(values)

    kind = str(kind).strip().lower()

    if np.any(values < 0):

        raise ValueError(
            "含水率或饱和度不能为负数。"
        )

    # 1. 体积含水率

    if kind == "volumetric_fraction":

        theta = values.copy()

    elif kind == "volumetric_percent":

        theta = values / 100.0

    # 2. 质量含水率

    elif kind in (
        "gravimetric_fraction",
        "gravimetric_percent",
    ):

        rho_d = _positive_density(
            dry_density,
            "干密度",
        )

        rho_w = _positive_density(
            water_density,
            "水密度",
        )

        if kind == "gravimetric_percent":

            w = values / 100.0

        else:

            w = values.copy()

        with np.errstate(
            over="ignore",
            invalid="ignore",
        ):

            theta = w * rho_d / rho_w

    # 3. 饱和度

    elif kind in (
        "saturation_fraction",
        "saturation_percent",
    ):

        porosity = porosity_from_density(
            dry_density,
            particle_density,
        )

        if kind == "saturation_percent":

            sr = values / 100.0

        else:

            sr = values.copy()

        if np.any(sr > 1.0):

            raise ValueError(
                "饱和度必须位于 0～1 之间。"
            )

        theta = sr * porosity

    else:

        raise ValueError(
            f"不支持的含水率类型：{kind}"
        )

    # 4. 检查转换结果

    if not np.all(np.isfinite(theta)):

        raise ValueError(
            "体积含水率转换结果包含无效数值。"
        )

    if np.any(theta > 1.0 + 1e-12):

        raise ValueError(
            "转换后的体积含水率不能大于 1。"
        )

    return np.clip(theta, 0.0, 1.0)