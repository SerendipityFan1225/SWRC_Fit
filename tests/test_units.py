"""单位转换模块自动化测试。"""

import numpy as np
import pytest

from core.units import (
    suction_to_kpa,
    porosity_from_density,
    water_content_to_theta,
)


# 1. 吸力单位转换测试

def test_suction_units():

    factors = {
        "Pa": 0.001,
        "hPa": 0.1,
        "kPa": 1.0,
        "MPa": 1000.0,
        "bar": 100.0,
        "mbar": 0.1,
        "mmH2O": 0.00980665,
        "cmH2O": 0.0980665,
        "mH2O": 9.80665,
    }

    for unit, factor in factors.items():

        result = suction_to_kpa(
            [0, 1, 10],
            unit,
        )

        np.testing.assert_allclose(
            result,
            [0, factor, 10 * factor],
        )


# 2. 非法吸力数据测试

def test_invalid_suction():

    for values in (
        [-1, 10],
        [np.nan, 10],
        [np.inf, 10],
        [],
        [[1, 2], [3, 4]],
    ):

        with pytest.raises(ValueError):

            suction_to_kpa(values, "kPa")

    with pytest.raises(ValueError):

        suction_to_kpa([1, 10], "unknown")


# 3. 体积含水率转换测试

def test_volumetric_content():

    result1 = water_content_to_theta(
        [0.1, 0.2, 0.3],
        "volumetric_fraction",
    )

    result2 = water_content_to_theta(
        [10, 20, 30],
        "volumetric_percent",
    )

    np.testing.assert_allclose(
        result1,
        result2,
    )

    np.testing.assert_allclose(
        result1,
        [0.1, 0.2, 0.3],
    )


# 4. 质量含水率转换测试

def test_gravimetric_content():

    result1 = water_content_to_theta(
        [0.10, 0.20, 0.24],
        "gravimetric_fraction",
        dry_density=1.5,
    )

    result2 = water_content_to_theta(
        [10, 20, 24],
        "gravimetric_percent",
        dry_density=1.5,
    )

    np.testing.assert_allclose(
        result1,
        result2,
    )

    np.testing.assert_allclose(
        result1,
        [0.15, 0.30, 0.36],
    )


# 5. 孔隙率及饱和度转换测试

def test_saturation():

    n = porosity_from_density(
        1.5,
        2.7,
    )

    assert np.isclose(
        n,
        1.0 - 1.5 / 2.7,
    )

    result1 = water_content_to_theta(
        [0, 0.5, 1.0],
        "saturation_fraction",
        dry_density=1.5,
        particle_density=2.7,
    )

    result2 = water_content_to_theta(
        [0, 50, 100],
        "saturation_percent",
        dry_density=1.5,
        particle_density=2.7,
    )

    np.testing.assert_allclose(
        result1,
        result2,
    )

    np.testing.assert_allclose(
        result1,
        [0, 0.5 * n, n],
    )


# 6. 非法含水率测试

def test_invalid_water_content():

    for values in (
        [-0.1],
        [1.1],
        [np.nan],
        [np.inf],
    ):

        with pytest.raises(ValueError):

            water_content_to_theta(
                values,
                "volumetric_fraction",
            )

    with pytest.raises(ValueError):

        water_content_to_theta(
            [110],
            "saturation_percent",
            dry_density=1.5,
            particle_density=2.7,
        )


# 7. 非法密度测试

def test_invalid_density():

    for density in (
        None,
        0,
        -1,
        np.inf,
        np.nan,
    ):

        with pytest.raises(ValueError):

            water_content_to_theta(
                [20],
                "gravimetric_percent",
                dry_density=density,
            )

    with pytest.raises(ValueError):

        porosity_from_density(
            2.8,
            2.7,
        )

    with pytest.raises(ValueError):

        water_content_to_theta(
            [20],
            "gravimetric_percent",
            dry_density=1.5,
            water_density=0,
        )


# 8. 未知含水率类型测试

def test_unknown_water_content_type():

    with pytest.raises(ValueError):

        water_content_to_theta(
            [10, 20],
            "unknown",
        )