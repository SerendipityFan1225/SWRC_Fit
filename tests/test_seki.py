"""Seki 双峰对数正态模型测试。"""

import math
from itertools import product

import numpy as np
import pytest

from models import registry
from core.fitting import fit_model


model = registry.get("seki")

params = {
    "theta_s": 0.45,
    "theta_r": 0.05,
    "h_m1": 10.0,
    "sigma1": 1.5,
    "h_m2": 1000.0,
    "sigma2": 1.5,
    "w1": 0.4,
}


# 1. 含水率边界测试

def test_water_content_limits():

    theta = model.evaluate(
        [0.0, 1e20],
        params,
    )

    assert np.isclose(theta[0], 0.45)
    assert np.isclose(theta[1], 0.05)


# 2. 已知数值测试

def test_known_solution():

    suction = np.array([
        0, 10, 100, 1000, 10000, 1000000
    ], dtype=float)

    expected = np.array([
        0.45000000,
        0.36974323,
        0.28500920,
        0.17017118,
        0.06497272,
        0.05000049,
    ])

    result = model.evaluate(suction, params)

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-6,
        atol=1e-8,
    )


# 3. 单调性测试

def test_monotonicity():

    suction = np.r_[
        0.0,
        np.logspace(-4, 8, 500)
    ]

    theta = model.evaluate(suction, params)

    assert np.all(np.diff(theta) <= 1e-12)

    assert np.all(theta >= params["theta_r"])

    assert np.all(
        theta <= params["theta_s"] + 1e-12
    )


# 4. 单峰退化测试

def test_single_mode():

    suction = np.r_[
        0.0,
        np.logspace(-2, 7, 100)
    ]

    kosugi = registry.get("kosugi")

    for weight, component in [(1.0, 1), (0.0, 2)]:

        p = params.copy()
        p["w1"] = weight

        expected = kosugi.evaluate(
            suction,
            {
                "theta_s": p["theta_s"],
                "theta_r": p["theta_r"],
                "h_m": p[f"h_m{component}"],
                "sigma": p[f"sigma{component}"],
            },
        )

        np.testing.assert_allclose(
            model.evaluate(suction, p),
            expected,
            rtol=1e-10,
            atol=1e-12,
        )


# 5. 非法参数测试

def test_invalid_parameters():

    invalid_cases = [
        {"theta_s": 1.1},
        {"theta_r": 0.46},
        {"h_m1": 0.0},
        {"h_m1": 2000.0},
        {"sigma1": 0.0},
        {"sigma2": -1.0},
        {"w1": -0.1},
        {"w1": 1.1},
    ]

    for changes in invalid_cases:

        p = params.copy()
        p.update(changes)

        with pytest.raises(ValueError):

            model.evaluate(
                [0, 10, 100],
                p,
            )


# 6. 优化空间测试

def test_fit_space():

    suction = np.array([
        0, 10, 100, 1000
    ], dtype=float)

    theta = np.array([
        0.45, 0.40, 0.30, 0.10
    ])

    x0, lower, upper, decode = model.fit_space(
        suction,
        theta,
    )

    assert len(x0) == 7
    assert len(lower) == 7
    assert len(upper) == 7

    assert np.all(lower < upper)
    assert np.all(x0 >= lower)
    assert np.all(x0 <= upper)

    p = decode(x0)

    model.validate_parameters(p)

    assert p["theta_r"] < p["theta_s"]

    assert p["h_m1"] <= p["h_m2"]

    assert p["sigma1"] > 0
    assert p["sigma2"] > 0

    assert 0 <= p["w1"] <= 1


# 7. 优化空间边界组合测试

def test_fit_space_boundaries():

    x0, lower, upper, decode = model.fit_space(
        [0, 10, 100, 1000],
        [0.45, 0.40, 0.30, 0.10],
    )

    # 检查全部 2**7 = 128 种边界组合

    for choices in product(
        [False, True],
        repeat=7,
    ):

        x = np.where(
            choices,
            upper,
            lower,
        )

        p = decode(x)

        model.validate_parameters(p)

        assert p["theta_r"] < p["theta_s"]
        assert p["h_m1"] <= p["h_m2"]

        result = model.evaluate(
            [0, 10, 1000, 1e6],
            p,
        )

        assert np.all(np.isfinite(result))


# 8. 人工模拟数据拟合测试

def test_synthetic_fit():

    true_params = {
        "theta_s": 0.45,
        "theta_r": 0.05,
        "h_m1": 10.0,
        "sigma1": 1.1,
        "h_m2": 1000.0,
        "sigma2": 1.6,
        "w1": 0.4,
    }

    suction = np.r_[
        0.0,
        np.logspace(-2, 7, 100)
    ]

    # 使用独立数学公式生成模拟数据

    def component(h, h_m, sigma):

        if h == 0:
            return 1.0

        return 0.5 * math.erfc(
            math.log(h / h_m)
            / (math.sqrt(2.0) * sigma)
        )

    theta = np.array([
        0.05 + 0.4 * (
            0.4 * component(h, 10.0, 1.1)
            + 0.6 * component(h, 1000.0, 1.6)
        )
        for h in suction
    ])

    result = fit_model(
        "seki",
        suction,
        theta,
        n_starts=12,
        random_seed=42,
    )

    assert result.success

    assert result.metrics["n_params"] == 7

    assert result.metrics["R2"] > 0.999999

    assert result.metrics["RMSE"] < 1e-6

    for key, value in true_params.items():

        assert np.isclose(
            result.parameters[key],
            value,
            rtol=0.02,
            atol=1e-6,
        )