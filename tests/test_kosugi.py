"""Kosugi 对数正态孔径分布模型单元测试。"""

import math

import numpy as np
import pytest

from models import registry
from core.fitting import fit_model


model = registry.get("kosugi")

params = {
    "theta_s": 0.45,
    "theta_r": 0.05,
    "h_m": 100.0,
    "sigma": 1.5,
}


# 1. 饱和状态及高吸力极限测试
def test_water_content_limits():

    result = model.evaluate(
        [0, 1e12, 1e300], params
    )

    assert np.all(np.isfinite(result))

    assert np.isclose(result[0], 0.45)

    assert np.isclose(result[-1], 0.05)


# 2. 已知理论解测试
def test_known_solution():

    suction = [
        100.0 * np.exp(-1.5),
        100.0,
        100.0 * np.exp(1.5),
    ]

    result = model.evaluate(suction, params)

    expected = [
        0.3865378984,
        0.25,
        0.1134621016,
    ]

    assert np.allclose(result, expected)

    # 中值特征吸力处有效饱和度为0.5
    assert np.isclose(result[1], 0.25)


# 3. 单调性及含水率范围测试
def test_monotonicity():

    suction = np.logspace(-3, 8, 200)

    result = model.evaluate(suction, params)

    assert np.all(np.diff(result) <= 0)

    assert np.all(result >= params["theta_r"])

    assert np.all(result <= params["theta_s"])


# 4. 非法参数测试
def test_invalid_parameters():

    invalid_cases = [
        {"theta_s": 1.2},
        {"theta_r": 0.5},
        {"h_m": 0.0},
        {"h_m": -100.0},
        {"sigma": 0.0},
        {"sigma": -1.0},
    ]

    for changes in invalid_cases:

        invalid = params.copy()

        invalid.update(changes)

        with pytest.raises(ValueError):

            model.evaluate([10, 100], invalid)


# 5. 优化参数空间测试
def test_fit_space():

    suction = [0, 10, 100, 1000]

    theta = [0.45, 0.4, 0.3, 0.1]

    x0, lower, upper, decode = model.fit_space(
        suction, theta
    )

    assert len(x0) == 4

    assert np.all(x0 >= lower)

    assert np.all(x0 <= upper)

    decoded = decode(x0)

    model.validate_parameters(decoded)

    assert decoded["theta_r"] < decoded["theta_s"]

    assert decoded["h_m"] > 0

    assert decoded["sigma"] > 0


# 6. 模拟数据参数反演测试
def test_synthetic_fit():

    true_params = {
        "theta_s": 0.45,
        "theta_r": 0.05,
        "h_m": 100.0,
        "sigma": 1.5,
    }

    suction = np.r_[
        0,
        np.logspace(-2, 7, 80)
    ]

    # 使用独立数学公式生成模拟数据
    theta = np.array([
        0.45 if h == 0 else (
            0.05
            + 0.2 * math.erfc(
                math.log(h / 100.0)
                / (math.sqrt(2.0) * 1.5)
            )
        )
        for h in suction
    ])

    result = fit_model(
        "kosugi",
        suction,
        theta,
        n_starts=12,
        random_seed=42,
    )

    assert result.success

    assert result.metrics["n_params"] == 4

    assert result.metrics["R2"] > 0.999999

    assert result.metrics["RMSE"] < 1e-6

    for key, value in true_params.items():

        assert np.isclose(
            result.parameters[key],
            value,
            rtol=0.02,
            atol=1e-6,
        )