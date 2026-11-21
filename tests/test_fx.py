"""Fredlund-Xing 高吸力修正模型单元测试。"""

import numpy as np
import pytest

from models import registry
from core.fitting import fit_model


model = registry.get("fx")

params = {
    "theta_s": 0.45,
    "a": 100.0,
    "n": 2.0,
    "m": 1.0,
}


# 1. 饱和及干燥端边界测试
def test_water_content_limits():

    result = model.evaluate(
        [0, 1e3, 1e5, 1e6], params
    )

    assert np.all(np.isfinite(result))

    assert np.isclose(result[0], 0.45)

    assert np.isclose(result[-1], 0.0)

    assert np.all(result >= 0.0)


# 2. 高吸力修正函数测试
def test_correction_function():

    suction = np.array([
        0, 1000, 10000, 100000, 1000000
    ])

    expected = (
        1.0
        - np.log(1.0 + suction / 3000.0)
        / np.log(1.0 + 1e6 / 3000.0)
    )

    result = model.correction(suction)

    assert np.allclose(result, expected)

    assert np.isclose(result[0], 1.0)

    assert np.isclose(result[-1], 0.0)

    assert np.all(np.diff(result) <= 0)


# 3. 已知理论解及单调性测试
def test_known_solution():

    suction = np.logspace(-2, 6, 200)

    c = (
        1.0
        - np.log(1.0 + suction / 3000.0)
        / np.log(1.0 + 1e6 / 3000.0)
    )

    expected = (
        0.45 * c
        / np.log(np.e + (suction / 100.0) ** 2)
    )

    result = model.evaluate(suction, params)

    assert np.allclose(result, expected)

    assert np.all(np.diff(result) <= 0)

    assert np.all(result >= 0.0)

    assert np.all(result <= 0.45)


# 4. 非法参数及吸力范围测试
def test_invalid_parameters():

    invalid_cases = [
        {"theta_s": 1.2},
        {"a": 0.0},
        {"a": -100.0},
        {"n": 0.0},
        {"m": 0.0},
    ]

    for changes in invalid_cases:

        invalid = params.copy()

        invalid.update(changes)

        with pytest.raises(ValueError):

            model.evaluate([10, 100], invalid)

    # 负吸力
    with pytest.raises(ValueError):

        model.evaluate([-10], params)

    # 超过模型适用吸力上限
    with pytest.raises(ValueError):

        model.evaluate([1e7], params)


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

    assert decoded["theta_s"] > 0
    assert decoded["a"] > 0
    assert decoded["n"] > 0
    assert decoded["m"] > 0


# 6. 模拟数据参数反演测试
def test_synthetic_fit():

    true_params = {
        "theta_s": 0.45,
        "a": 100.0,
        "n": 2.0,
        "m": 1.2,
    }

    suction = np.r_[
        0,
        np.logspace(-2, 5, 80)
    ]

    # 独立数学公式生成模拟数据
    c = (
        1.0
        - np.log(1.0 + suction / 3000.0)
        / np.log(1.0 + 1e6 / 3000.0)
    )

    theta = (
        true_params["theta_s"]
        * c
        / (
            np.log(
                np.e
                + (suction / true_params["a"])
                ** true_params["n"]
            )
            ** true_params["m"]
        )
    )

    result = fit_model(
        "fx",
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