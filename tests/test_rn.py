"""Rossi-Nimmo 模型自动化测试。"""

from itertools import product

import numpy as np
import pytest

from models import registry
from core.fitting import fit_model


model = registry.get("rn")

params = {
    "theta_s": 0.45,
    "h_0": 20.0,
    "lambda": 0.5,
}


def test_water_content_limits():
    """测试饱和状态与烘干状态。"""

    result = model.evaluate(
        [0.0, 1e6],
        params,
    )

    assert np.isclose(result[0], 0.45)
    assert np.isclose(result[1], 0.0)


def test_known_solution():
    """测试已知数学解析解。"""

    suction = np.array([
        0.0,
        10.0,
        31.25,
        100.0,
        1000.0,
        10000.0,
        100000.0,
        500000.0,
        1000000.0,
    ])

    h_j = 1e6 * np.exp(-2.0)

    coefficient = (
        0.5 * (20.0 / h_j) ** 0.5
    )

    expected = np.array([
        0.45,
        0.440784,
        0.36,
        0.45 * (20.0 / 100.0) ** 0.5,
        0.45 * (20.0 / 1000.0) ** 0.5,
        0.45 * (20.0 / 10000.0) ** 0.5,
        0.45 * (20.0 / 100000.0) ** 0.5,
        0.45 * coefficient * np.log(2.0),
        0.0,
    ])

    result = model.evaluate(
        suction,
        params,
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-7,
        atol=1e-10,
    )


def test_monotonicity():
    """测试含水率变化的单调性。"""

    suction = np.r_[
        0.0,
        np.logspace(-4, 6, 500),
    ]

    result = model.evaluate(
        suction,
        params,
    )

    assert np.all(np.isfinite(result))
    assert np.all(np.diff(result) <= 1e-12)
    assert np.all(result >= 0.0)
    assert np.all(result <= 0.45)


def test_junction_continuity():
    """测试两个连接点处的函数连续性。"""

    h_i, h_j = model.junctions(params)

    assert np.isclose(h_i, 31.25)

    assert np.isclose(
        h_j,
        1e6 * np.exp(-2.0),
    )

    assert 0 < h_i < h_j < 1e6

    for h in (h_i, h_j):

        result = model.evaluate(
            [
                h * (1.0 - 1e-8),
                h,
                h * (1.0 + 1e-8),
            ],
            params,
        )

        assert np.isclose(
            result[0],
            result[1],
            rtol=1e-7,
            atol=1e-10,
        )

        assert np.isclose(
            result[1],
            result[2],
            rtol=1e-7,
            atol=1e-10,
        )


def test_derivative_continuity():
    """测试两个连接点处的一阶导数连续性。"""

    h_i, h_j = model.junctions(params)

    for h in (h_i, h_j):

        dh = h * 1e-5

        values = model.evaluate(
            [h - dh, h, h + dh],
            params,
        )

        derivative_left = (
            values[1] - values[0]
        ) / dh

        derivative_right = (
            values[2] - values[1]
        ) / dh

        expected = (
            -params["lambda"]
            * values[1]
            / h
        )

        assert np.isclose(
            derivative_left,
            derivative_right,
            rtol=5e-5,
            atol=1e-13,
        )

        assert np.isclose(
            derivative_left,
            expected,
            rtol=5e-5,
            atol=1e-13,
        )

        assert np.isclose(
            derivative_right,
            expected,
            rtol=5e-5,
            atol=1e-13,
        )


def test_invalid_parameters():
    """测试非法参数、非法连接点及非法吸力。"""

    invalid = params.copy()
    invalid["theta_s"] = 1.2

    with pytest.raises(ValueError):
        model.evaluate([100.0], invalid)

    invalid = params.copy()
    invalid["h_0"] = -10.0

    with pytest.raises(ValueError):
        model.evaluate([100.0], invalid)

    invalid = params.copy()
    invalid["lambda"] = 0.0

    with pytest.raises(ValueError):
        model.evaluate([100.0], invalid)

    # 测试两个连接点顺序错误
    invalid = {
        "theta_s": 0.45,
        "h_0": 100000.0,
        "lambda": 0.05,
    }

    with pytest.raises(ValueError):
        model.evaluate([100.0], invalid)

    # 测试负吸力
    with pytest.raises(ValueError):
        model.evaluate([-10.0], params)

    # 测试超出烘干吸力上限
    with pytest.raises(ValueError):
        model.evaluate([1e7], params)


def test_fit_space():
    """测试优化空间及参数边界。"""

    suction = np.array([
        0.0,
        10.0,
        100.0,
        1000.0,
    ])

    theta = np.array([
        0.45,
        0.40,
        0.30,
        0.10,
    ])

    x0, lower, upper, decode = model.fit_space(
        suction,
        theta,
    )

    assert len(x0) == 3
    assert len(lower) == 3
    assert len(upper) == 3

    assert np.all(x0 >= lower)
    assert np.all(x0 <= upper)

    decoded = decode(x0)

    model.validate_parameters(decoded)

    h_i, h_j = model.junctions(decoded)

    assert 0 < h_i < h_j < 1e6

    # 检验优化空间的全部八个角点
    for choice in product((0, 1), repeat=3):

        x = np.where(
            choice,
            upper,
            lower,
        )

        decoded = decode(x)

        model.validate_parameters(decoded)

        h_i, h_j = model.junctions(decoded)

        assert 0 < h_i < h_j < 1e6


def test_synthetic_fit():
    """使用独立理论数据检验参数反演精度。"""

    true_params = {
        "theta_s": 0.45,
        "h_0": 20.0,
        "lambda": 0.5,
    }

    suction = np.r_[
        0.0,
        np.logspace(-1, 6, 90),
    ]

    # 独立计算理论连接点
    h_i = 31.25
    h_j = 1e6 * np.exp(-2.0)

    coefficient = (
        0.5 * (20.0 / h_j) ** 0.5
    )

    # 独立数学公式生成模拟试验数据
    theta = np.empty_like(suction)

    mask1 = suction <= h_i

    theta[mask1] = 0.45 * (
        1.0
        - 0.2 * (suction[mask1] / h_i) ** 2
    )

    mask2 = (
        (suction > h_i)
        & (suction <= h_j)
    )

    theta[mask2] = (
        0.45
        * (20.0 / suction[mask2]) ** 0.5
    )

    mask3 = suction > h_j

    theta[mask3] = (
        0.45
        * coefficient
        * np.log(1e6 / suction[mask3])
    )

    # 执行多起点非线性拟合
    result = fit_model(
        "rn",
        suction,
        theta,
        n_starts=12,
        random_seed=42,
    )

    assert result.success

    assert result.metrics["n_params"] == 3
    assert result.metrics["R2"] > 0.999999
    assert result.metrics["RMSE"] < 1e-6

    for key, value in true_params.items():

        assert np.isclose(
            result.parameters[key],
            value,
            rtol=0.02,
            atol=1e-6,
        )