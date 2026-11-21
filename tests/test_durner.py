"""Durner 双峰 VG 模型自动化测试。"""

from itertools import product

import numpy as np
import pytest

from models import registry
from core.fitting import fit_model


model = registry.get("durner")

params = {
    "theta_s": 0.45,
    "theta_r": 0.05,
    "alpha1": 0.1,
    "n1": 2.0,
    "alpha2": 0.001,
    "n2": 2.0,
    "w1": 0.4,
}


def test_water_content_limits():
    """测试饱和含水率与残余含水率极限。"""

    result = model.evaluate(
        [0.0, 1e20],
        params,
    )

    assert np.isclose(result[0], 0.45)
    assert np.isclose(result[1], 0.05)


def test_known_solution():
    """使用独立数学公式验证双峰计算。"""

    suction = np.array([
        0.0,
        10.0,
        100.0,
        1000.0,
        10000.0,
        1000000.0,
    ])

    se1 = (
        1.0 + (0.1 * suction) ** 2.0
    ) ** (-0.5)

    se2 = (
        1.0 + (0.001 * suction) ** 2.0
    ) ** (-0.5)

    expected = (
        0.05
        + 0.4 * (
            0.4 * se1
            + 0.6 * se2
        )
    )

    result = model.evaluate(
        suction,
        params,
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


def test_monotonicity():
    """测试含水率单调性及数值稳定性。"""

    suction = np.r_[
        0.0,
        np.logspace(-6, 12, 500),
    ]

    result = model.evaluate(
        suction,
        params,
    )

    assert np.all(np.isfinite(result))
    assert np.all(np.diff(result) <= 1e-12)

    assert np.all(result >= 0.05 - 1e-12)
    assert np.all(result <= 0.45 + 1e-12)


def test_single_mode_weights():
    """测试权重为 0 或 1 时退化为单峰 VG。"""

    vg4 = registry.get("vg4")

    suction = np.r_[
        0.0,
        np.logspace(-2, 7, 100),
    ]

    # 第一子曲线权重为 1
    p = params.copy()
    p["w1"] = 1.0

    result = model.evaluate(
        suction,
        p,
    )

    expected = vg4.evaluate(
        suction,
        {
            "theta_s": p["theta_s"],
            "theta_r": p["theta_r"],
            "alpha": p["alpha1"],
            "n": p["n1"],
        },
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-10,
        atol=1e-12,
    )

    # 第一子曲线权重为 0
    p["w1"] = 0.0

    result = model.evaluate(
        suction,
        p,
    )

    expected = vg4.evaluate(
        suction,
        {
            "theta_s": p["theta_s"],
            "theta_r": p["theta_r"],
            "alpha": p["alpha2"],
            "n": p["n2"],
        },
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-10,
        atol=1e-12,
    )


def test_identical_components():
    """两个子曲线完全相同时退化为单峰 VG。"""

    vg4 = registry.get("vg4")

    suction = np.r_[
        0.0,
        np.logspace(-2, 7, 100),
    ]

    p = params.copy()

    p["alpha2"] = p["alpha1"]
    p["n2"] = p["n1"]

    expected = vg4.evaluate(
        suction,
        {
            "theta_s": p["theta_s"],
            "theta_r": p["theta_r"],
            "alpha": p["alpha1"],
            "n": p["n1"],
        },
    )

    for weight in (
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
    ):

        p["w1"] = weight

        result = model.evaluate(
            suction,
            p,
        )

        np.testing.assert_allclose(
            result,
            expected,
            rtol=1e-10,
            atol=1e-12,
        )


def test_invalid_parameters():
    """测试非法参数及物理约束。"""

    invalid_cases = [
        {"theta_s": 1.2},
        {"theta_r": 0.50},
        {"theta_r": -0.1},
        {"alpha1": 0.0},
        {"alpha2": -0.01},
        {"n1": 0.5},
        {"n2": 1.0},
        {"w1": -0.1},
        {"w1": 1.1},

        # 第一和第二子曲线顺序错误
        {
            "alpha1": 0.001,
            "alpha2": 0.1,
        },
    ]

    for changes in invalid_cases:

        invalid = params.copy()
        invalid.update(changes)

        with pytest.raises(ValueError):

            model.evaluate(
                [100.0],
                invalid,
            )

    # 不允许负吸力
    with pytest.raises(ValueError):

        model.evaluate(
            [-100.0],
            params,
        )


def test_fit_space():
    """测试七维优化空间及耦合约束。"""

    suction = np.array([
        0.0,
        10.0,
        100.0,
        1000.0,
    ])

    theta = np.array([
        0.45,
        0.4,
        0.3,
        0.1,
    ])

    x0, lower, upper, decode = model.fit_space(
        suction,
        theta,
    )

    assert len(x0) == 7
    assert len(lower) == 7
    assert len(upper) == 7

    assert np.all(x0 >= lower)
    assert np.all(x0 <= upper)

    decoded = decode(x0)

    model.validate_parameters(decoded)

    # 检查七维优化空间的全部 128 个角点
    for choice in product(
        (0, 1),
        repeat=7,
    ):

        x = np.where(
            choice,
            upper,
            lower,
        )

        decoded = decode(x)

        model.validate_parameters(decoded)

        assert (
            0 <= decoded["theta_r"]
            < decoded["theta_s"]
            <= 1
        )

        assert (
            decoded["alpha1"]
            >= decoded["alpha2"]
            > 0
        )

        assert decoded["n1"] > 1
        assert decoded["n2"] > 1

        assert 0 <= decoded["w1"] <= 1

        result = model.evaluate(
            [0.0, 1.0, 1e6],
            decoded,
        )

        assert np.all(np.isfinite(result))


def test_synthetic_fit():
    """验证七参数双峰模型的参数反演精度。"""

    true_params = {
        "theta_s": 0.45,
        "theta_r": 0.05,
        "alpha1": 0.1,
        "n1": 2.2,
        "alpha2": 0.001,
        "n2": 1.8,
        "w1": 0.4,
    }

    suction = np.r_[
        0.0,
        np.logspace(-2, 7, 100),
    ]

    # 独立数学公式生成理论数据
    m1 = 1.0 - 1.0 / 2.2
    m2 = 1.0 - 1.0 / 1.8

    se1 = (
        1.0 + (0.1 * suction) ** 2.2
    ) ** (-m1)

    se2 = (
        1.0 + (0.001 * suction) ** 1.8
    ) ** (-m2)

    theta = (
        0.05
        + 0.4 * (
            0.4 * se1
            + 0.6 * se2
        )
    )

    # 使用统一拟合引擎
    result = fit_model(
        "durner",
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