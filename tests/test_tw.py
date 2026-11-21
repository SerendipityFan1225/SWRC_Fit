"""Tyler-Wheatcraft 三维分形模型单元测试。"""

import numpy as np
import pytest

from models import registry
from core.fitting import fit_model


model = registry.get("tw")

params = {
    "theta_s": 0.45,
    "h_b": 20.0,
    "D": 2.5,
}


# 1. 饱和区测试
def test_saturated_region():

    result = model.evaluate(
        [0, 1, 10, 20], params
    )

    assert np.allclose(result, 0.45)


# 2. 已知理论解及单调性测试
def test_known_solution():

    suction = np.logspace(-2, 8, 200)

    expected = np.full(suction.shape, 0.45)

    mask = suction > 20.0

    expected[mask] = (
        0.45 * (20.0 / suction[mask]) ** 0.5
    )

    result = model.evaluate(suction, params)

    assert np.allclose(result, expected)

    assert np.all(np.diff(result) <= 0)

    assert np.all(result >= 0)

    assert np.all(result <= 0.45)


# 3. 与Brooks-Corey模型的等价性测试
def test_bc_equivalence():

    suction = np.r_[
        0,
        np.logspace(-2, 8, 200)
    ]

    bc_model = registry.get("bc")

    bc_params = {
        "theta_s": params["theta_s"],
        "theta_r": 0.0,
        "h_b": params["h_b"],
        "lambda": 3.0 - params["D"],
    }

    tw_result = model.evaluate(
        suction, params
    )

    bc_result = bc_model.evaluate(
        suction, bc_params
    )

    assert np.allclose(
        tw_result, bc_result
    )


# 4. 非法参数测试
def test_invalid_parameters():

    invalid_cases = [
        {"theta_s": 1.2},
        {"h_b": 0.0},
        {"h_b": -20.0},
        {"D": 0.0},
        {"D": -1.0},
        {"D": 3.0},
        {"D": 3.5},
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

    assert len(x0) == 3

    assert np.all(x0 >= lower)

    assert np.all(x0 <= upper)

    decoded = decode(x0)

    model.validate_parameters(decoded)

    assert decoded["theta_s"] > 0

    assert decoded["h_b"] > 0

    assert 0 < decoded["D"] < 3


# 6. 模拟数据参数反演测试
def test_synthetic_fit():

    true_params = {
        "theta_s": 0.45,
        "h_b": 20.0,
        "D": 2.5,
    }

    suction = np.r_[
        0,
        np.logspace(-2, 7, 80)
    ]

    # 独立数学公式生成模拟数据
    theta = np.full(suction.shape, 0.45)

    mask = suction > 20.0

    theta[mask] = (
        0.45
        * (20.0 / suction[mask])
        ** (3.0 - 2.5)
    )

    result = fit_model(
        "tw",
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