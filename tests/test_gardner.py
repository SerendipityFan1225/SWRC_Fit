"""Gardner 模型单元测试。"""

import numpy as np
import pytest

from models import registry
from core.fitting import fit_model


model = registry.get("gardner")

params = {
    "theta_s": 0.45,
    "theta_r": 0.05,
    "alpha": 0.01,
    "n": 2.0,
}


# 1. 饱和含水率测试
def test_saturated_water_content():
    result = model.evaluate([0], params)

    assert np.isclose(result[0], 0.45)


# 2. 已知理论解测试
def test_known_solution():
    suction = np.array([10, 100, 1000])

    expected = (
        0.05
        + 0.4 / (1 + (0.01 * suction) ** 2)
    )

    result = model.evaluate(suction, params)

    assert np.allclose(result, expected)

    # 特征吸力处有效饱和度等于0.5
    assert np.isclose(result[1], 0.25)


# 3. 单调性及数值稳定性测试
def test_monotonicity():
    suction = np.r_[
        0,
        np.logspace(-3, 8, 200),
        1e300
    ]

    result = model.evaluate(suction, params)

    assert np.all(np.isfinite(result))
    assert np.all(np.diff(result) <= 0)
    assert np.all(result >= params["theta_r"])
    assert np.all(result <= params["theta_s"])

    assert np.isclose(
        result[-1],
        params["theta_r"]
    )


# 4. 非法参数测试
def test_invalid_parameters():
    invalid_cases = [
        {"alpha": 0.0},
        {"alpha": -0.01},
        {"n": 0.0},
        {"n": -1.0},
        {"theta_r": 0.5},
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
    assert decoded["alpha"] > 0
    assert decoded["n"] > 0


# 6. 模拟数据参数反演测试
def test_synthetic_fit():
    true_params = {
        "theta_s": 0.45,
        "theta_r": 0.05,
        "alpha": 0.01,
        "n": 0.8,
    }

    suction = np.r_[
        0,
        np.logspace(-2, 7, 80)
    ]

    theta = (
        true_params["theta_r"]
        + (
            true_params["theta_s"]
            - true_params["theta_r"]
        )
        / (
            1.0
            + (
                true_params["alpha"] * suction
            ) ** true_params["n"]
        )
    )

    result = fit_model(
        "gardner",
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