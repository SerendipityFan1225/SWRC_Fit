"""Brooks-Corey 模型单元测试。"""

import numpy as np
import pytest

from models import registry
from core.fitting import fit_model


model = registry.get("bc")

params = {
    "theta_s": 0.45,
    "theta_r": 0.05,
    "h_b": 20.0,
    "lambda": 0.5,
}


# 1. 饱和区测试
def test_saturated_region():
    result = model.evaluate(
        [0, 1, 10, 20], params
    )

    assert np.allclose(result, 0.45)


# 2. 已知理论解测试
def test_known_solution():
    result = model.evaluate([40], params)

    expected = 0.05 + 0.4 * (20 / 40) ** 0.5

    assert np.isclose(result[0], expected)


# 3. 单调性及含水率范围测试
def test_monotonicity():
    suction = np.logspace(-2, 8, 200)

    result = model.evaluate(suction, params)

    assert np.all(np.diff(result) <= 0)
    assert np.all(result >= params["theta_r"])
    assert np.all(result <= params["theta_s"])


# 4. 非法参数测试
def test_invalid_parameters():
    invalid_cases = [
        {"h_b": 0.0},
        {"lambda": 0.0},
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
    assert decoded["h_b"] > 0
    assert decoded["lambda"] > 0


# 6. 模拟数据参数反演测试
def test_synthetic_fit():
    true_params = {
        "theta_s": 0.45,
        "theta_r": 0.05,
        "h_b": 20.0,
        "lambda": 0.5,
    }

    suction = np.r_[
        0,
        np.logspace(-1, 6, 80)
    ]

    theta = np.full(suction.shape, 0.45)

    mask = suction > 20.0

    theta[mask] = (
        0.05
        + 0.4 * (20.0 / suction[mask]) ** 0.5
    )

    result = fit_model(
        "bc",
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