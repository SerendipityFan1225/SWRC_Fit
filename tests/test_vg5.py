"""VG5 模型的单元测试。"""

import numpy as np
import pytest

from models import registry
from core.fitting import fit_model


model = registry.get("vg5")

params = {
    "theta_s": 0.45,
    "theta_r": 0.05,
    "alpha": 0.01,
    "n": 2.0,
    "m": 0.3,
}


# 1. 饱和状态及已知解测试
def test_known_solution():
    result = model.evaluate([0, 100], params)

    expected = [
        0.45,
        0.05 + 0.4 / (2.0 ** 0.3),
    ]

    np.testing.assert_allclose(
        result, expected
    )


# 2. 单调性测试
def test_monotonicity():
    suction = np.logspace(-2, 8, 200)

    result = model.evaluate(suction, params)

    assert np.all(np.diff(result) <= 0)

    assert np.all(result >= params["theta_r"])

    assert np.all(result <= params["theta_s"])


# 3. 非法参数测试
def test_invalid_m():
    for m in [0.0, -0.5, 101.0]:
        invalid = params.copy()

        invalid["m"] = m

        with pytest.raises(ValueError):
            model.evaluate([100], invalid)


# 4. VG5 退化为 VG4 的验证
def test_vg4_equivalence():
    vg4 = registry.get("vg4")

    suction = np.r_[0, np.logspace(-2, 6, 100)]

    p4 = {
        "theta_s": 0.45,
        "theta_r": 0.05,
        "alpha": 0.01,
        "n": 2.0,
    }

    p5 = p4.copy()

    p5["m"] = 1.0 - 1.0 / p4["n"]

    result4 = vg4.evaluate(suction, p4)

    result5 = model.evaluate(suction, p5)

    np.testing.assert_allclose(
        result4,
        result5,
        rtol=1e-10,
        atol=1e-12,
    )


# 5. 独立优化空间测试
def test_fit_space():
    suction = [0, 10, 100, 1000]

    theta = [0.45, 0.4, 0.3, 0.1]

    x0, lower, upper, decode = (
        model.fit_space(suction, theta)
    )

    assert len(x0) == 5

    assert np.all(x0 >= lower)

    assert np.all(x0 <= upper)

    p1 = decode(x0)

    x1 = x0.copy()

    x1[4] = np.log(0.7)

    p2 = decode(x1)

    assert np.isclose(p2["m"], 0.7)

    # 改变 m 不应同时改变其他四个参数
    for key in ["theta_s", "theta_r", "alpha", "n"]:
        assert np.isclose(p1[key], p2[key])


# 6. 参数反演测试
def test_synthetic_fit():

    suction = np.r_[
        0,
        np.logspace(-2, 6, 60)
    ]

    true_params = {
        "theta_s": 0.45,
        "theta_r": 0.05,
        "alpha": 0.012,
        "n": 2.4,
        "m": 0.35,
    }

    # 直接根据数学公式生成模拟数据
    theta = 0.05 + 0.4 / (
        1 + (0.012 * suction) ** 2.4
    ) ** 0.35

    result = fit_model(
        "vg5",
        suction,
        theta,
        n_starts=12,
        random_seed=42,
    )

    assert result.success

    assert result.metrics["n_params"] == 5

    assert result.metrics["R2"] > 0.999999

    assert result.metrics["RMSE"] < 1e-6

    for key, value in true_params.items():
        assert np.isclose(
            result.parameters[key],
            value,
            rtol=0.02,
            atol=1e-6,
        )