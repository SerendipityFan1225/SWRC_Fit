"""SWRC 拟合引擎与评价指标测试。"""

import numpy as np
import pytest

from core.fitting import fit_model
from core.evaluation import calculate_metrics


def test_vg4_parameter_recovery():
    """验证已知 VG4 参数能否被正确反演。"""

    suction = np.concatenate([
        [0],
        np.logspace(-1, 5, 40)
    ])

    true_params = {
        "theta_s": 0.45,
        "theta_r": 0.05,
        "alpha": 0.01,
        "n": 2.0,
    }

    m = 1.0 - 1.0 / true_params["n"]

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
        ) ** m
    )

    result = fit_model(
        "vg4",
        suction,
        theta,
        n_starts=12,
        random_seed=42,
    )

    assert result.success

    for name, value in true_params.items():

        assert np.isclose(
            result.parameters[name],
            value,
            rtol=1e-4,
            atol=1e-6,
        )

    assert result.metrics["R2"] > 0.999999
    assert result.metrics["RMSE"] < 1e-6

    assert np.allclose(
        result.residuals,
        result.predicted - result.observed
    )


def test_evaluation_metrics():
    """检验模型评价指标计算。"""

    observed = [0.4, 0.3, 0.2]
    predicted = [0.35, 0.3, 0.25]

    metrics = calculate_metrics(
        observed,
        predicted,
        n_params=1,
    )

    assert np.isclose(
        metrics["SSE"], 0.005
    )

    assert np.isclose(
        metrics["R2"], 0.75
    )

    assert np.isclose(
        metrics["RMSE"],
        np.sqrt(0.005 / 3)
    )

    assert np.isclose(
        metrics["MAE"], 0.1 / 3
    )

    assert metrics["AICc"] is None


def test_insufficient_data():
    """验证数据量不足时能否正确报错。"""

    with pytest.raises(ValueError):

        fit_model(
            "vg4",
            [0, 10, 100, 1000],
            [0.45, 0.4, 0.3, 0.15],
        )