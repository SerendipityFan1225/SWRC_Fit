import numpy as np
import pytest

from models import registry


model = registry.get("vg4")

params = {
    "theta_s": 0.45,
    "theta_r": 0.05,
    "alpha": 0.01,
    "n": 2.0,
}


def test_saturated_water_content():
    result = model.evaluate([0], params)

    assert np.isclose(result[0], 0.45)


def test_known_solution():
    result = model.evaluate([100], params)

    expected = 0.05 + 0.4 / np.sqrt(2)

    assert np.isclose(result[0], expected)


def test_monotonicity():
    suction = np.logspace(0, 6, 100)

    result = model.evaluate(suction, params)

    assert np.all(np.diff(result) <= 0)


def test_invalid_parameters():
    invalid = params.copy()
    invalid["n"] = 0.5

    with pytest.raises(ValueError):
        model.evaluate([100], invalid)