"""Tests for DE and DE-TRF global/local optimization."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from core.comparison import compare_models
from core.fitting import fit_model
from core.optimizers import normalize_optimizer_name
from core.project import load_project, save_project


def vg4_data():
    suction = np.r_[0.0, np.logspace(-1, 5, 35)]
    params = {"theta_s": 0.45, "theta_r": 0.05, "alpha": 0.01, "n": 2.0}
    m = 1.0 - 1.0 / params["n"]
    theta = params["theta_r"] + (params["theta_s"] - params["theta_r"]) / (
        1.0 + (params["alpha"] * suction) ** params["n"]
    ) ** m
    return suction, theta, params


def test_optimizer_aliases():
    assert normalize_optimizer_name("TRF") == "multi_start_trf"
    assert normalize_optimizer_name("DE-TRF") == "de_trf"
    assert normalize_optimizer_name("Differential Evolution") == "de"


def test_de_trf_recovers_vg4_parameters():
    suction, theta, true_params = vg4_data()
    result = fit_model(
        "vg4", suction, theta,
        optimizer="de_trf", random_seed=42,
        de_options={"popsize": 8, "maxiter": 100},
        trf_options={"max_nfev": 3000},
    )
    assert result.success
    assert result.algorithm == "DE + TRF"
    assert result.de_nfev > 0
    assert result.trf_nfev > 0
    assert result.metrics["SSE"] < 1e-12
    for name, expected in true_params.items():
        assert np.isclose(result.parameters[name], expected, rtol=1e-5, atol=1e-7)


def test_de_trf_respects_fixed_parameters():
    suction, theta, _ = vg4_data()
    result = fit_model(
        "vg4", suction, theta,
        optimizer="de_trf", random_seed=7,
        de_options={"popsize": 6, "maxiter": 60},
        parameter_settings={"theta_s": {"fixed": 0.45}},
    )
    assert result.parameters["theta_s"] == 0.45
    assert result.fixed_parameters == {"theta_s": 0.45}
    assert result.metrics["SSE"] < 1e-10


def test_de_trf_preserves_durner_coupled_constraints():
    suction = np.r_[0.0, np.logspace(-1, 5, 45)]
    p = {"theta_s": .45, "theta_r": .03, "alpha1": .03,
         "n1": 2.2, "alpha2": .001, "n2": 1.5, "w1": .6}
    m1, m2 = 1 - 1 / p["n1"], 1 - 1 / p["n2"]
    se1 = (1 + (p["alpha1"] * suction) ** p["n1"]) ** (-m1)
    se2 = (1 + (p["alpha2"] * suction) ** p["n2"]) ** (-m2)
    theta = p["theta_r"] + (p["theta_s"] - p["theta_r"]) * (p["w1"] * se1 + (1-p["w1"]) * se2)
    result = fit_model(
        "durner", suction, theta,
        optimizer="de_trf", random_seed=42,
        de_options={"popsize": 8, "maxiter": 80},
    )
    assert result.success
    assert result.parameters["theta_r"] < result.parameters["theta_s"]
    assert result.parameters["alpha2"] <= result.parameters["alpha1"]
    assert result.metrics["SSE"] < 1e-10


def test_de_trf_is_reproducible_for_same_seed():
    suction, theta, _ = vg4_data()
    kwargs = dict(
        optimizer="de_trf", random_seed=123,
        de_options={"popsize": 6, "maxiter": 40},
    )
    first = fit_model("vg4", suction, theta, **kwargs)
    second = fit_model("vg4", suction, theta, **kwargs)
    assert first.parameters == second.parameters
    assert first.metrics["SSE"] == second.metrics["SSE"]


def test_compare_models_records_optimizer_options():
    from core.data_io import load_swrc_data
    data_path = Path("data/examples/demo_import.csv")
    data = load_swrc_data(
        data_path, "suction_mpa", "water_percent",
        suction_type="total", suction_unit="MPa",
        water_content_kind="gravimetric_percent", dry_density=1.5,
    )
    comparison = compare_models(
        data, ["vg4"], optimizer="de_trf", random_seed=42,
        de_options={"popsize": 6, "maxiter": 30},
    )
    assert comparison.optimizer == "de_trf"
    assert comparison.de_options["popsize"] == 6
    assert comparison.entries[0].result.algorithm == "DE + TRF"


def test_de_trf_project_roundtrip_and_v1_migration():
    from core.data_io import load_swrc_data
    data = load_swrc_data(
        Path("data/examples/demo_import.csv"), "suction_mpa", "water_percent",
        suction_type="total", suction_unit="MPa",
        water_content_kind="gravimetric_percent", dry_density=1.5,
    )
    comparison = compare_models(
        data, ["vg4"], optimizer="de_trf", random_seed=19,
        de_options={"popsize": 6, "maxiter": 30},
    )
    with TemporaryDirectory() as directory:
        project_path = Path(directory) / "de_trf.swrcproj"
        save_project(comparison, project_path)
        restored = load_project(project_path)
        assert restored.comparison.optimizer == "de_trf"
        assert restored.comparison.de_options["popsize"] == 6
        assert restored.comparison.entries[0].result.de_nfev > 0

    # The checked-in V0.1.0 sample is a schema-v1 project and must remain readable.
    legacy = load_project(Path("projects/demo_project.swrcproj"))
    assert legacy.comparison.optimizer == "multi_start_trf"
    assert legacy.comparison.entries[0].result.de_success is None


def test_de_trf_all_fixed_parameters_skips_optimization():
    suction, theta, params = vg4_data()
    result = fit_model(
        "vg4", suction, theta, optimizer="de_trf",
        parameter_settings={name: {"fixed": value} for name, value in params.items()},
    )
    assert result.success
    assert result.algorithm == "Fixed parameters (evaluation)"
    assert result.de_nfev == 0 and result.trf_nfev == 0
    assert result.metrics["SSE"] < 1e-25


def test_de_trf_export_contains_stage_diagnostics():
    from core.data_io import load_swrc_data
    from core.export import build_export_tables
    data = load_swrc_data(
        Path("data/examples/demo_import.csv"), "suction_mpa", "water_percent",
        suction_type="total", suction_unit="MPa",
        water_content_kind="gravimetric_percent", dry_density=1.5,
    )
    comparison = compare_models(
        data, ["vg4"], optimizer="de_trf", random_seed=42,
        de_options={"popsize": 6, "maxiter": 30},
    )
    tables = build_export_tables(comparison)
    metadata = dict(tables["Metadata"][1])
    assert metadata["optimizer"] == "de_trf"
    assert metadata["n_starts_requested"] is None
    headers, rows = tables["Diagnostics"]
    diagnostic = dict(zip(headers, rows[0]))
    assert diagnostic["de_nfev"] > 0
    assert diagnostic["trf_nfev"] >= 0
    assert diagnostic["algorithm"] == "DE + TRF"
