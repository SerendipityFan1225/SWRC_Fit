"""Regression tests for robust losses and weighted SWRC fitting."""

from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares

from core.comparison import compare_models
from core.data_io import load_swrc_data
from core.fitting import fit_model
from core.objectives import (
    estimate_f_scale,
    normalize_weights,
    robust_cost,
    normalize_loss_name,
)
from core.project import load_project, save_project


def vg4_data():
    suction = np.r_[0.0, np.logspace(-1, 5, 32)]
    params = {"theta_s": 0.45, "theta_r": 0.05, "alpha": 0.01, "n": 2.0}
    m = 1.0 - 1.0 / params["n"]
    theta = params["theta_r"] + (params["theta_s"] - params["theta_r"]) / (
        1.0 + (params["alpha"] * suction) ** params["n"]
    ) ** m
    return suction, theta, params


def test_robust_cost_matches_scipy_least_squares():
    residuals = np.array([0.001, -0.002, 0.01, -0.03, 0.08])
    scale = 0.01
    for loss in ("linear", "soft_l1", "huber", "cauchy"):
        result = least_squares(
            lambda x: residuals,
            x0=np.array([0.0]),
            loss=loss,
            f_scale=scale,
        )
        assert robust_cost(residuals, loss, scale) == pytest.approx(result.cost, rel=1e-12)


def test_loss_aliases_and_scale_validation():
    assert normalize_loss_name("Soft-L1") == "soft_l1"
    assert normalize_loss_name("Huber") == "huber"
    with pytest.raises(ValueError):
        robust_cost([1.0], "unknown", 1.0)
    with pytest.raises(ValueError):
        estimate_f_scale([np.nan, 1.0])


def test_robust_trf_modes_fit_and_preserve_raw_metrics():
    suction, theta, _ = vg4_data()
    contaminated = theta.copy()
    contaminated[14] += 0.035
    for loss in ("soft_l1", "huber", "cauchy"):
        result = fit_model(
            "vg4", suction, contaminated, loss=loss,
            f_scale=0.005, n_starts=4, random_seed=11,
        )
        assert result.success
        assert result.loss == loss
        assert result.f_scale == pytest.approx(0.005)
        assert result.weighting == "none"
        assert result.objective_cost is not None and result.objective_cost >= 0
        assert result.metrics["SSE"] == pytest.approx(np.sum(result.residuals**2))
        assert result.metrics["RMSE"] == pytest.approx(np.sqrt(result.metrics["SSE"] / len(theta)))
        assert result.metrics["AICc"] is None


def test_auto_f_scale_is_resolved_once_and_recorded():
    suction, theta, _ = vg4_data()
    result = fit_model("vg4", suction, theta, loss="soft_l1", n_starts=3)
    assert result.f_scale is not None and result.f_scale > 0
    assert result.optimizer_options["f_scale_mode"] == "auto"
    assert result.optimizer_options["f_scale"] == result.f_scale


def test_wls_requires_valid_weights():
    suction, theta, _ = vg4_data()
    with pytest.raises(ValueError, match="权重"):
        fit_model("vg4", suction, theta, weighting="wls")
    with pytest.raises(ValueError):
        normalize_weights([1, 0, 2], 3)
    with pytest.raises(ValueError):
        normalize_weights([1, 2], 3)


def test_wls_mean_normalization_and_scale_invariance():
    w1 = normalize_weights([1.0, 2.0, 3.0], 3)
    w2 = normalize_weights([10.0, 20.0, 30.0], 3)
    np.testing.assert_allclose(w1, w2)
    assert np.mean(w1) == pytest.approx(1.0)


def test_wls_and_wls_soft_l1_fit():
    suction, theta, _ = vg4_data()
    theta = theta.copy()
    theta[10] += 0.015
    weights = np.ones_like(theta)
    weights[10] = 0.2
    wls = fit_model("vg4", suction, theta, weighting="wls", weights=weights, n_starts=4)
    robust_wls = fit_model(
        "vg4", suction, theta, weighting="wls", weights=weights,
        loss="soft_l1", f_scale=0.005, n_starts=4,
    )
    assert wls.success and robust_wls.success
    assert wls.weighting == robust_wls.weighting == "wls"
    assert wls.loss == "linear"
    assert robust_wls.loss == "soft_l1"
    assert wls.weight_min < 1.0 < wls.weight_max
    assert robust_wls.objective_cost is not None
    assert wls.metrics["AICc"] is None


def test_de_trf_uses_same_robust_cost_for_both_stages():
    suction, theta, _ = vg4_data()
    theta = theta.copy()
    theta[12] += 0.02
    result = fit_model(
        "vg4", suction, theta, optimizer="de_trf", loss="huber", f_scale=0.006,
        random_seed=9, de_options={"popsize": 6, "maxiter": 35},
        trf_options={"max_nfev": 1000},
    )
    assert result.success
    assert result.loss == "huber"
    assert result.de_best_cost is not None
    assert result.trf_final_cost is not None
    assert result.objective_cost == pytest.approx(
        min(result.de_best_cost, result.trf_final_cost), rel=1e-7, abs=1e-12
    )
    assert result.de_best_sse is not None
    assert result.metrics["SSE"] == pytest.approx(np.sum(result.residuals**2))


def test_weight_column_import_and_project_roundtrip(tmp_path):
    path = tmp_path / "weighted.csv"
    suction, theta, _ = vg4_data()
    rows = ["suction,theta,weight"]
    rows.extend(f"{h:.12g},{t:.12g},{1.0 + i/len(theta):.12g}" for i, (h, t) in enumerate(zip(suction, theta)))
    path.write_text("\n".join(rows), encoding="utf-8")
    data = load_swrc_data(
        path, "suction", "theta", suction_type="matric", suction_unit="kPa",
        water_content_kind="volumetric_fraction", weight_column="weight",
    )
    assert data.weights is not None and len(data.weights) == len(theta)
    assert not data.weights.flags.writeable
    comparison = compare_models(
        data, ["vg4"], weighting="wls", loss="soft_l1", f_scale=0.005,
        rank_by="RMSE", n_starts=3,
    )
    assert comparison.n_successful == 1
    project_path = tmp_path / "weighted.swrcproj"
    save_project(comparison, project_path)
    restored = load_project(project_path)
    assert restored.comparison.weighting == "wls"
    assert restored.comparison.loss == "soft_l1"
    np.testing.assert_array_equal(restored.data.weights, data.weights)
    assert restored.comparison.entries[0].result.metrics["AICc"] is None

    from core.export import build_export_tables
    tables = build_export_tables(restored.comparison)
    metadata = dict(tables["Metadata"][1])
    assert metadata["loss_function"] == "soft_l1"
    assert metadata["weighting_method"] == "wls"
    assert "wls_weight" in tables["Observations"][0]
    diagnostic_headers, diagnostic_rows = tables["Diagnostics"]
    diagnostic = dict(zip(diagnostic_headers, diagnostic_rows[0]))
    assert diagnostic["loss"] == "soft_l1"
    assert diagnostic["weighting"] == "wls"
    assert diagnostic["objective_cost"] is not None


def test_comparison_rejects_gaussian_information_criteria_for_robust_fit(tmp_path):
    suction, theta, _ = vg4_data()
    path = tmp_path / "plain.csv"
    np.savetxt(path, np.column_stack((suction, theta)), delimiter=",", header="h,t", comments="")
    data = load_swrc_data(path, "h", "t", suction_type="matric", suction_unit="kPa",
                          water_content_kind="volumetric_fraction")
    with pytest.raises(ValueError, match="信息准则"):
        compare_models(data, ["vg4"], loss="cauchy", rank_by="AICc")


def test_weight_import_rejects_nonpositive_weights(tmp_path):
    path = tmp_path / "bad_weights.csv"
    path.write_text("h,t,w\n0,0.45,1\n1,0.3,0\n2,0.2,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="权重必须大于 0"):
        load_swrc_data(path, "h", "t", suction_type="matric", suction_unit="kPa",
                       water_content_kind="volumetric_fraction", weight_column="w")


def test_schema_v2_project_migrates_to_v3_defaults(tmp_path):
    import json

    suction, theta, _ = vg4_data()
    source = tmp_path / "plain.csv"
    np.savetxt(source, np.column_stack((suction, theta)), delimiter=",", header="h,t", comments="")
    data = load_swrc_data(source, "h", "t", suction_type="matric", suction_unit="kPa",
                          water_content_kind="volumetric_fraction")
    comparison = compare_models(data, ["vg4"], rank_by="RMSE", n_starts=3)
    project_path = tmp_path / "migration.swrcproj"
    save_project(comparison, project_path)
    payload = json.loads(project_path.read_text(encoding="utf-8"))
    payload["schema_version"] = 2
    payload["data"].pop("weights", None)
    for key in ("loss", "f_scale", "weighting"):
        payload.pop(key, None)
    robust_fields = {
        "loss", "f_scale", "weighting", "weight_min", "weight_max",
        "objective_cost", "de_best_cost", "trf_final_cost",
    }
    for entry in payload["entries"]:
        if entry["result"] is not None:
            for key in robust_fields:
                entry["result"].pop(key, None)
    project_path.write_text(json.dumps(payload), encoding="utf-8")
    restored = load_project(project_path)
    assert restored.comparison.loss == "linear"
    assert restored.comparison.weighting == "none"
    assert restored.data.weights is None
    assert restored.comparison.entries[0].result.loss == "linear"
