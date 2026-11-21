"""多模型拟合与比较模块自动化测试。"""

from types import SimpleNamespace

import numpy as np
import pytest

import core.comparison as comparison

from core.data_io import load_swrc_data

from core.comparison import (
    compare_models,
    DEFAULT_MODEL_IDS,
)


# 创建统一模拟实验数据

@pytest.fixture
def dataset(tmp_path):

    suction = np.r_[
        0.0,
        np.logspace(-1, 5, 40)
    ]

    theta = (
        0.05
        + 0.40
        * (
            1.0 + (0.01 * suction) ** 2
        ) ** (-0.5)
    )

    theta += (
        1e-4
        * np.sin(
            np.arange(len(theta))
        )
    )

    path = tmp_path / "synthetic.csv"

    np.savetxt(
        path,
        np.column_stack(
            (suction, theta)
        ),
        delimiter=",",
        header="suction,theta",
        comments="",
    )

    return load_swrc_data(

        path,

        "suction",

        "theta",

        suction_type="matric",

        suction_unit="kPa",

        water_content_kind=
            "volumetric_fraction",
    )


# 创建模拟拟合结果

def fake_result(
    r2=0.99,
    rmse=0.01,
    aicc=-100.0,
    success=True,
):

    return SimpleNamespace(

        success=success,

        message="模拟拟合结果",

        metrics={
            "N": 41,
            "n_params": 4,
            "R2": r2,
            "RMSE": rmse,
            "AICc": aicc,
        },

        parameters={
            "theta_s": 0.45,
            "theta_r": 0.05,
            "alpha": 0.01,
            "n": 2.0,
        },
    )


# 1. 真实多模型拟合测试

def test_real_comparison(dataset):

    result = compare_models(

        dataset,

        ["vg4", "vg5"],

        n_starts=12,

        random_seed=42,

        rank_by="RMSE",
    )

    assert result.n_models == 2

    assert result.n_successful == 2

    assert result.n_failed == 0

    assert result.best_model is not None

    assert result.best_model.metric_value(
        "R2"
    ) > 0.99999

    assert result.data is dataset


# 2. 不同评价指标排序测试

def test_ranking(dataset, monkeypatch):

    def mock_fit(model_id, *args, **kwargs):

        if model_id == "vg4":

            return fake_result(
                r2=0.98,
                rmse=0.02,
                aicc=-120,
            )

        return fake_result(
            r2=0.99,
            rmse=0.01,
            aicc=-110,
        )

    monkeypatch.setattr(
        comparison,
        "fit_model",
        mock_fit,
    )

    result = compare_models(
        dataset,
        ["vg4", "vg5"],
    )

    assert result.best_model.model_id == "vg4"

    assert result.ranked(
        "R2"
    )[0].model_id == "vg5"

    assert result.ranked(
        "RMSE"
    )[0].model_id == "vg5"


# 3. 缺失评价指标测试

def test_missing_metric(dataset, monkeypatch):

    def mock_fit(model_id, *args, **kwargs):

        values = {
            "vg4": -100.0,
            "durner": None,
            "seki": np.nan,
        }

        return fake_result(
            aicc=values[model_id]
        )

    monkeypatch.setattr(
        comparison,
        "fit_model",
        mock_fit,
    )

    result = compare_models(

        dataset,

        ["vg4", "durner", "seki"],
    )

    assert result.n_successful == 3

    assert len(result.ranked()) == 1

    assert result.best_model.model_id == "vg4"

    rows = result.summary_rows()

    assert len(rows) == 3

    assert rows[0]["rank"] == 1

    assert rows[1]["rank"] is None

    assert rows[2]["rank"] is None


# 4. 单模型拟合失败处理测试

def test_failed_model(dataset, monkeypatch):

    def mock_fit(model_id, *args, **kwargs):

        if model_id == "vg5":

            raise RuntimeError(
                "模拟拟合异常"
            )

        if model_id == "bc":

            return fake_result(
                success=False
            )

        return fake_result()

    monkeypatch.setattr(
        comparison,
        "fit_model",
        mock_fit,
    )

    result = compare_models(

        dataset,

        ["vg4", "vg5", "bc"],
    )

    assert result.n_models == 3

    assert result.n_successful == 1

    assert result.n_failed == 2

    assert result.best_model.model_id == "vg4"

    assert result.entries[1].error is not None

    assert result.entries[2].error is not None


# 5. 参数比较表测试

def test_parameter_rows(dataset, monkeypatch):

    monkeypatch.setattr(

        comparison,

        "fit_model",

        lambda *args, **kwargs:
            fake_result(),
    )

    result = compare_models(
        dataset,
        ["vg4"],
    )

    rows = result.parameter_rows()

    assert len(rows) == 4

    values = {

        row["parameter"]: row["value"]

        for row in rows
    }

    assert np.isclose(
        values["theta_s"],
        0.45,
    )

    assert np.isclose(
        values["alpha"],
        0.01,
    )


# 6. 非法模型选择测试

def test_invalid_models(dataset):

    for model_ids in (

        [],

        ["vg4", "vg4"],

        ["unknown"],

        "vg4",
    ):

        with pytest.raises(ValueError):

            compare_models(
                dataset,
                model_ids,
            )


# 7. 非法拟合设置测试

def test_invalid_options(dataset):

    with pytest.raises(ValueError):

        compare_models(
            dataset,
            ["vg4"],
            n_starts=0,
        )

    with pytest.raises(ValueError):

        compare_models(
            dataset,
            ["vg4"],
            random_seed=-1,
        )

    with pytest.raises(ValueError):

        compare_models(
            dataset,
            ["vg4"],
            rank_by="unknown",
        )


# 8. 无可用排序指标测试

def test_no_valid_ranking(
    dataset,
    monkeypatch,
):

    monkeypatch.setattr(

        comparison,

        "fit_model",

        lambda *args, **kwargs:
            fake_result(aicc=None),
    )

    result = compare_models(
        dataset,
        ["vg4", "vg5"],
    )

    assert result.best_model is None

    assert len(result.ranked()) == 0

    assert result.n_successful == 2


# 9. 默认十种模型调用测试

def test_all_models(dataset, monkeypatch):

    called = []

    def mock_fit(model_id, *args, **kwargs):

        called.append(model_id)

        return fake_result()

    monkeypatch.setattr(
        comparison,
        "fit_model",
        mock_fit,
    )

    result = compare_models(dataset)

    assert result.n_models == 10

    assert result.n_successful == 10

    assert tuple(called) == DEFAULT_MODEL_IDS


# 10. 原始数据保护测试

def test_original_data_protection(
    dataset,
    monkeypatch,
):

    old_suction = dataset.suction_kpa.copy()

    old_theta = dataset.theta.copy()

    def mock_fit(
        model_id,
        suction,
        theta,
        **kwargs,
    ):

        suction[:] = 0

        theta[:] = 0

        return fake_result()

    monkeypatch.setattr(
        comparison,
        "fit_model",
        mock_fit,
    )

    result = compare_models(
        dataset,
        ["vg4"],
    )

    np.testing.assert_array_equal(
        dataset.suction_kpa,
        old_suction,
    )

    np.testing.assert_array_equal(
        dataset.theta,
        old_theta,
    )

    assert result.data.suction_type == "matric"