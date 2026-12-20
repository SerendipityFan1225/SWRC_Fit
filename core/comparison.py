"""SWRC Fit 多模型拟合与评价比较模块。"""

from dataclasses import dataclass, field
from numbers import Integral
from collections.abc import Mapping

import numpy as np

from models import registry
from core.data_io import SWRCData
from core.fitting import fit_model, FitResult
from core.optimizers import normalize_de_options, normalize_optimizer_name, normalize_trf_options
from core.objectives import normalize_loss_name, normalize_weighting_name, validate_f_scale


# 1. 默认参与比较的十种模型

DEFAULT_MODEL_IDS = (
    "vg4",
    "vg5",
    "bc",
    "gardner",
    "kosugi",
    "fx",
    "tw",
    "rn",
    "durner",
    "seki",
)


# 2. 支持的排序指标
# True 表示数值越大越好
# False 表示数值越小越好

RANKING_METRICS = {
    "R2": True,
    "SSE": False,
    "RMSE": False,
    "MAE": False,
    "AIC": False,
    "AICc": False,
    "BIC": False,
    "AIC_SWRC": False,
}


# 3. 需要输出的评价指标

METRIC_NAMES = (
    "N",
    "n_params",
    "R2",
    "SSE",
    "RMSE",
    "MAE",
    "MBE",
    "AIC",
    "AICc",
    "BIC",
    "AIC_SWRC",
)


# 4. 单个模型比较结果

@dataclass(frozen=True, eq=False)
class ComparisonEntry:

    model_id: str

    model_name: str

    result: FitResult | None

    error: str | None = None

    @property
    def success(self):

        return (
            self.result is not None
            and bool(self.result.success)
            and self.error is None
        )

    def metric_value(self, metric):
        """获取有效的评价指标数值。"""

        if not self.success:

            return None

        value = self.result.metrics.get(
            metric
        )

        if value is None:

            return None

        try:

            value = float(value)

        except (ValueError, TypeError):

            return None

        if not np.isfinite(value):

            return None

        return value


# 5. 多模型统一比较结果

@dataclass(frozen=True, eq=False)
class ComparisonResult:

    data: SWRCData

    entries: tuple[ComparisonEntry, ...]

    ranking_metric: str

    n_starts: int

    random_seed: int
    optimizer: str = "multi_start_trf"
    de_options: dict = field(default_factory=dict)
    trf_options: dict = field(default_factory=dict)
    loss: str = "linear"
    f_scale: float | None = None
    weighting: str = "none"

    @property
    def n_models(self):

        return len(self.entries)

    @property
    def n_successful(self):

        return sum(
            entry.success
            for entry in self.entries
        )

    @property
    def n_failed(self):

        return (
            self.n_models
            - self.n_successful
        )

    def ranked(self, metric=None):
        """按照指定评价指标对模型排序。"""

        if metric is None:

            metric = self.ranking_metric

        if metric not in RANKING_METRICS:

            raise ValueError(
                f"不支持的排序指标：{metric}"
            )

        valid_entries = [

            entry
            for entry in self.entries

            if (
                entry.success
                and entry.metric_value(metric)
                is not None
            )
        ]

        return tuple(
            sorted(
                valid_entries,
                key=lambda entry:
                    entry.metric_value(metric),
                reverse=RANKING_METRICS[metric],
            )
        )

    @property
    def best_model(self):
        """返回当前评价指标排名第一的模型。"""

        ranked = self.ranked()

        if not ranked:

            return None

        return ranked[0]

    def summary_rows(self):
        """生成模型评价指标比较表。"""

        ranked = self.ranked()

        ranks = {

            entry.model_id: index

            for index, entry in enumerate(
                ranked,
                start=1,
            )
        }

        remaining = [

            entry
            for entry in self.entries

            if entry.model_id not in ranks
        ]

        ordered = (
            list(ranked) + remaining
        )

        rows = []

        for entry in ordered:

            row = {

                "rank": ranks.get(
                    entry.model_id
                ),

                "model_id": entry.model_id,

                "model_name": entry.model_name,

                "success": entry.success,

                "error": entry.error,
            }

            for metric in METRIC_NAMES:

                row[metric] = (
                    entry.metric_value(metric)
                )

            if not entry.success:

                row["ranking_note"] = "拟合失败"

            elif row["rank"] is None:

                row["ranking_note"] = (
                    "指定排序指标不可用"
                )

            else:

                row["ranking_note"] = ""

            rows.append(row)

        return rows

    def parameter_rows(self):
        """生成所有成功模型的参数表。"""

        rows = []

        for entry in self.entries:

            if not entry.success:

                continue

            for key, value in (
                entry.result.parameters.items()
            ):

                rows.append({

                    "model_id":
                        entry.model_id,

                    "model_name":
                        entry.model_name,

                    "parameter": key,

                    "value": float(value),
                })

        return rows


# 6. 多模型自动拟合接口

def compare_models(
    data,
    model_ids=None,
    *,
    n_starts=12,
    random_seed=42,
    rank_by="AICc",
    parameter_settings=None,
    optimizer="multi_start_trf",
    de_options=None,
    trf_options=None,
    loss="linear",
    f_scale=None,
    weighting="none",
):
    """
    对同一组实验数据执行多模型拟合。

    每种模型独立运行。

    单个模型拟合失败时，
    保留错误信息并继续其他模型。
    """

    # 检查实验数据类型

    if not isinstance(data, SWRCData):

        raise TypeError(
            "data 必须为 SWRCData 对象。"
        )

    # 检查评价指标

    if rank_by not in RANKING_METRICS:

        raise ValueError(
            f"不支持的排序指标：{rank_by}"
        )

    # 检查拟合次数

    if (
        isinstance(n_starts, bool)

        or not isinstance(
            n_starts,
            Integral,
        )

        or n_starts < 1
    ):

        raise ValueError(
            "n_starts 必须为正整数。"
        )

    # 检查随机种子

    if (
        isinstance(random_seed, bool)

        or not isinstance(
            random_seed,
            Integral,
        )

        or random_seed < 0
    ):

        raise ValueError(
            "random_seed 必须为非负整数。"
        )

    n_starts = int(n_starts)

    random_seed = int(random_seed)
    optimizer = normalize_optimizer_name(optimizer)
    loss = normalize_loss_name(loss)
    weighting = normalize_weighting_name(weighting)
    f_scale = validate_f_scale(f_scale)
    if weighting == "wls" and getattr(data, "weights", None) is None:
        raise ValueError("选择 WLS 时，必须在导入数据时指定权重列。")
    if (loss != "linear" or weighting != "none") and rank_by in ("AIC", "AICc", "BIC", "AIC_SWRC"):
        raise ValueError("鲁棒损失或 WLS 拟合不使用常规高斯信息准则排名，请选择 R²、SSE、RMSE 或 MAE。")
    de_settings = normalize_de_options(de_options) if optimizer in ("de", "de_trf") else {}
    default_trf_nfev = 3000 if optimizer == "de_trf" else 2000
    trf_settings = normalize_trf_options(trf_options, default_max_nfev=default_trf_nfev)

    # 确定参与比较的模型

    if model_ids is None:

        model_ids = DEFAULT_MODEL_IDS

    if isinstance(model_ids, str):

        raise ValueError(
            "model_ids 必须为模型 ID 序列。"
        )

    model_ids = tuple(model_ids)

    if not model_ids:

        raise ValueError(
            "至少需要选择一个模型。"
        )

    normalized_ids = []

    for model_id in model_ids:

        if not isinstance(model_id, str):

            raise ValueError(
                "模型 ID 必须为字符串。"
            )

        normalized_ids.append(
            model_id.strip().lower()
        )

    if len(normalized_ids) != len(
        set(normalized_ids)
    ):

        raise ValueError(
            "存在重复选择的模型。"
        )

    # Settings are keyed by model ID, then by physical parameter name.
    if parameter_settings is not None:
        if not isinstance(parameter_settings, Mapping):
            raise ValueError("多模型参数设置必须为字典。")
        if set(parameter_settings) - set(normalized_ids):
            raise ValueError("存在未参与比较的模型参数设置。")

    # 提前验证所有模型是否已注册

    selected_models = []

    for model_id in normalized_ids:

        try:

            model = registry.get(model_id)

        except (KeyError, ValueError) as exc:

            raise ValueError(
                f"未知模型：{model_id}"
            ) from exc

        if model is None:

            raise ValueError(
                f"未知模型：{model_id}"
            )

        selected_models.append(
            (model_id, model)
        )

    # 执行多模型拟合

    entries = []

    for model_id, model in selected_models:

        try:

            options = {}
            if parameter_settings is not None and model_id in parameter_settings:
                options["parameter_settings"] = parameter_settings[model_id]

            result = fit_model(

                model_id,

                data.suction_kpa.copy(),

                data.theta.copy(),

                n_starts=n_starts,

                random_seed=random_seed,
                optimizer=optimizer,
                de_options=de_settings,
                trf_options=trf_settings,
                loss=loss, f_scale=f_scale, weighting=weighting,
                weights=getattr(data, "weights", None) if weighting == "wls" else None,
                **options,
            )

            if result.success:

                entry = ComparisonEntry(

                    model_id=model_id,

                    model_name=model.name,

                    result=result,

                    error=None,
                )

            else:

                entry = ComparisonEntry(

                    model_id=model_id,

                    model_name=model.name,

                    result=result,

                    error=str(
                        result.message
                    ),
                )

        except Exception as exc:

            entry = ComparisonEntry(

                model_id=model_id,

                model_name=model.name,

                result=None,

                error=(
                    f"{type(exc).__name__}: "
                    f"{exc}"
                ),
            )

        entries.append(entry)

    # 返回统一比较结果

    return ComparisonResult(

        data=data,

        entries=tuple(entries),

        ranking_metric=rank_by,

        n_starts=n_starts,

        random_seed=random_seed,
        optimizer=optimizer,
        de_options=de_settings,
        trf_options=trf_settings,
        loss=loss, f_scale=f_scale, weighting=weighting,
    )
