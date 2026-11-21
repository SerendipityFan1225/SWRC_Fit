"""SWRC 模型注册与管理。"""

from .base import SWRCModel


class ModelRegistry:
    """统一管理所有已注册的 SWRC 模型。"""

    def __init__(self):
        self._models: dict[str, SWRCModel] = {}

    def register(self, model: SWRCModel):
        """注册新模型。"""

        if model.model_id in self._models:
            raise ValueError(
                f"Model already registered: {model.model_id}"
            )

        self._models[model.model_id] = model

    def get(self, model_id: str) -> SWRCModel:
        """根据模型 ID 获取模型。"""

        if model_id not in self._models:
            raise KeyError(
                f"Unknown model: {model_id}"
            )

        return self._models[model_id]

    def list_models(self):
        """返回所有已注册模型。"""

        return list(self._models.values())


registry = ModelRegistry()