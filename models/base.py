"""SWRC 模型统一基础接口。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class ParameterSpec:
    """单个模型参数的基本信息。"""

    name: str
    symbol: str
    description: str
    unit: str
    lower: float
    upper: float


class SWRCModel(ABC):
    """SWRC 模型抽象基类。"""

    model_id: str
    name: str
    version: str
    reference: str

    parameter_specs: tuple[ParameterSpec, ...]

    def validate_parameters(
        self, params: Mapping[str, float]
    ) -> None:
        """检查参数名称、数值及取值范围。"""

        for spec in self.parameter_specs:
            if spec.name not in params:
                raise ValueError(
                    f"Missing parameter: {spec.name}"
                )

            value = float(params[spec.name])

            if not np.isfinite(value):
                raise ValueError(
                    f"Invalid parameter: {spec.name}"
                )

            if not spec.lower <= value <= spec.upper:
                raise ValueError(
                    f"Parameter out of bounds: {spec.name}"
                )

    def evaluate(self, suction, params):
        """根据吸力和模型参数计算体积含水率。"""

        suction = np.asarray(suction, dtype=float)

        if not np.all(np.isfinite(suction)):
            raise ValueError("吸力数据包含无效数值。")

        if np.any(suction < 0):
            raise ValueError("吸力必须为非负数。")

        self.validate_parameters(params)

        return self._evaluate(suction, params)

    @abstractmethod
    def _evaluate(self, suction, params):
        """各模型的具体数学方程。"""
        raise NotImplementedError

    @abstractmethod
    def initial_guess(self, suction, theta):
        """根据试验数据生成参数初始值。"""
        raise NotImplementedError

    @abstractmethod
    def fit_space(self, suction, theta):
        """
        定义优化变量、初始值、上下限及参数转换函数。

        返回：
        x0: 优化变量初始值
        lower: 优化变量下限
        upper: 优化变量上限
        decode: 优化变量到物理参数的转换函数
        """
        raise NotImplementedError