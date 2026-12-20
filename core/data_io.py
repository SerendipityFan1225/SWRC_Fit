"""SWRC Fit 实验数据导入模块。"""

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.units import (
    suction_to_kpa,
    water_content_to_theta,
    porosity_from_density,
)


# 1. 支持的吸力类型

SUCTION_TYPES = {
    "matric": "基质吸力",
    "total": "总吸力",
    "osmotic": "渗透吸力",
}


# 2. 统一实验数据结构

@dataclass(frozen=True, eq=False)
class SWRCData:

    name: str

    source_path: Path

    sheet_name: str | None

    suction_type: str

    suction_unit: str

    water_content_kind: str

    raw_suction: np.ndarray

    raw_water_content: np.ndarray

    suction_kpa: np.ndarray

    theta: np.ndarray

    source_rows: tuple[int, ...]

    dry_density: float | None

    particle_density: float | None

    water_density: float

    warnings: tuple[str, ...]

    # Optional positive relative observation weights for WLS fitting.
    weights: np.ndarray | None = None

    @property
    def n_points(self):

        return len(self.suction_kpa)

    @property
    def suction_type_name(self):

        return SUCTION_TYPES[
            self.suction_type
        ]


# 3. 读取 CSV 文件

def _read_csv(path):

    content = None

    # 支持常见英文及中文 CSV 编码

    for encoding in (
        "utf-8-sig",
        "gb18030",
    ):

        try:

            content = path.read_text(
                encoding=encoding
            )

            break

        except UnicodeDecodeError:

            continue

    if content is None:

        raise ValueError(
            "无法识别 CSV 文件编码。"
        )

    reader = csv.reader(
        io.StringIO(content),
        strict=True,
    )

    return list(reader), None


# 4. 读取 Excel 文件

def _read_excel(path, sheet_name=None):

    from openpyxl import load_workbook

    workbook = load_workbook(
        path,
        read_only=True,
        data_only=False,
    )

    try:

        if sheet_name is None:

            sheet = workbook.worksheets[0]

        else:

            if sheet_name not in workbook.sheetnames:

                raise ValueError(
                    f"Excel 工作表不存在：{sheet_name}"
                )

            sheet = workbook[sheet_name]

        rows = list(
            sheet.iter_rows(
                values_only=True
            )
        )

        return rows, sheet.title

    finally:

        workbook.close()


# 5. 判断空白单元格

def _is_blank(value):

    return (
        value is None
        or (
            isinstance(value, str)
            and not value.strip()
        )
    )


# 6. 转换实验数值

def _parse_number(value, row_number, column):

    if _is_blank(value):

        raise ValueError(
            f"第 {row_number} 行，"
            f"{column} 列存在空值。"
        )

    if isinstance(value, bool):

        raise ValueError(
            f"第 {row_number} 行，"
            f"{column} 列不能为布尔值。"
        )

    try:

        number = float(value)

    except (ValueError, TypeError) as exc:

        raise ValueError(
            f"第 {row_number} 行，"
            f"{column} 列不是有效数值。"
        ) from exc

    if not np.isfinite(number):

        raise ValueError(
            f"第 {row_number} 行，"
            f"{column} 列包含无效数值。"
        )

    if number < 0:

        raise ValueError(
            f"第 {row_number} 行，"
            f"{column} 列不能为负数。"
        )

    return number


# 7. 密度参数检查

def _check_density(value, name):

    if value is None:

        return None

    try:

        value = float(value)

    except (ValueError, TypeError) as exc:

        raise ValueError(
            f"{name}必须为数值。"
        ) from exc

    if not np.isfinite(value) or value <= 0:

        raise ValueError(
            f"{name}必须为有限正数。"
        )

    return value


# 8. 创建只读数值数组

def _readonly_array(values):

    array = np.array(
        values,
        dtype=float,
        copy=True,
    )

    array.setflags(write=False)

    return array


# 9. 统一实验数据导入接口

def load_swrc_data(
    path,
    suction_column,
    water_content_column,
    *,
    suction_type,
    suction_unit,
    water_content_kind,
    sheet_name=None,
    name=None,
    dry_density=None,
    particle_density=None,
    water_density=1.0,
    weight_column=None,
):
    """
    从 CSV 或 XLSX 文件导入实验数据。

    原始数据完整保留。

    内部标准单位：
        吸力：kPa
        体积含水率：m³/m³
        密度：g/cm³
    """

    # 检查文件路径

    path = Path(path).resolve()

    if not path.is_file():

        raise FileNotFoundError(path)

    # 检查吸力类型

    suction_type = str(
        suction_type
    ).strip().lower()

    if suction_type not in SUCTION_TYPES:

        raise ValueError(
            f"不支持的吸力类型：{suction_type}"
        )

    # 检查密度

    dry_density = _check_density(
        dry_density,
        "干密度",
    )

    particle_density = _check_density(
        particle_density,
        "土粒密度",
    )

    water_density = _check_density(
        water_density,
        "水密度",
    )

    if water_density is None:

        raise ValueError("必须提供水密度。")

    # 根据文件类型读取数据

    suffix = path.suffix.lower()

    if suffix == ".csv":

        if sheet_name is not None:

            raise ValueError(
                "CSV 文件不包含工作表。"
            )

        rows, actual_sheet = _read_csv(path)

    elif suffix == ".xlsx":

        rows, actual_sheet = _read_excel(
            path,
            sheet_name,
        )

    else:

        raise ValueError(
            f"不支持的文件类型：{suffix}"
        )

    # 检查表格内容

    if not rows:

        raise ValueError("实验数据文件为空。")

    headers = [
        "" if value is None
        else str(value).strip()
        for value in rows[0]
    ]

    named_headers = [
        h for h in headers if h
    ]

    if len(named_headers) != len(
        set(named_headers)
    ):

        raise ValueError(
            "文件存在重复的列名。"
        )

    suction_column = str(
        suction_column
    ).strip()

    water_content_column = str(
        water_content_column
    ).strip()

    if (
        not suction_column
        or not water_content_column
    ):

        raise ValueError(
            "必须指定吸力列和含水率列。"
        )

    if suction_column == water_content_column:

        raise ValueError(
            "吸力列和含水率列不能相同。"
        )

    if suction_column not in headers:

        raise ValueError(
            f"找不到吸力列：{suction_column}"
        )

    if water_content_column not in headers:

        raise ValueError(
            f"找不到含水率列：{water_content_column}"
        )

    if weight_column is not None:
        weight_column = str(weight_column).strip()
        if not weight_column or weight_column not in headers:
            raise ValueError(f"找不到权重列：{weight_column}")
        if weight_column in (suction_column, water_content_column):
            raise ValueError("权重列不能与吸力列或含水率列相同。")

    suction_index = headers.index(
        suction_column
    )

    water_index = headers.index(
        water_content_column
    )
    weight_index = headers.index(weight_column) if weight_column is not None else None

    # 提取原始实验数据

    raw_suction = []

    raw_water = []

    source_rows = []
    observation_weights = [] if weight_index is not None else None

    for row_number, row in enumerate(
        rows[1:],
        start=2,
    ):

        if all(_is_blank(v) for v in row):

            continue

        if suction_index < len(row):

            suction_value = row[suction_index]

        else:

            suction_value = None

        if water_index < len(row):

            water_value = row[water_index]

        else:

            water_value = None

        suction = _parse_number(
            suction_value,
            row_number,
            suction_column,
        )

        water = _parse_number(
            water_value,
            row_number,
            water_content_column,
        )

        raw_suction.append(suction)

        raw_water.append(water)

        source_rows.append(row_number)

        if weight_index is not None:
            weight_value = row[weight_index] if weight_index < len(row) else None
            weight = _parse_number(weight_value, row_number, weight_column)
            if weight <= 0:
                raise ValueError(f"第 {row_number} 行，{weight_column} 列权重必须大于 0。")
            observation_weights.append(weight)

    if not raw_suction:

        raise ValueError(
            "没有可用的实验数据。"
        )

    # 吸力单位转换

    suction_kpa = suction_to_kpa(
        raw_suction,
        suction_unit,
    )

    # 含水率类型转换

    water_content_kind = str(
        water_content_kind
    ).strip().lower()

    theta = water_content_to_theta(
        raw_water,
        water_content_kind,
        dry_density=dry_density,
        particle_density=particle_density,
        water_density=water_density,
    )

    # 检查物理合理性

    warnings = []

    if (
        dry_density is not None
        and particle_density is not None
    ):

        porosity = porosity_from_density(
            dry_density,
            particle_density,
        )

        if np.any(theta > porosity + 1e-8):

            warnings.append(
                "部分体积含水率大于计算孔隙率，"
                "请检查密度、含水率或试样体积。"
            )

    # 返回统一数据结构

    return SWRCData(

        name=(
            path.stem
            if name is None
            else str(name)
        ),

        source_path=path,

        sheet_name=actual_sheet,

        suction_type=suction_type,

        suction_unit=str(suction_unit),

        water_content_kind=water_content_kind,

        raw_suction=_readonly_array(
            raw_suction
        ),

        raw_water_content=_readonly_array(
            raw_water
        ),

        suction_kpa=_readonly_array(
            suction_kpa
        ),

        theta=_readonly_array(theta),

        source_rows=tuple(source_rows),

        dry_density=dry_density,

        particle_density=particle_density,

        water_density=water_density,

        warnings=tuple(warnings),

        weights=None if observation_weights is None else _readonly_array(observation_weights),
    )