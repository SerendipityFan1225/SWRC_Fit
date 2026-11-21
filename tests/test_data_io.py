"""SWRC Fit 数据导入模块测试。"""

import numpy as np
import pytest

from openpyxl import Workbook

from core.data_io import load_swrc_data


def load_example(path, **kwargs):

    options = {

        "suction_column": "suction",

        "water_content_column": "water",

        "suction_type": "total",

        "suction_unit": "MPa",

        "water_content_kind":
            "volumetric_fraction",
    }

    options.update(kwargs)

    return load_swrc_data(
        path,
        **options,
    )


# 1. CSV 导入测试

def test_csv_import(tmp_path):

    path = tmp_path / "example.csv"

    path.write_text(
        "suction,water\n"
        "0,0.45\n"
        "0.1,0.30\n"
        "1,0.15\n",
        encoding="utf-8",
    )

    data = load_example(path)

    assert data.n_points == 3

    assert data.suction_type == "total"

    assert data.suction_type_name == "总吸力"

    np.testing.assert_allclose(
        data.raw_suction,
        [0, 0.1, 1],
    )

    np.testing.assert_allclose(
        data.suction_kpa,
        [0, 100, 1000],
    )

    np.testing.assert_allclose(
        data.theta,
        [0.45, 0.30, 0.15],
    )

    assert not data.raw_suction.flags.writeable


# 2. 中文 CSV 编码测试

def test_chinese_csv(tmp_path):

    path = tmp_path / "chinese.csv"

    path.write_text(
        "吸力,含水率\n"
        "0,20\n"
        "1,10\n",
        encoding="gb18030",
    )

    data = load_example(
        path,
        suction_column="吸力",
        water_content_column="含水率",
        water_content_kind=
            "gravimetric_percent",
        dry_density=1.5,
    )

    np.testing.assert_allclose(
        data.theta,
        [0.30, 0.15],
    )


# 3. Excel 工作表读取测试

def test_excel_import(tmp_path):

    path = tmp_path / "example.xlsx"

    workbook = Workbook()

    workbook.active.title = "说明"

    sheet = workbook.create_sheet("SWRC")

    sheet.append(["suction", "water"])

    sheet.append([0, 0.45])

    sheet.append([0.1, 0.30])

    sheet.append([1, 0.15])

    workbook.save(path)

    data = load_example(
        path,
        sheet_name="SWRC",
    )

    assert data.sheet_name == "SWRC"

    assert data.n_points == 3

    np.testing.assert_allclose(
        data.suction_kpa,
        [0, 100, 1000],
    )

    with pytest.raises(ValueError):

        load_example(
            path,
            sheet_name="不存在",
        )


# 4. 饱和度数据转换测试

def test_saturation_import(tmp_path):

    path = tmp_path / "saturation.csv"

    path.write_text(
        "suction,water\n"
        "0,100\n"
        "1,50\n",
        encoding="utf-8",
    )

    data = load_example(
        path,
        water_content_kind=
            "saturation_percent",
        dry_density=1.5,
        particle_density=2.7,
    )

    n = 1 - 1.5 / 2.7

    np.testing.assert_allclose(
        data.theta,
        [n, 0.5 * n],
    )


# 5. 保留原始顺序及重复数据

def test_preserve_original_order(tmp_path):

    path = tmp_path / "order.csv"

    path.write_text(
        "suction,water\n"
        "1,0.15\n"
        "\n"
        "0,0.45\n"
        "1,0.16\n",
        encoding="utf-8",
    )

    data = load_example(path)

    np.testing.assert_allclose(
        data.raw_suction,
        [1, 0, 1],
    )

    assert data.source_rows == (2, 4, 5)


# 6. 吸力类型检查

def test_suction_type(tmp_path):

    path = tmp_path / "type.csv"

    path.write_text(
        "suction,water\n"
        "0,0.45\n",
        encoding="utf-8",
    )

    for kind in (
        "matric",
        "total",
        "osmotic",
    ):

        data = load_example(
            path,
            suction_type=kind,
        )

        assert data.suction_type == kind

    with pytest.raises(ValueError):

        load_example(
            path,
            suction_type="unknown",
        )


# 7. 列名检查

def test_invalid_columns(tmp_path):

    path = tmp_path / "columns.csv"

    path.write_text(
        "h,w\n"
        "0,0.45\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_example(path)

    path.write_text(
        "suction,suction,water\n"
        "0,0,0.45\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_example(path)


# 8. 非法实验数据检查

def test_invalid_data(tmp_path):

    path = tmp_path / "invalid.csv"

    for row in (
        "1,\n",
        "abc,0.3\n",
        "-1,0.3\n",
        "1,nan\n",
        "1,inf\n",
        "1,1.2\n",
    ):

        path.write_text(
            "suction,water\n" + row,
            encoding="utf-8",
        )

        with pytest.raises(ValueError):

            load_example(path)


# 9. Excel 公式单元格检查

def test_excel_formula(tmp_path):

    path = tmp_path / "formula.xlsx"

    workbook = Workbook()

    sheet = workbook.active

    sheet.append(["suction", "water"])

    sheet.append([0, "=0.2+0.2"])

    workbook.save(path)

    with pytest.raises(ValueError):

        load_example(path)


# 10. 文件类型及空文件检查

def test_invalid_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_example(
            tmp_path / "missing.csv"
        )

    path = tmp_path / "example.txt"

    path.write_text("example")

    with pytest.raises(ValueError):

        load_example(path)

    path = tmp_path / "empty.csv"

    path.write_text(
        "suction,water\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_example(path)


# 11. 孔隙率合理性提醒测试

def test_porosity_warning(tmp_path):

    path = tmp_path / "porosity.csv"

    path.write_text(
        "suction,water\n"
        "0,0.50\n"
        "1,0.30\n",
        encoding="utf-8",
    )

    data = load_example(
        path,
        dry_density=1.5,
        particle_density=2.7,
    )

    assert len(data.warnings) == 1

    assert np.isclose(
        data.theta[0],
        0.50,
    )