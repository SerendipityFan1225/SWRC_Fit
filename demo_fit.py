"""SWRC 软件 VG4 拟合功能演示。"""

from pathlib import Path

from utils.qt_runtime import prepare_qt_runtime

prepare_qt_runtime()

import numpy as np
import matplotlib

matplotlib.use("QtAgg")

import matplotlib.pyplot as plt

from models import registry
from core.fitting import fit_model


# 1. 模拟试验数据

suction = np.array([
    0, 1, 5, 10, 20, 50, 100,
    200, 500, 1000, 2000, 5000,
    10000
], dtype=float)

theta = np.array([
    0.450, 0.448, 0.447,
    0.445, 0.440, 0.408,
    0.335, 0.230, 0.129,
    0.090, 0.071, 0.058,
    0.054
])


# 2. 执行 VG4 模型拟合

result = fit_model(
    "vg4",
    suction,
    theta,
    n_starts=12,
    random_seed=42,
)


# 3. 输出拟合模型信息

print("\n" + "=" * 50)

print("SWRC Model Fitting")

print("=" * 50)

print("\n模型名称：", result.model_name)

print("拟合算法：", result.algorithm)

print("成功收敛次数：", result.converged_starts)

print("拟合状态：", result.success)


# 4. 输出最优参数

print("\n最优拟合参数：")

for name, value in result.parameters.items():

    print(f"{name:12s} = {value:.8f}")


# 输出派生参数 m

n = result.parameters["n"]

m = 1.0 - 1.0 / n

print(f"{'m':12s} = {m:.8f}")


# 5. 输出模型评价指标

print("\n模型评价指标：")

for name, value in result.metrics.items():

    if value is None:

        print(f"{name:12s} = N/A")

    elif isinstance(value, int):

        print(f"{name:12s} = {value}")

    else:

        print(f"{name:12s} = {value:.8f}")


# 输出潜在问题

for warning in result.warnings:

    print("警告：", warning)


# 6. 计算连续拟合曲线

model = registry.get("vg4")

positive = suction > 0

x_curve = np.logspace(
    np.log10(suction[positive].min()),
    np.log10(suction.max()),
    400
)

y_curve = model.evaluate(
    x_curve,
    result.parameters
)


# 7. 绘制 SWRC 拟合图

fig, ax = plt.subplots(
    figsize=(8, 6),
    dpi=120
)

ax.scatter(
    suction[positive],
    theta[positive],
    color="black",
    s=35,
    label="Observed data",
    zorder=3
)

ax.plot(
    x_curve,
    y_curve,
    color="royalblue",
    linewidth=2,
    label="VG4 model"
)

ax.set_xscale("log")

ax.set_xlabel("Matric suction (kPa)")

ax.set_ylabel("Volumetric water content")

ax.set_title("SWRC Fitting - VG4 Model")

ax.set_ylim(0, 0.5)

ax.legend()

ax.grid(alpha=0.2)

ax.text(
    0.05, 0.08,
    f"R² = {result.metrics['R2']:.6f}\n"
    f"RMSE = {result.metrics['RMSE']:.6f}",
    transform=ax.transAxes,
    fontsize=10
)

fig.tight_layout()


# 8. 创建结果输出目录

output_dir = Path("outputs")

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# 9. 保存拟合图

fig.savefig(
    output_dir / "VG4_demo.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    output_dir / "VG4_demo.svg",
    bbox_inches="tight"
)


# 10. 绘制残差图

fig2, ax2 = plt.subplots(
    figsize=(8, 4),
    dpi=120
)

ax2.scatter(
    suction[positive],
    result.residuals[positive],
    color="royalblue"
)

ax2.axhline(
    y=0,
    color="black",
    linestyle="--"
)

ax2.set_xscale("log")

ax2.set_xlabel("Matric suction (kPa)")

ax2.set_ylabel("Residual")

ax2.set_title("VG4 Residual Analysis")

ax2.grid(alpha=0.2)

fig2.tight_layout()

fig2.savefig(
    output_dir / "VG4_residual.png",
    dpi=300,
    bbox_inches="tight"
)


# 11. 显示绘图结果

print("\n拟合图片已保存至 outputs 文件夹。")

plt.show()