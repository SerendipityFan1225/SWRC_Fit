# 经典 SWRC 多模型拟合软件

## 软件版本

V1.0（开发中）

## 项目简介

基于 Python 和 PySide6 开发的土水特征曲线（SWRC）
多模型参数拟合、模型评价及可视化桌面软件。

## 模型库

1. Brooks–Corey
2. van Genuchten（四参数）
3. van Genuchten（五参数）
4. Kosugi
5. Fredlund–Xing
6. Durner 双峰 VG
7. Seki 双峰对数正态模型
8. Tyler–Wheatcraft 分形模型
9. Gardner
10. Rossi–Nimmo

## 主要功能

- 实验数据导入与预处理
- 含水率与吸力单位转换
- 单模型及多模型拟合
- 模型参数约束与优化
- 拟合效果评价及模型筛选
- 拟合曲线及残差分析
- 拟合参数与图表导出
- 项目保存与读取

## 开发环境

- Python 3.13
- PySide6
- NumPy
- SciPy
- pandas
- Matplotlib
- openpyxl
- pytest
- PyInstaller

## 后续扩展方向

- 广吸力范围 SWRC 模型
- 含盐土 SWRC 模型
- 自定义模型导入
- 多物理场耦合模型
- 非饱和土抗剪强度模型