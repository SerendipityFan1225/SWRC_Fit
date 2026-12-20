# SWRC Fit

**Soil-Water Retention Curve Fitting and Analysis Software**

**土水特征曲线多模型拟合与分析软件**

A scientific desktop application for soil-water retention curve (SWRC) modeling, parameter optimization, model evaluation, and scientific visualization.

面向岩土工程、非饱和土力学和土壤物理研究的土水特征曲线建模、参数优化、模型评价与科研可视化软件。

[Latest Release / 最新版本下载](https://github.com/SerendipityFan1225/SWRC_Fit/releases/latest) · [All Releases / 历史版本](https://github.com/SerendipityFan1225/SWRC_Fit/releases) · [Issues / 问题反馈](https://github.com/SerendipityFan1225/SWRC_Fit/issues)

---

## 1. Project Overview | 项目简介

SWRC Fit is a Python-based scientific desktop application developed for the fitting, evaluation, comparison, and visualization of soil-water retention curves.

The project aims to provide a unified and extensible computational platform for soil-water retention modeling, nonlinear parameter estimation, and the evaluation of different mathematical models.

SWRC Fit 是基于 Python 和 PySide6 开发的土水特征曲线多模型拟合与分析软件，旨在为岩土工程、非饱和土力学及土壤物理研究提供统一、可扩展的科研计算平台。

软件集成实验数据处理、非线性参数反演、参数约束、模型评价、模型比较及科研绘图等功能，并将持续扩展模型库、优化算法和物理机制分析功能。

| Item / 项目 | Description / 说明 |
|---|---|
| Software / 软件名称 | SWRC Fit |
| Current Public Release / 当前公开版本 | v0.3.0 |
| Application / 应用领域 | Geotechnical Engineering, Unsaturated Soil Mechanics, Soil Physics |
| Programming Language / 编程语言 | Python |
| GUI Framework / 图形界面 | PySide6 |
| Platform / 运行平台 | Windows x64 |
| Project Status / 项目状态 | Active Development / 持续开发 |

---

## 2. Model Library | 模型库

### Classical SWRC Models | 经典土水特征曲线模型

The current public release (v0.3.0) includes ten classical soil-water retention models.

当前公开版本 v0.3.0 包含以下十种经典土水特征曲线模型。

| ID | Model | 模型名称 |
|---|---|---|
| VG4 | van Genuchten (4 parameters) | van Genuchten 四参数模型 |
| VG5 | van Genuchten (5 parameters) | van Genuchten 五参数模型 |
| BC | Brooks–Corey | Brooks–Corey 模型 |
| GARDNER | Gardner | Gardner 模型 |
| KOSUGI | Kosugi | Kosugi 对数正态模型 |
| FX | Fredlund–Xing | Fredlund–Xing 模型 |
| TW | Tyler–Wheatcraft | Tyler–Wheatcraft 分形模型 |
| RN | Rossi–Nimmo | Rossi–Nimmo 模型 |
| DURNER | Durner Bimodal VG | Durner 双峰 VG 模型 |
| SEKI | Seki Bimodal Lognormal | Seki 双峰对数正态模型 |

### Extended Model Library | 扩展模型库

Additional models have been introduced in local development versions and will become publicly available in subsequent releases.

以下模型已经在本地开发版本中引入，将随对应版本正式发布。

| Model | Description | Introduced in |
|---|---|---|
| PDI-VG | Capillary and non-capillary water retention | v0.4.0 |
| Lu (2016) | Generalized soil-water retention model | v0.4.0 |
| Lebeau–Konrad (2010) | Full-range water retention model | v0.4.0 |
| Custom Models | User-defined mathematical SWRC models | v0.5.0 |

The availability of each model depends on the installed software version.

具体模型的可用性以各版本实际发布的功能为准。

---

## 3. Main Features | 主要功能

### 3.1 Experimental Data Processing | 实验数据处理

- CSV and Excel experimental data import.
- Experimental data validation and preprocessing.
- Soil suction unit conversion.
- Water content unit conversion.

支持 CSV 和 Excel 数据导入、实验数据校验与预处理、吸力单位转换及含水率单位转换。

### 3.2 Model Fitting and Optimization | 模型拟合与优化

- Nonlinear least-squares fitting.
- Single-model and multi-model fitting.
- Parameter initialization.
- Parameter bounds and constraints.
- Fixed parameter settings.
- Multi-start optimization.
- Differential Evolution (DE) global optimization (v0.2.0).
- Differential Evolution and Trust Region Reflective (DE–TRF) hybrid optimization (v0.2.0).
- Extended optimization diagnostics (v0.2.0).
- Robust loss functions: Soft-L1, Huber, and Cauchy (v0.3.0).
- Weighted Least Squares (WLS) (v0.3.0).
- Weighted robust fitting, including WLS + Soft-L1 (v0.3.0).
- Robust global–local hybrid optimization (v0.3.0).

支持非线性最小二乘拟合、单模型及多模型拟合、参数初值设置、参数上下限约束、固定参数及多起点优化。v0.2.0 新增差分进化（DE）全局优化、差分进化与信赖域反射（DE–TRF）混合优化及扩展优化诊断功能。v0.3.0 新增 Soft-L1、Huber 和 Cauchy 鲁棒损失函数、加权最小二乘（WLS）、加权鲁棒拟合（包括 WLS + Soft-L1）及鲁棒全局–局部混合优化。

Additional global and local optimization algorithms have been implemented in later local versions and will become publicly available in subsequent releases.

更多全局优化和局部优化算法已经在后续本地版本中开发，将随对应版本发布。

### 3.3 Model Evaluation | 模型评价

- Statistical evaluation of fitting performance.
- Multi-model comparison and ranking.
- Residual analysis.
- Comparison of fitted parameters.

支持拟合效果的统计评价、多模型比较与排名、残差分析及拟合参数比较。

### 3.4 Scientific Visualization | 科研绘图

- Soil-water retention curve visualization.
- Multi-model fitting curve comparison.
- Residual plots.
- Linear and logarithmic axis settings.
- Scientific figure export.

支持土水特征曲线绘制、多模型拟合曲线对比、残差分析、线性与对数坐标设置以及科研图件导出。

### 3.5 Data Export and Project Management | 数据导出与项目管理

- Excel and CSV result export.
- Fitted parameter export.
- Figure export.
- Project saving and restoration.

支持拟合结果、模型参数及科研图件导出，并提供项目保存与恢复功能。

---

## 4. Download and Installation | 下载与安装

### Windows Portable Version | Windows 免安装版本

The Windows portable version is available from GitHub Releases.

Windows 免安装版本可通过 GitHub Releases 下载。

**[Download the Latest Release / 下载最新版本](https://github.com/SerendipityFan1225/SWRC_Fit/releases/latest)**

Current public release / 当前公开版本：**v0.3.0**

- [Windows x64 portable ZIP / Windows x64 免安装压缩包](https://github.com/SerendipityFan1225/SWRC_Fit/releases/download/v0.3.0/SWRC_Fit_v0.3.0_Windows_x64.zip)
- [v0.3.0 Release Notes / v0.3.0 版本说明](https://github.com/SerendipityFan1225/SWRC_Fit/releases/tag/v0.3.0)

SHA256 (v0.3.0 Windows x64 ZIP):

```text
12e44324e67f34cda2d96936d6646176f0b2e6b0e4795be844a637e818caa65b
```

### Installation Instructions | 使用方法

1. Open the GitHub Releases page.
2. Download the Windows ZIP package.
3. Extract the entire ZIP archive.
4. Open the extracted folder.
5. Double-click `SWRC_Fit.exe` to start the software.

中文使用步骤：

1. 打开 GitHub Releases 页面。
2. 在 Assets 区域下载 Windows ZIP 软件包。
3. 将压缩包完整解压至本地文件夹。
4. 打开解压后的软件目录。
5. 双击 `SWRC_Fit.exe` 启动软件。

The portable Windows release does not require a separate Python installation.

Windows 便携版本无需额外安装 Python、Anaconda 或相关 Python 依赖库。

### Important Notes | 注意事项

- Extract all files before launching the application.
- Do not move the executable independently of its supporting files.
- Do not delete the `_internal` directory.
- Back up experimental data and project files before upgrading.
- The application is currently distributed without a Windows digital signature.

请完整解压软件，不要单独移动 EXE 文件或删除 `_internal` 文件夹。升级软件前建议备份实验数据及项目文件。当前软件尚未进行 Windows 数字签名。

---

## 5. Basic Workflow | 基本使用流程

**Experimental Data → Model Selection → Parameter Settings → Model Fitting → Model Evaluation → Scientific Plotting → Result Export**

**实验数据 → 模型选择 → 参数设置 → 模型拟合 → 模型评价 → 科研绘图 → 结果导出**

The basic workflow consists of importing experimental SWRC data, selecting appropriate models, configuring parameters, performing nonlinear fitting, comparing model performance, and exporting the results.

用户可以导入实验数据，根据研究对象选择相应的 SWRC 模型，设置模型参数与约束条件，完成参数拟合、模型比较及结果导出。

---

## 6. Source Code and Development Environment | 源码与开发环境

### Development Environment | 开发环境

| Component | Technology |
|---|---|
| Programming Language | Python 3.13 |
| Graphical User Interface | PySide6 |
| Numerical Computation | NumPy |
| Scientific Optimization | SciPy |
| Data Processing | pandas |
| Scientific Visualization | Matplotlib |
| Excel Processing | openpyxl |
| Automated Testing | pytest |
| Windows Packaging | PyInstaller |

### Run from Source | 从源码运行

Clone the repository:

```bash
git clone https://github.com/SerendipityFan1225/SWRC_Fit.git
cd SWRC_Fit
```

Create a virtual environment:

```bash
python -m venv .venv
```

Install dependencies on Windows:

```bash
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the application:

```bash
.\.venv\Scripts\python.exe main.py
```

Run automated tests:

```bash
.\.venv\Scripts\python.exe -m pytest -q
```

For specific historical versions, please download or check out the corresponding Git tag.

如需运行历史版本，请下载对应版本的源码或切换至相应 Git 标签。

---

## 7. Released Versions | 正式发布版本

Only versions officially published on GitHub Releases are listed in this section.

本部分仅记录已经通过 GitHub Releases 正式公开发布的软件版本。

| Version | Status | Main Features | Download |
|---|---|---|---|
| v0.3.0 | Released (Latest) | Robust loss functions, weighted least squares (WLS), and weighted robust fitting | [Download](https://github.com/SerendipityFan1225/SWRC_Fit/releases/tag/v0.3.0) |
| v0.2.0 | Released | DE global optimization, DE–TRF hybrid optimization, and extended optimization diagnostics | [Download](https://github.com/SerendipityFan1225/SWRC_Fit/releases/tag/v0.2.0) |
| v0.1.0 | Released | Initial SWRC fitting platform with 10 classical models | [Download](https://github.com/SerendipityFan1225/SWRC_Fit/releases/tag/v0.1.0) |

### v0.3.0 — Robust Optimization and Weighted Least Squares | 鲁棒优化与加权最小二乘

- Soft-L1 loss.
- Huber loss.
- Cauchy loss.
- Robust global–local hybrid optimization.
- Weighted Least Squares (WLS).
- Weighted robust fitting, including WLS + Soft-L1.

新增 Soft-L1、Huber 和 Cauchy 鲁棒损失函数、加权最小二乘（WLS）、加权鲁棒拟合（包括 WLS + Soft-L1），并完善鲁棒全局–局部混合优化方法。

Release validation / 发布验收：

- 176 automated tests and 45 subtests passed.
- Windows x64 executable build and automated self-test passed.
- Manual application acceptance and download-and-run verification completed.

已完成 176 项自动化测试及 45 项子测试、Windows x64 EXE 打包与自动自检、软件使用验收及公开发布包下载运行验收。

### v0.2.0 — Global–Local Hybrid Optimization | 全局–局部混合优化

- Differential Evolution (DE).
- DE–TRF hybrid optimization.
- Extended optimization diagnostics.

差分进化全局优化与信赖域反射局部优化相结合的混合拟合算法。

Automated tests, application operation, result export, and installation-free Windows package download and execution have been verified.

已完成自动化测试、软件运行、结果导出及 Windows 免安装版本下载运行验收。

For the complete release history, please visit:

[GitHub Releases](https://github.com/SerendipityFan1225/SWRC_Fit/releases)

---

## 8. Development Versions | 本地开发版本

The following versions have been developed locally but have not yet been officially published on GitHub.

以下版本已在本地完成相应功能开发，目前尚未正式公开发布。

| Version | Main Development | Status |
|---|---|---|
| v0.3.1 | Extended global and local optimization algorithms | Windows Build Validated |
| v0.4.0 | Extended full-range SWRC model library | Pending Release |
| v0.5.0 | User-defined SWRC model system and GUI integration improvements | Windows Build Validated |

### Version Development Summary | 版本开发内容

**v0.3.1 — Extended Optimization Algorithms**

- Extended global and local optimization algorithms.
- Differential Evolution.
- Dual Annealing.
- Particle Swarm Optimization.
- Improved optimization configuration and diagnostics.

扩展全局优化和局部优化算法体系，完善算法设置及诊断信息。

**v0.4.0 — Full-Range SWRC Models**

- PDI-VG model.
- Lu (2016) generalized SWRC model.
- Lebeau–Konrad (2010) model.
- Extended modeling of capillary and adsorptive water retention.

扩展全吸力范围土水特征曲线模型，考虑毛细作用及吸附作用。

**v0.5.0 — Custom Model System**

- User-defined mathematical SWRC models.
- Custom parameter definitions.
- Parameter initialization and bounds.
- Mathematical expression validation.
- Custom model integration with existing fitting workflows.
- GUI integration improvements.

增加用户自定义土水特征曲线模型系统，实现数学表达式、模型参数及约束条件的自定义，并与已有拟合算法集成。

---

## 9. Development Roadmap | 未来开发计划

Future development will focus on extending the physical modeling capabilities, numerical optimization methods, and scientific analysis functions of SWRC Fit.

未来将重点扩展软件的物理模型体系、数值优化方法及科研分析功能。

### Soil-Water Retention Models | 土水特征曲线模型

- Additional full-range SWRC models.
- Capillary, adsorptive, and cavitation-related retention mechanisms.
- Soil-water retention models for saline soils.
- SWRC hysteresis models.

更多全吸力范围模型、毛细与吸附及空化机制、含盐土 SWRC 模型及土水特征曲线滞回模型。

### Optimization and Parameter Estimation | 优化与参数反演

- Multi-objective optimization.
- Low- and high-suction fitting balance.
- Parameter sensitivity analysis.
- Parameter uncertainty and confidence interval estimation.
- Model identifiability analysis.

多目标优化、低吸力与高吸力区间拟合平衡、参数敏感性分析、参数不确定性及模型参数可辨识性分析。

### Soil Suction Analysis | 土吸力分析

- Total suction models.
- Matric suction models.
- Osmotic suction models.
- Effects of pore-water salinity on water retention.

总吸力、基质吸力、渗透吸力模型及孔隙水盐浓度对土体持水特性的影响。

### Unsaturated Soil Mechanics | 非饱和土力学

- Suction stress characteristic curves.
- Effective stress models.
- Unsaturated soil shear strength models.
- Multi-physics coupled models.

吸应力特征曲线、有效应力模型、非饱和土抗剪强度模型及多物理场耦合模型。

### Scientific Research Tools | 科研辅助工具

- Batch fitting of experimental datasets.
- Advanced statistical model comparison.
- Publication-quality scientific figures.
- Reproducible computational workflows.
- Extended documentation and benchmark datasets.

批量拟合、模型统计比较、论文级科研绘图、可复现计算流程及标准验证数据集。

**Note:** These features represent future development directions and are not necessarily available in the current public release.

以上内容为未来开发方向，不代表当前公开版本已经具备相关功能。具体实现与发布时间以正式 Release 为准。

---

## 10. Scientific Applications | 科研应用领域

SWRC Fit is intended for research and educational applications in:

- Unsaturated soil mechanics.
- Geotechnical engineering.
- Soil physics.
- Soil-water retention characterization.
- Soil suction and hydraulic behavior.
- Environmental geotechnics.

软件主要面向非饱和土力学、岩土工程、土壤物理、土体持水特性、土吸力及水力特性、环境岩土工程等研究领域。

Fitted parameters and model predictions should be interpreted in accordance with the assumptions, physical meanings, experimental conditions, and applicable ranges of each model.

拟合参数及模型预测结果应结合模型假设、参数物理意义、实验条件及模型适用范围进行分析。

A high statistical goodness of fit does not necessarily imply physical validity.

较高的统计拟合精度并不必然意味着模型具有合理的物理意义。

---

## 11. Contributions and Feedback | 贡献与反馈

Bug reports, feature requests, scientific discussions, and suggestions for model improvement are welcome.

欢迎岩土工程、非饱和土力学、土壤物理及相关研究领域的科研人员提出软件使用反馈、模型改进建议及科研合作建议。

Please submit feedback through:

[GitHub Issues](https://github.com/SerendipityFan1225/SWRC_Fit/issues)

If you report a problem, please include the software version, operating system, relevant data format, error information, and steps to reproduce the issue whenever possible.

反馈问题时，建议提供软件版本、操作系统、数据格式、错误信息及问题复现步骤。

---

## 12. Citation | 软件引用

If SWRC Fit is used in academic research, please acknowledge the software and specify the version used.

如果在科研工作或学术论文中使用 SWRC Fit，请注明软件名称、使用版本及项目地址。

Suggested software reference (v0.3.0 example; replace the version with the version actually used):

建议引用格式（以 v0.3.0 为例，实际引用应注明所使用的版本）：

SerendipityFan1225. SWRC Fit: Soil-Water Retention Curve Fitting and Analysis Software. Version 0.3.0. GitHub.

https://github.com/SerendipityFan1225/SWRC_Fit

Formal citation metadata will be provided in future updates.

后续将进一步完善正式的软件引用信息。

---

## 13. Developer | 开发者

**Developer / 开发者:** SerendipityFan1225

**GitHub Profile:**

https://github.com/SerendipityFan1225

**Project Repository:**

https://github.com/SerendipityFan1225/SWRC_Fit

**Software Downloads:**

https://github.com/SerendipityFan1225/SWRC_Fit/releases

---

## 14. License | 软件许可证

The software license is currently under consideration. A formal license will be provided after the licensing terms have been determined.

软件许可证正在确定中，正式授权条款将在后续更新中补充。

Public access to the source code does not automatically grant unrestricted permission to modify or redistribute the software. Third-party components remain subject to their respective licenses.

源代码公开访问并不意味着自动授予不受限制的修改及再分发权限。第三方依赖库遵循各自的许可协议。

---

**SWRC Fit — Scientific Modeling, Optimization, and Analysis of Soil-Water Retention Curves.**

**持续面向非饱和土力学与岩土工程科研需求进行开发和完善。**
