# SWRC Fit
## Classic Soil-Water Retention Curve Multi-Model Fitting Software

**SWRC Fit** is a scientific desktop application for soil-water retention curve (SWRC) modeling, nonlinear parameter estimation, model evaluation, comparison, and visualization.

基于 Python 和 PySide6 开发的经典土水特征曲线（SWRC）多模型参数拟合、模型评价与可视化科研软件。

---

## 1. Project Overview | 项目简介

SWRC Fit is designed to provide researchers and geotechnical engineers with an integrated tool for analyzing soil-water retention characteristics.

The software supports multiple classical SWRC models, nonlinear parameter optimization, model comparison, statistical evaluation, and scientific visualization.

本软件旨在为岩土工程、土壤物理及非饱和土力学研究提供统一的土水特征曲线分析平台，实现实验数据处理、模型参数反演、模型评价与科研绘图的一体化操作。

**Project Information**

| Item | Description |
|---|---|
| Software | SWRC Fit |
| Category | Scientific Research Software |
| Application | Soil-Water Retention Curve Analysis |
| Programming Language | Python |
| GUI Framework | PySide6 |
| Platform | Windows |
| Current Public Release | V0.1.0 |
| Development Version | V1.0 (In Development) |

---

## 2. Model Library | 模型库

The software incorporates the following classical soil-water retention models:

软件目前包含以下经典土水特征曲线模型：

1. **Brooks–Corey Model**
2. **van Genuchten Model (Four-Parameter)**
3. **van Genuchten Model (Five-Parameter)**
4. **Kosugi Model**
5. **Fredlund–Xing Model**
6. **Durner Bimodal van Genuchten Model**
7. **Seki Bimodal Lognormal Model**
8. **Tyler–Wheatcraft Fractal Model**
9. **Gardner Model**
10. **Rossi–Nimmo Model**

The model library is designed to support systematic comparison of different mathematical descriptions of soil-water retention behavior.

模型库旨在支持不同数学模型对土水特征曲线的描述与参数反演，为不同土体及不同吸力范围下的模型适用性评价提供工具。

---

## 3. Main Features | 主要功能

### Experimental Data Processing | 实验数据处理

- Experimental SWRC data import.
- Data validation and preprocessing.
- Water content unit conversion.
- Soil suction unit conversion.

### Model Fitting | 模型拟合

- Single-model nonlinear parameter fitting.
- Multi-model fitting and comparison.
- Parameter constraints and optimization.
- Model-specific parameter settings.

### Model Evaluation | 模型评价

- Statistical evaluation of fitting performance.
- Multi-model comparison and ranking.
- Residual analysis.
- Fitting curve visualization.

### Data Export and Project Management | 数据导出与项目管理

- Fitting parameter export.
- Scientific figure export.
- Excel and CSV data export.
- Project saving and restoration.

---

## 4. Development Environment | 开发环境

The software is developed using the following Python ecosystem:

| Component | Technology |
|---|---|
| Programming Language | Python 3.13 |
| GUI Framework | PySide6 |
| Numerical Computation | NumPy |
| Scientific Optimization | SciPy |
| Data Processing | pandas |
| Scientific Visualization | Matplotlib |
| Excel Processing | openpyxl |
| Automated Testing | pytest |
| Windows Packaging | PyInstaller |

---

## 5. Download and Installation | 下载与安装

### Windows

The Windows standalone release is available from the GitHub Releases page.

**Download:**

https://github.com/SerendipityFan1225/SWRC_Fit/releases

Installation procedure:

1. Open the GitHub Releases page.
2. Download the latest Windows ZIP package.
3. Extract the ZIP archive.
4. Launch the application using the executable provided in the extracted package.

Windows 用户可以按照以下步骤使用：

1. 进入 GitHub Releases 页面。
2. 下载 Windows ZIP 软件包。
3. 解压压缩文件。
4. 运行解压目录中的软件启动程序。

---

## 6. Development Roadmap | 后续开发计划

The following features are planned for future development:

未来计划逐步扩展以下研究功能：

- Extended-range SWRC models.
- Soil-water retention models for saline soils.
- Custom model import and integration.
- Multi-physics coupled models.
- Unsaturated soil shear strength models.

具体包括：

- 广吸力范围土水特征曲线模型。
- 含盐土土水特征曲线模型。
- 用户自定义模型导入与集成。
- 多物理场耦合模型。
- 非饱和土抗剪强度模型。

These features represent future development directions and should not be interpreted as currently released functionality.

---

## 7. Version History | 版本历史

| Version | Status | Description |
|---|---|---|
| V0.1.0 | Released | Initial public Windows release |
| V0.2.0 | Development | Model fitting and optimization improvements |
| V0.3.0 | Development | Robust WLS optimization and related improvements |
| V0.5.0 | Development | Custom models and GUI improvements |
| V1.0 | Planned | Integrated and improved software release |

---

## 8. Contributions and Feedback | 贡献与反馈

Suggestions, bug reports, and feature requests are welcome.

Researchers and developers interested in soil-water retention modeling are welcome to participate in improving SWRC Fit.

欢迎从事非饱和土力学、土壤物理、岩土工程及相关领域的科研人员提出建议、反馈问题，并参与软件功能完善。

Please use the GitHub Issues page to report problems or submit suggestions:

https://github.com/SerendipityFan1225/SWRC_Fit/issues

---

## 9. Author | 作者

**SWRC Fit Development Team**

GitHub: https://github.com/SerendipityFan1225

Project Repository: https://github.com/SerendipityFan1225/SWRC_Fit

---

## 10. License | 软件许可证

License information will be provided after the project license has been formally determined.

软件许可证将在正式确定开源协议后补充。
