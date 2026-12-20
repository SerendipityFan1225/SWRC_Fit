# SWRC Fit V0.2.0：DE–TRF 优化器实现说明（历史基线）

> 本文记录 V0.2.0 的初始 DE–TRF 实现。V0.3.0 已扩展为统一损失函数与 WLS 目标；当前实现细节以 `ROBUST_WLS_V0.3.0.md` 和源码为准。

## 1. 本次范围

本次仅实现单目标全局—局部混合优化，不包含多目标优化，也未新增 Lu、PDI、Lebeau–Konrad 或自定义模型。

保留原有 Multi-start TRF 作为默认方法，并增加：

- Differential Evolution（DE）全局搜索；
- DE + Trust Region Reflective（TRF）混合优化；
- DE/TRF 分阶段诊断；
- 项目文件与 Excel/CSV 结果记录。

## 2. 优化问题

对给定 SWRC 模型 \(\theta=f(\psi;\mathbf p)\)，仍以含水率方向残差为目标：

\[
 e_i(\mathbf p)=f(\psi_i;\mathbf p)-\theta_i,
 \qquad
 SSE(\mathbf p)=\sum_{i=1}^{N}e_i(\mathbf p)^2.
\]

本次没有改变原有目标函数、残差定义或评价指标。

## 3. 参数空间

DE-based 模式使用 `core.parameters.build_parameter_space()` 生成归一化可行参数空间。自由优化变量位于 \([0,1]\)，通过 `decode()` 映射为物理参数。

因此：

- 固定参数不进入优化向量；
- 物理上下限由模型参数定义和用户设置共同确定；
- 已实现的关联约束（例如 \(\theta_r<\theta_s\)、Durner 的 \(\alpha_2\leq\alpha_1\)、Seki 的中值吸力顺序、RN 连接点约束）由同一个映射函数维护；
- DE 与 TRF 使用完全相同的归一化边界及参数解码。

对于模型未提供有限参数边界的情况，DE 不应在任意无限区间内搜索；应先为模型定义有物理依据的有限边界。

## 4. DE–TRF 流程

1. 检查数据、模型参数、初值和参数约束。
2. 使用 Latin hypercube 初始化 DE 种群，并将模型自动初值作为一个初始候选。
3. DE 执行差分变异、交叉和选择，以当前配置的标量目标代价作为适应度（V0.2.0 时为 SSE；V0.3.0 支持鲁棒损失及 WLS）。
4. 将 DE 最优候选传递给有边界 TRF。
5. DE 与 TRF 使用同一损失函数、`f_scale` 和（如启用）加权残差。
6. 按同一个优化目标代价选择有效候选；原始未加权 SSE 另行报告。

DE 的有限迭代不构成数学意义上的全局最优性证明。若 DE 达到最大迭代次数但已产生有效候选，软件保留候选并在诊断中标记 DE 未满足收敛条件。

## 5. 默认参数

### DE

| 参数 | 默认值 |
|---|---:|
| strategy | `best1bin` |
| popsize | 10（种群规模倍率） |
| maxiter | 200 |
| mutation | `(0.5, 1.0)` |
| recombination | 0.7 |
| tol | `1e-6` |
| atol | 0 |
| init | `latinhypercube` |
| polish | `False` |
| random seed | 42 |

### TRF 精修

| 参数 | 默认值 |
|---|---:|
| method | `trf` |
| x_scale | `jac` |
| max_nfev | 3000 |
| ftol / xtol / gtol | `1e-10` |

## 6. Python 调用

```python
from core.fitting import fit_model

result = fit_model(
    "vg4", suction_kpa, theta,
    optimizer="de_trf",
    random_seed=42,
    de_options={"popsize": 10, "maxiter": 200},
    trf_options={"max_nfev": 3000},
)

print(result.parameters)
print(result.metrics["SSE"])
print(result.de_nfev, result.trf_nfev)
print(result.optimizer_options["selected_stage"])
```

`optimizer` 支持 `multi_start_trf`、`de` 和 `de_trf`。桌面 GUI 当前提供原有 Multi-start TRF 与 DE + TRF 两种选择。

## 7. 结果与项目兼容

`FitResult` 新增 DE/TRF 分阶段状态、迭代数、函数评估次数、DE 最优 SSE 和优化器设置。

V0.2.0 的 `.swrcproj` schema 为 v2。V0.3.0 将 schema 升级为 v3，兼容 schema v1 和 v2，并保存损失函数、鲁棒尺度、权重列和优化诊断。

Excel/CSV 诊断表增加 DE 和 TRF 的阶段信息。DE 模式下不再把多起点次数报告为实际执行次数。

## 8. 已完成验证

- VG4 合成数据参数恢复；
- 固定参数保持不变；
- Durner 参数关联约束；
- 相同随机种子的可重复性；
- DE–TRF 多模型调用；
- schema v1 项目兼容和 schema v2 往返；
- Excel/CSV 诊断导出。

完整测试命令：

```bash
PYTHONPATH=. pytest -q
```
