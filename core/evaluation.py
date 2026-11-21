"""SWRC 模型拟合评价模块。"""

import numpy as np


def calculate_metrics(observed, predicted, n_params):
    """计算普通最小二乘拟合的评价指标。"""

    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    # 检查数据合法性
    if (
        observed.ndim != 1
        or observed.shape != predicted.shape
        or observed.size == 0
        or not np.all(np.isfinite(observed))
        or not np.all(np.isfinite(predicted))
    ):
        raise ValueError("实测值与预测值格式不正确。")

    if not isinstance(n_params, (int, np.integer)) or n_params < 0:
        raise ValueError("模型参数数量必须为非负整数。")

    N = observed.size

    # 残差：预测值减去实测值
    residuals = predicted - observed

    # 残差平方和
    sse = float(np.sum(residuals ** 2))

    # 总平方和
    sst = float(
        np.sum((observed - np.mean(observed)) ** 2)
    )

    # 决定系数
    r2 = 1.0 - sse / sst if sst > 0 else None

    # 均方根误差
    rmse = float(np.sqrt(sse / N))

    # 平均绝对误差
    mae = float(np.mean(np.abs(residuals)))

    # 平均偏差
    mbe = float(np.mean(residuals))

    # 计入误差方差参数
    K = n_params + 1

    aic = None
    aicc = None
    bic = None
    aic_swrc = None

    # 信息准则
    if sse > 0:

        likelihood_term = N * (
            np.log(sse) - np.log(N)
        )

        aic = float(
            likelihood_term + 2 * K
        )

        bic = float(
            likelihood_term + K * np.log(N)
        )

        # SWRC Fit 的 AIC 计算口径
        aic_swrc = float(
            likelihood_term + 2 * n_params
        )

        # 小样本修正 AIC
        if N > K + 1:

            aicc = float(
                aic
                + 2 * K * (K + 1)
                / (N - K - 1)
            )

    return {
        "N": int(N),
        "n_params": int(n_params),
        "R2": r2,
        "SSE": sse,
        "RMSE": rmse,
        "MAE": mae,
        "MBE": mbe,
        "AIC": aic,
        "AICc": aicc,
        "BIC": bic,
        "AIC_SWRC": aic_swrc,
    }