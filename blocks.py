import numpy as np, pandas as pd


def intervals(L, vals, methods, block, family):
    # Shared circular blocks across all regions/models. Separate MAE/RMSE families.
    from threadpoolctl import threadpool_limits

    rng = np.random.default_rng(20261210)
    matrix = np.nan_to_num(L).reshape(344, -1)

    def gain(x):
        return (100 * (1 - x[:, :, :1, :] / x[:, :, 1:, :])).mean(axis=1)

    point = gain(vals[None])[0]
    draws = []
    with threadpool_limits(2):
        for _ in range(100):
            start = rng.integers(344, size=(200, (344 + block - 1) // block, 1))
            ix = ((start + np.arange(block)) % 344).reshape(200, -1)[:, :344]
            weights = (
                np.bincount(
                    (ix + np.arange(200)[:, None] * 344).ravel(), minlength=200 * 344
                )
                .reshape(200, 344)
                .astype(float)
            )
            x = (weights @ matrix).reshape(200, 49, len(methods), 2)
            if family != "mse":
                x[:, :, :, 1] = np.sqrt(x[:, :, :, 1])
            draws.append(gain(x))
    boot = np.concatenate(draws)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    p = (1 + (abs(boot - point) >= abs(point)).sum(0)) / 20001
    rows = []
    for j, metric in enumerate(["MAE", "MSE" if family == "mse" else "RMSE"]):
        order = np.argsort(p[: (10 if family == "main" else 3), j])
        adjusted = p[:, j].copy()
        adjusted[order] = np.minimum(
            1, np.maximum.accumulate(p[order, j] * np.arange(len(order), 0, -1))
        )
        for k, method in enumerate(methods[1:]):
            wins = int((vals[:, 0, j] < vals[:, k + 1, j]).sum())
            rows.append(
                [
                    method,
                    metric,
                    point[k, j],
                    lo[k, j],
                    hi[k, j],
                    wins,
                    p[k, j],
                    adjusted[k] if method != "raw" else None,
                ]
            )
    return pd.DataFrame(
        rows, columns="reference metric gain ci_low ci_high wins p holm".split()
    )
