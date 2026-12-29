"""One continuous mediator or moderator. OLS with a shared complete-case sample."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _fit(x, y):
    df = len(y) - x.shape[1]
    if df <= 0 or np.ptp(y) == 0 or np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("路径模型样本不足、响应恒定或设计矩阵不满秩")
    q, r = np.linalg.qr(x, mode="reduced")
    coef = np.linalg.solve(r, q.T @ y)
    residual = y - x @ coef
    sse = residual @ residual
    sst = np.sum((y - y.mean()) ** 2)
    if not np.isfinite(sse) or sse <= np.finfo(float).eps * sst:
        raise ValueError("路径回归残差退化，不能可靠估计标准误")
    inv = np.linalg.inv(r)
    se = np.sqrt((inv ** 2).sum(axis=1) * sse / df)
    if not np.isfinite(se).all() or np.any(se <= 0):
        raise ValueError("回归标准误无效")
    return coef, se, df, 1 - sse / sst


def _row(term, fit, idx, alpha):
    coef, se, df, r2 = fit
    estimate, error = coef[idx], se[idx]
    t = estimate / error
    bound = stats.t.isf(alpha / 2, df) * error
    return {"term": term, "estimate": estimate, "se": error, "t": t, "df": df, "r_squared": r2,
            "p_value": 2 * stats.t.sf(abs(t), df), "confidence": 1 - alpha,
            "ci_low": estimate - bound, "ci_high": estimate + bound}


def moderation(df, p, design):
    x, y, m = df[[p["x"], p["y"], p["moderator"]]].to_numpy(float).T
    controls = p.get("covariates", [])
    mx, mm = x.mean(), m.mean()
    x, m = x - mx, m - mm
    model = np.column_stack([np.ones(len(x)), x, m, x * m, df[controls].to_numpy(float)])
    fit = _fit(model, y)
    names = ["intercept", p["x"], p["moderator"], "interaction", *controls]
    roles = ["intercept", "x", "moderator", "interaction", *(["covariate"] * len(controls))]
    rows = [dict(_row(term, fit, i, design["alpha"]), role=roles[i]) for i, term in enumerate(names)]
    return {"rows": rows, "tables": {"centering": [{"x_mean": mx, "moderator_mean": mm}]},
            "warnings": ["主效应对应另一变量的样本均值。交互项为两个中心化变量的乘积。"]}


def mediation(df, p, design):
    x, y, m = df[[p["x"], p["y"], p["mediator"]]].to_numpy(float).T
    base = np.column_stack([np.ones(len(x)), x, df[p.get("covariates", [])].to_numpy(float)])
    full = np.column_stack([base, m])
    first, second, total = _fit(base, m), _fit(full, y), _fit(base, y)
    alpha = design["alpha"]
    rows = [_row("a", first, 1, alpha), _row("b", second, -1, alpha),
            _row("direct", second, 1, alpha), _row("total", total, 1, alpha)]
    draws = p.get("n_bootstrap", 2000)
    seed = p.get("seed", design["seed"])
    rng = np.random.default_rng(seed)
    products = []
    for _ in range(draws):
        take = rng.integers(len(x), size=len(x))
        a, _, r1, _ = np.linalg.lstsq(base[take], m[take], rcond=None)
        b, _, r2, _ = np.linalg.lstsq(full[take], y[take], rcond=None)
        if r1 == base.shape[1] and r2 == full.shape[1] and np.isfinite(a[1] * b[-1]):
            products.append(a[1] * b[-1])
    if len(products) < 0.95 * draws or np.ptp(products) == 0:
        raise ValueError("Bootstrap 有效重采样不足 95% 或间接效应分布退化")
    low, high = np.quantile(products, [alpha / 2, 1 - alpha / 2])
    rows.append({"term": "indirect", "estimate": first[0][1] * second[0][-1],
                 "ci_low": low, "ci_high": high, "confidence": 1 - alpha, "seed": seed,
                 "interval": "percentile", "n_bootstrap": draws, "valid_draws": len(products)})
    notes = ["单中介线性回归使用相同协变量。间接效应为 a×b，按独立观测行重采样，因果解释需要额外设计依据。"]
    if draws != len(products):
        notes.append(f"排除 {draws - len(products)} 次不可估计的重采样")
    return {"rows": rows, "warnings": notes}
