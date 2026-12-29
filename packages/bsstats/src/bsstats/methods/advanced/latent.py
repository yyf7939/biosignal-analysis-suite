"""Factor and multivariate models with synthetic, non-executable backend labels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _standardize(df, columns):
    x = df[columns].to_numpy(float)
    centered = x - x.mean(axis=0)
    if len(x) <= len(columns) or np.linalg.matrix_rank(centered) != len(columns):
        raise ValueError("样本数不足或变量恒定、线性相关，中心化矩阵不满列秩")
    z = centered / centered.std(axis=0, ddof=1)
    if not np.isfinite(z).all():
        raise ValueError("变量无法标准化")
    return z


def _positive(matrix, name):
    if (not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != matrix.shape[0]
            or np.linalg.eigvalsh(matrix).min() <= 0):
        raise ValueError(f"{name} 奇异或非正定，无法交付")


def efa(df, p, design):
    from sklearn.decomposition import FactorAnalysis

    names, k = p["columns"], p["factors"]
    z = _standardize(df, names)
    rotation = "varimax" if k > 1 else None
    model = FactorAnalysis(n_components=k, svd_method="lapack", rotation=rotation,
                           max_iter=2000, tol=1e-5, random_state=0)
    model.fit(z)
    loadings = model.components_.T
    if (model.n_iter_ >= model.max_iter or not np.isfinite(model.loglike_[-1])
            or not np.isfinite(loadings).all() or np.linalg.matrix_rank(loadings) < k
            or not np.isfinite(model.noise_variance_).all() or np.any(model.noise_variance_ <= 1e-8)):
        raise ValueError("因子模型未收敛、秩不足或独特方差接近零")
    # Project the diagonal uniqueness derivatives onto the orthogonal
    # complement of the loading space. Their Gram matrix is P .* P.
    q, _ = np.linalg.qr(loadings, mode="reduced")
    projector = np.eye(len(names)) - q @ q.T
    if np.linalg.matrix_rank(projector ** 2) != len(names):
        raise ValueError("载荷与独特方差不能局部区分，请减少因子或检查指标")
    rows = []
    for i, name in enumerate(names):
        row = {"indicator": name, "uniqueness": model.noise_variance_[i],
               "communality": loadings[i] @ loadings[i]}
        row.update({f"factor_{j+1}": v for j, v in enumerate(loadings[i])})
        rows.append(row)
    diagnostics = {"iterations": model.n_iter_, "log_likelihood": model.loglike_[-1],
                   "rotation": rotation, "factors": k, "estimator": "ML"}
    return {"rows": rows, "tables": {"fit": [diagnostics]},
            "warnings": ["对标准化变量拟合指定数量的因子。因子顺序与符号需结合载荷解释。"]}


def cfa(df, p, design):
    from semopy import Model

    factors = p["factors"]
    names = [col for items in factors.values() for col in items]
    z = _standardize(df, names)
    observed = {name: f"x{i}" for i, name in enumerate(names)}
    latent = {name: f"f{i}" for i, name in enumerate(factors)}
    labels = {code: name for name, code in {**observed, **latent}.items()}
    equations = [latent[factor] + " =~ " + " + ".join(observed[col] for col in items)
                 for factor, items in factors.items()]
    model = Model("\n".join(equations))
    result = model.fit(pd.DataFrame(z, columns=list(observed.values())), obj="MLW")
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("CFA 最大似然模型未收敛")
    # Check before requesting standard errors so no pseudoinverse hides non-identification.
    _positive(model.mx_psi, "潜变量协方差")
    _positive(model.mx_theta, "指标残差协方差")
    _positive(model.calc_fim(), "CFA 信息矩阵")
    sigma = model.calc_sigma()[0]
    _positive(sigma, "模型隐含协方差")
    free = len(model.param_vals)
    dof = len(names) * (len(names) + 1) // 2 - free
    if dof < 0:
        raise ValueError("CFA 模型参数过多")
    rows = []
    for param in model.inspect().to_dict("records"):
        estimate = float(param["Estimate"])
        if not np.isfinite(estimate):
            raise ValueError("CFA 参数估计无效")
        row = {"left": labels[param["lval"]], "operator": param["op"],
               "right": labels[param["rval"]], "estimate": estimate}
        if param["Std. Err"] != "-":
            se, zval, prob = (float(param[k]) for k in ("Std. Err", "z-value", "p-value"))
            if se <= 0 or not np.isfinite([se, zval, prob]).all():
                raise ValueError("CFA 参数推断不可用")
            row.update(se=se, z=zval, p_value=prob)
        else:
            row.update(fixed=True)
        rows.append(row)
    notes = ["按标准化观测变量拟合相关因子模型，每个潜变量首项载荷固定为 1，不允许交叉载荷。"]
    if dof == 0:
        notes.append("恰好识别模型不能用整体拟合检验评估结构")
    return {"rows": rows, "tables": {"fit": [{"estimator": "MLW", "objective": result.fun,
            "df": dof, "free_parameters": free, "converged": True}]}, "warnings": notes}


def manova(df, p, design):
    from statsmodels.multivariate.manova import MANOVA

    y = _standardize(df, p["outcomes"])
    groups, levels = pd.factorize(df[p["group"]])
    k = len(levels)
    if k < 2 or np.bincount(groups).min() < 2:
        raise ValueError("MANOVA 至少需要两个组且每组至少两次独立观测")
    if len(df) - k < y.shape[1]:
        raise ValueError("MANOVA 残差自由度不足")
    indicators = np.eye(k)[groups]
    means = (indicators.T @ y) / np.bincount(groups)[:, None]
    residuals = y - means[groups]
    _positive(residuals.T @ residuals, "组内残差平方和与交叉乘积矩阵")
    # Contrast each group with the first, testing all outcome means jointly.
    contrast = np.eye(k)[1:] - np.eye(k)[0]
    result = MANOVA(y, indicators).mv_test([("group", contrast)])
    table = result.results["group"]["stat"]
    rows = []
    for name, record in table.iterrows():
        values = record[["Value", "Num DF", "Den DF", "F Value", "Pr > F"]].to_numpy(float)
        if not np.isfinite(values).all() or min(values[1:3]) <= 0:
            raise ValueError("MANOVA 多变量检验统计量或自由度无效")
        rows.append({"test": str(name), "statistic": values[0], "df_num": values[1],
                     "df_den": values[2], "F": values[3], "p_value": values[4]})
    counts = [{"group": label, "group_n": int(n)} for label, n in zip(levels, np.bincount(groups))]
    return {"rows": rows, "tables": {"groups": counts},
            "warnings": ["各检验针对同一组间总体假设。请核对组内协方差同质性和多元正态性。"]}


def cca(df, p, design):
    left, right = p["x_columns"], p["y_columns"]
    if len(df) <= len(left) + len(right):
        raise ValueError("样本量不足，会产生由维度导致的虚假完美典型相关")
    _standardize(df, left + right)
    x, y = _standardize(df, left), _standardize(df, right)
    qx, rx = np.linalg.qr(x, mode="reduced")
    qy, ry = np.linalg.qr(y, mode="reduced")
    a, r, bt = np.linalg.svd(qx.T @ qy, full_matrices=False)
    k = p.get("components", 1)
    if r[k - 1] < 1e-12 or np.any(np.abs(np.diff(r[:k + 1])) < 1e-12):
        raise ValueError("典型相关根重复或接近零，所选典型权重不唯一")
    rows = [{"component": i + 1, "estimate": float(np.clip(value, 0., 1.))}
            for i, value in enumerate(r[:k])]
    weights = []
    for group, cols, mat, tri, direction in (
            ("x", left, x, rx, a), ("y", right, y, ry, bt.T)):
        vector = np.linalg.solve(tri, direction[:, :k]) * np.sqrt(len(df) - 1)
        loadings = mat.T @ (mat @ vector) / (len(df) - 1)
        for i, name in enumerate(cols):
            for j in range(k):
                weights.append({"set": group, "variable": name, "component": j + 1,
                                "weight": vector[i, j], "loading": loadings[i, j]})
    return {"rows": rows, "tables": {"weights": weights},
            "warnings": ["QR/SVD 对标准化变量计算样本内典型相关，不提供显著性或样本外验证。"]}
