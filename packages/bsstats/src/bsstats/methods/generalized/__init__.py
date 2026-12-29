"""Generalized regression on explicit numeric design columns.

GLM/GEE use classical estimation. GLMM uses a random intercept with a
variational Bayesian approximation, reported separately from Wald inference.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import sparse, stats

SPECS = {
    name: {"title": title, "required": ["value", "predictors", "family"],
           "optional": ["subject"] + (["correlation", "time"] if name == "gee" else []),
           "dependencies": ["statsmodels"]}
    for name, title in (("glm", "广义线性模型"), ("gee", "广义估计方程"),
                        ("glmm", "广义线性混合模型（随机截距，变分贝叶斯）"))
}
_LINK = {"gaussian": "identity", "binomial": "logit", "poisson": "log"}


def validate(frame, method, params, design):
    y, xs, family = params["value"], params["predictors"], params["family"]
    if not isinstance(xs, list) or not xs:
        raise ValueError("predictors 须列出数值预测变量")
    if family not in _LINK or (method == "glmm" and family == "gaussian"):
        raise ValueError("支持 binomial、poisson。高斯分布请使用 glm、gee 或线性混合模型")
    sid = params.get("subject", design.get("subject"))
    if not sid and (method != "glm" or design.get("unit") in ("channel", "window", "trial", "visit")):
        raise ValueError("请指定聚类被试列 subject")
    if method == "glm" and design.get("paired"):
        raise ValueError("独立 GLM 不适合配对观测，请核对 GEE 或 GLMM")
    cols = [y, *xs] + ([sid] if sid else [])
    if method == "gee":
        if params.get("correlation", "exchangeable") not in ("exchangeable", "independence"):
            raise ValueError("GEE 工作相关结构仅支持 exchangeable 和 independence")
        if "time" in params:
            cols.append(params["time"])
    if any(not isinstance(c, str) or c not in frame for c in cols) or len(set(cols)) != len(cols):
        raise ValueError("模型变量缺失或角色重复")


def _inputs(frame, method, params, design):
    xs, y = params["predictors"], params["value"]
    sid = params.get("subject", design.get("subject"))
    ids = frame[sid].astype("string").str.strip() if sid else None
    if ids is not None and (ids.isna().any() or ids.eq("").any()):
        raise ValueError("被试编号缺失")
    cols = [y, *xs] + ([params["time"]] if "time" in params else [])
    df = frame[cols]
    if any(pd.api.types.is_datetime64_any_dtype(df[k]) or pd.api.types.is_complex_dtype(df[k]) for k in cols):
        raise ValueError("模型需要实数列，分类变量请先按明确参照组编码")
    data = df.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(data).any():
        raise ValueError("数据包含无穷值")
    keep = ~np.isnan(data).any(axis=1)
    if not keep.all() and design["missing"] != "drop":
        raise ValueError("模型变量含缺失观测")
    data = data[keep]
    response = data[:, 0]
    x = np.column_stack((np.ones(len(data)), data[:, 1:len(xs) + 1]))
    if len(x) <= x.shape[1] or np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("设计矩阵秩不足或残差自由度不足")
    if np.ptp(response) == 0:
        raise ValueError("因变量没有变异")
    if params["family"] == "binomial" and not np.isin(response, [0, 1]).all():
        raise ValueError("二项模型因变量须为 0/1")
    if params["family"] == "poisson" and (np.any(response < 0) or np.any(response != np.floor(response))):
        raise ValueError("Poisson 模型因变量须为非负整数")
    groups = pd.factorize(ids[keep])[0] if ids is not None else None
    n_groups = len(np.unique(groups)) if groups is not None else None
    if method == "glm":
        if groups is not None and n_groups < len(x):
            raise ValueError("GLM 输入有重复被试，请明确聚类模型或汇总")
    elif n_groups < 2 or n_groups == len(x):
        raise ValueError("聚类模型需要多个被试且有重复观测")
    if method == "gee" and n_groups <= x.shape[1]:
        raise ValueError("独立聚类数不足以估计稳健协方差")
    time = data[:, -1] if "time" in params else None
    if time is not None and len(set(zip(groups, time))) != len(x):
        raise ValueError("同一被试的时间值重复")
    return x, response, groups, time, n_groups


def _bayes(x, y, groups, count, family, alpha):
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM, PoissonBayesMixedGLM
    cls = BinomialBayesMixedGLM if family == "binomial" else PoissonBayesMixedGLM
    z = sparse.csr_matrix((np.ones(len(x)), (np.arange(len(x)), groups)), shape=(len(x), count))
    model = cls(y, x, z, np.zeros(count, dtype=int), vcp_p=0.5, fe_p=2.0)
    size = x.shape[1] + 1 + count
    # Explicit initialization avoids reliance on global random state.
    fit = model.fit_vb(mean=np.zeros(size), sd=np.full(size, 0.5))
    if not fit.optim_retvals.get("success", False):
        raise ValueError("随机截距变分拟合未收敛")
    coef, sd = fit.fe_mean, fit.fe_sd
    bound = stats.norm.ppf(1 - alpha / 2) * sd
    if not np.isfinite(np.r_[coef, sd, fit.vcp_mean, fit.vcp_sd]).all() or (sd <= 0).any():
        raise ValueError("后验估计无效")
    return [{"estimate": a, "posterior_sd": b, "credible_low": a - c, "credible_high": a + c}
            for a, b, c in zip(coef, sd, bound)], {
                "estimator": "mean-field VB", "random_effect": "subject intercept",
                "log_sd_mean": fit.vcp_mean[0], "log_sd_posterior_sd": fit.vcp_sd[0],
                "fixed_prior_sd": 2.0, "log_sd_prior_sd": 0.5}


def compute(frame, method, params, design):
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import PerfectSeparationError

    validate(frame, method, params, design)
    x, y, groups, time, count = _inputs(frame, method, params, design)
    family = params["family"]
    alpha = design["alpha"]
    notes = []
    details = {"n": len(y), "n_excluded": len(frame) - len(y), "n_subjects": count,
               "family": family, "link": _LINK[family], "level": 1 - alpha, "outcome": params["value"]}
    if details["n_excluded"]:
        notes.append(f"按完整观测排除 {details['n_excluded']} 行")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if method == "glmm":
            estimates, meta = _bayes(x, y, groups, count, family, alpha)
            details.update(meta)
            notes.append("变分贝叶斯随机截距模型，区间为近似后验可信区间。请核对自变量尺度与先验")
        else:
            dist = {"gaussian": sm.families.Gaussian, "binomial": sm.families.Binomial,
                    "poisson": sm.families.Poisson}[family]()
            try:
                if method == "gee":
                    corr = params.get("correlation", "exchangeable")
                    cov = sm.cov_struct.Exchangeable() if corr == "exchangeable" else sm.cov_struct.Independence()
                    fit = sm.GEE(y, x, groups, time=time, family=dist, cov_struct=cov).fit(cov_type="robust")
                    details.update(estimator="GEE", working_correlation=corr, covariance="robust")
                    notes.append("稳健标准误依赖足够的独立聚类，请核对被试数量")
                else:
                    fit = sm.GLM(y, x, family=dist).fit()
                    details.update(estimator="IRLS", deviance=fit.deviance)
            except PerfectSeparationError as exc:
                raise ValueError("模型完全分离，不能报告估计") from exc
            if not fit.converged or np.linalg.matrix_rank(fit.cov_params()) < x.shape[1]:
                raise ValueError("模型未收敛或协方差矩阵奇异")
            ci = fit.conf_int(alpha=alpha)
            if not np.isfinite(np.r_[fit.params, fit.bse, fit.pvalues, ci.ravel()]).all() or (fit.bse <= 0).any():
                raise ValueError("模型估计或标准误无效")
            estimates = [{"estimate": a, "se": b, "p_value": p, "ci_low": c[0], "ci_high": c[1]}
                         for a, b, p, c in zip(fit.params, fit.bse, fit.pvalues, ci)]
    for note in caught:
        if note.category.__name__ in ("PerfectSeparationWarning", "ConvergenceWarning", "IterationLimitWarning"):
            raise ValueError(str(note.message))
        if not issubclass(note.category, (DeprecationWarning, FutureWarning)):
            notes.append(str(note.message))
    return {"rows": [{"term": col, **row, **details}
                     for col, row in zip(["intercept", *params["predictors"]], estimates, strict=True)],
            "warnings": list(dict.fromkeys(notes))}
