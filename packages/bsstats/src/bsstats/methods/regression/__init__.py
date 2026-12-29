"""Explicit matrix-based regression. No user-provided formula is evaluated."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from ..assumptions._data import columns, subject_id


def _spec(title, *options):
    return {"title": title, "required": ["value", "predictors"],
            "optional": ["subject", "categorical", "references", *options],
            "dependencies": ["statsmodels"]}


SPECS = {
    "linear_regression": _spec("一元或多元线性回归"),
    "logistic_regression": _spec("二分类 Logistic 回归", "positive"),
    "mixed_model": _spec("线性混合模型（被试随机截距）", "reml"),
    "ancova": {"title": "单因素协方差分析（共同斜率）", "required": ["value", "group", "covariates"],
               "optional": ["subject", "references"], "dependencies": ["statsmodels"]},
}


def _roles(method, params):
    if method == "ancova":
        group, covariates = params.get("group"), params.get("covariates")
        if not isinstance(covariates, list) or not covariates:
            raise ValueError("covariates 需提供至少一个连续协变量")
        return [group, *covariates], [group]
    predictors, categorical = params.get("predictors"), params.get("categorical", [])
    if (not isinstance(predictors, list) or not predictors or not isinstance(categorical, list)
            or not all(isinstance(k, str) for k in categorical) or len(set(categorical)) != len(categorical)
            or any(k not in predictors for k in categorical)):
        raise ValueError("predictors 需为非空列名列表，categorical 是其中不重复的分类变量")
    return predictors, categorical


def validate(frame, method, params, design):
    if method not in SPECS:
        raise ValueError(f"未知回归方法 {method}")
    predictors, categorical = _roles(method, params)
    subject = subject_id(params, design, repeated=method == "mixed_model")
    columns(frame, params.get("value"), *predictors, *([subject] if subject else []))
    references = params.get("references", {})
    if not isinstance(references, dict) or references.keys() - set(categorical):
        raise ValueError("references 只能为分类预测变量指定参照组")
    if any(not isinstance(v, (int, float, str, bool)) for v in references.values()):
        raise ValueError("参照组必须是具体的水平标识")
    if "reml" in params and type(params["reml"]) is not bool:
        raise ValueError("reml 需要布尔值")
    if "positive" in params and not isinstance(params["positive"], (int, float, str, bool)):
        raise ValueError("positive 必须是正类标识")


def _prepare(frame, method, params, design):
    value = params["value"]
    predictors, categorical = _roles(method, params)
    mixed = method == "mixed_model"
    subject = subject_id(params, design, repeated=mixed)
    df = frame[[value, *predictors] + ([subject] if subject else [])].copy()
    notes = []
    if subject:
        ids = df[subject].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any():
            raise ValueError("被试标识缺失")
        df[subject] = ids
    else:
        notes.append("未声明被试列，按行独立处理，无法核验重复观测")
    missing = df.isna() | df.astype("string").apply(lambda col: col.str.strip().eq(""))
    drop = missing.any(axis=1)
    if drop.any():
        if design.get("missing") != "drop":
            raise ValueError("模型中存在缺失值，需指定 missing=drop 才能按完整行拟合")
        notes.append(f"已按完整观测剔除 {int(drop.sum())} 条记录")
        df = df.loc[~drop].copy()
    if df.empty:
        raise ValueError("没有可用于拟合的完整行")
    if subject and not mixed and df[subject].duplicated().any():
        raise ValueError("独立观测模型不支持重复被试，请先汇总或指定混合效应模型")
    groups = df[subject].to_numpy(dtype=str) if subject else None
    df = df.reset_index(drop=True)
    metadata = {"n": len(df)}
    if groups is not None:
        metadata["n_subjects"] = len(np.unique(groups))

    def numeric(col):
        source = df[col]
        if pd.api.types.is_datetime64_any_dtype(source) or pd.api.types.is_timedelta64_dtype(source):
            raise ValueError(f"{col} 必须为实数")
        vals = pd.to_numeric(source, errors="raise")
        if pd.api.types.is_complex_dtype(vals):
            raise ValueError(f"{col} 不接受复数")
        arr = vals.to_numpy(dtype=float)
        if not np.isfinite(arr).all() or np.ptp(arr) == 0:
            raise ValueError(f"{col} 含无穷值或没有变异")
        return arr

    if method == "logistic_regression":
        labels = list(pd.unique(df[value]))
        if len(labels) != 2:
            raise ValueError("Logistic 回归要求二分类因变量")
        if "positive" not in params and set(labels) != {0, 1}:
            raise ValueError("非 0/1 编码的二元因变量需指定 positive")
        positive = params.get("positive", 1)
        if positive not in labels:
            raise ValueError("指定的正类在完整观测中不存在")
        y = df[value].eq(positive).to_numpy(float)
        metadata.update(positive=positive, negative=next(v for v in labels if v != positive))
    else:
        y = numeric(value)
    features = [np.ones(len(df))]
    terms = [{"term": "intercept", "type": "intercept"}]
    references = {}
    for name in predictors:
        if name in categorical:
            labels = list(pd.unique(df[name]))
            ref = params.get("references", {}).get(name, labels[0])
            if len(labels) < 2 or ref not in labels:
                raise ValueError(f"{name} 缺少参照水平或可比较的分类水平")
            references[name] = ref
            for level in labels:
                if level != ref:
                    features.append(df[name].eq(level).to_numpy(float))
                    terms.append({"term": name, "type": "category", "level": level, "reference": ref})
        else:
            features.append(numeric(name))
            terms.append({"term": name, "type": "continuous"})
    x = np.column_stack(features)
    if len(x) <= x.shape[1] or np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("回归设计矩阵秩不足或无残差自由度")
    metadata.update(references=references, condition_number=float(np.linalg.cond(x)))
    if metadata["condition_number"] > 1e8:
        notes.append("设计矩阵条件数较高，请核对共线性及变量尺度")
    return x, y, groups, terms, metadata, notes


def _fit(sm, method, x, y, groups, params):
    if method == "logistic_regression":
        # A nonzero common separating margin includes quasi-complete separation.
        signed = (2 * y - 1)[:, None] * (x / np.max(np.abs(x), axis=0))
        check = linprog(-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(len(y)),
                        bounds=(-1., 1.), method="highs")
        if not check.success or check.fun < -1e-7:
            raise ValueError("存在完全或准完全分离，或无法核验 Logistic 模型可识别性")
        fit = sm.Logit(y, x).fit(disp=False, maxiter=200)
        if not fit.mle_retvals.get("converged", False):
            raise ValueError("Logistic 模型未收敛")
        return fit
    if method == "mixed_model":
        if len(np.unique(groups)) < 3 or len(np.unique(groups)) >= len(groups):
            raise ValueError("随机截距需要至少三名被试及重复观测")
        fit = sm.MixedLM(y, x, groups=groups).fit(reml=params.get("reml", True), disp=False)
        if not fit.converged or not np.isfinite(fit.scale) or fit.scale <= 0:
            raise ValueError("混合模型未收敛或残差方差无效")
        variance = float(np.asarray(fit.cov_re)[0, 0])
        if not np.isfinite(variance) or variance <= fit.scale * 1e-8:
            raise ValueError("混合模型的随机截距方差接近边界，不能可靠估计")
        return fit
    fit = sm.OLS(y, x).fit()
    if fit.ssr <= np.finfo(float).eps * fit.centered_tss:
        raise ValueError("拟合残差近零，无法可靠推断回归系数")
    return fit


def _ancova(fit, x, terms, alpha):
    idx = [i for i, term in enumerate(terms) if term["type"] == "category"]
    test = fit.f_test(np.eye(x.shape[1])[idx])
    f = float(test.fvalue)
    if not np.isfinite([f, test.pvalue]).all():
        raise ValueError("调整后的组别效应不可估")
    effect = {"term": terms[idx[0]]["term"], "statistic": f, "p_value": float(test.pvalue),
              "df1": test.df_num, "df2": test.df_denom,
              "partial_eta_sq": f * test.df_num / (f * test.df_num + test.df_denom)}
    labels = [terms[idx[0]]["reference"]] + [terms[i]["level"] for i in idx]
    grid = np.tile(x.mean(axis=0), (len(labels), 1))
    grid[:, idx] = 0
    for i, col in enumerate(idx, 1):
        grid[i, col] = 1
    pred = fit.get_prediction(grid)
    ci = pred.conf_int(alpha=alpha)
    adjusted = [{"level": label, "adjusted_mean": mu, "ci_low": bounds[0], "ci_high": bounds[1]}
                for label, mu, bounds in zip(labels, pred.predicted_mean, ci)]
    return {"group_effect": [effect], "adjusted_means": adjusted}


def compute(frame, method, params, design):
    from statsmodels import api as sm
    from statsmodels.tools.sm_exceptions import PerfectSeparationError

    validate(frame, method, params, design)
    x, y, groups, terms, details, notes = _prepare(frame, method, params, design)
    alpha = design.get("alpha", 0.05)
    try:
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            fit = _fit(sm, method, x, y, groups, params)
            covariance = np.asarray(fit.cov_params())[:len(terms), :len(terms)]
            if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance).min() <= 0:
                raise ValueError("系数协方差矩阵奇异或非正定")
            bounds = np.asarray(fit.conf_int(alpha=alpha))
            coeff = np.column_stack([fit.params, fit.bse, fit.tvalues, fit.pvalues, bounds])[:len(terms)]
            if not np.isfinite(coeff).all():
                raise ValueError("模型系数、标准误或区间不可估")
            tables = _ancova(fit, x, terms, alpha) if method == "ancova" else {}
    except (PerfectSeparationError, np.linalg.LinAlgError, OverflowError) as exc:
        raise ValueError("模型分离或矩阵奇异，无法可靠拟合") from exc
    for warning in messages:
        message = str(warning.message)
        if (warning.category.__name__ in {"ConvergenceWarning", "IterationLimitWarning", "PerfectSeparationWarning"}
                or any(flag in message.lower() for flag in
                       ("not positive definite", "singular", "separation", "failed to converge"))):
            raise ValueError(f"模型不可可靠估计，{message}")
        if not issubclass(warning.category, (DeprecationWarning, FutureWarning)):
            notes.append(message)
    if method == "mixed_model":
        details.update(reml=params.get("reml", True), random_intercept_variance=fit.cov_re[0, 0],
                       residual_variance=fit.scale)
        notes.append("使用被试随机截距，固定效应采用双侧 Wald 正态近似，少量被试时需谨慎解释")
    elif method == "logistic_regression":
        details.update(log_likelihood=fit.llf, aic=fit.aic, pseudo_r_squared=fit.prsquared)
    else:
        details.update(r_squared=fit.rsquared, r_squared_adj=fit.rsquared_adj, df_resid=fit.df_resid,
                       rmse=np.sqrt(np.mean(fit.resid**2)))
    if method == "ancova":
        notes.append("采用组间共同斜率，调整均值在完整样本协变量均值处估计")
    rows = []
    for term, (beta, se, stat, p, low, high) in zip(terms, coeff):
        row = dict(term, estimate=beta, se=se, statistic=stat, p_value=p,
                   test="t" if fit.use_t else "z", ci_low=low, ci_high=high, ci_level=1 - alpha)
        if method == "logistic_regression":
            if max(abs(low), abs(high), abs(beta)) >= 700:
                raise ValueError("比值比或其区间超出可表示范围，请核对变量尺度与分类分离")
            row.update(odds_ratio=np.exp(beta), or_low=np.exp(low), or_high=np.exp(high))
        rows.append(row)
    tables["fit"] = [details]
    return {"rows": rows, "warnings": list(dict.fromkeys(notes)), "tables": tables}
