"""Long-format independent, paired and factorial parametric analyses."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..assumptions._data import columns, data, subject_id, validate_levels
from ..rank._samples import grouped
from ._repeated import align, repeated_anova


_T = {"student_t", "welch_t", "paired_t"}
_REPEATED = {"paired_t", "rm_anova", "mixed_anova"}
SPECS = {
    name: {"title": title, "required": ["value", "group"], "optional": ["levels", "subject"]}
    for name, title in (("student_t", "独立样本 Student t 检验"), ("welch_t", "Welch t 检验"),
                        ("paired_t", "配对 t 检验"), ("anova", "单因素方差分析"))
}
SPECS.update({
    "factorial_anova": {"title": "多因素方差分析", "required": ["value", "factors"],
                        "optional": ["subject"], "dependencies": ["statsmodels"]},
    "rm_anova": {"title": "单因素重复测量方差分析", "required": ["value", "within"],
                 "optional": ["levels", "subject"]},
    "mixed_anova": {"title": "混合设计方差分析", "required": ["value", "within", "between"],
                    "optional": ["levels", "subject"]},
})


def _factors(method, params):
    if method == "factorial_anova":
        factors = params.get("factors")
        if not isinstance(factors, list) or len(factors) < 2:
            raise ValueError("多因素方差分析需要至少两个分类因素列")
        return factors
    if method == "mixed_anova":
        return [params.get("within"), params.get("between")]
    return [params.get("within" if method == "rm_anova" else "group")]


def validate(frame, method, params, design):
    if method not in SPECS:
        raise ValueError(f"未知参数检验 {method}")
    if design.get("paired") is False and method in _REPEATED:
        raise ValueError("独立样本声明与配对或重复观测方法冲突")
    if method in _T or method == "anova":
        return grouped(frame, method, params, design)[1]
    subject = subject_id(params, design, repeated=method in _REPEATED)
    factors = _factors(method, params)
    columns(frame, params.get("value"), *factors, *([subject] if subject else []))
    validate_levels(frame, factors[0], params.get("levels"), pair=method in _T)
    if subject and method in _REPEATED:
        levels = params.get("levels", list(pd.unique(frame[factors[0]].dropna())))
        if frame[factors[0]].isna().any() or frame[factors[0]].astype("string").str.strip().eq("").any():
            raise ValueError("重复测量的条件标识缺失，无法确定比较范围")
        df, notes = data(frame, params["value"], factors, subject, design, levels=levels, repeated=True)
        matrix, _ = align(df, params["value"], factors, subject, levels, design, notes)
        roster = frame.loc[frame[factors[0]].isin(levels), subject].astype("string").str.strip()
        return {"levels": levels, "n_subjects": len(matrix), "n_observations": matrix.size,
                "n_incomplete_subjects": int(roster.nunique()) - len(matrix)}


def _t(method, a, b, alpha):
    n1, n2 = len(a), len(b)
    estimate = a.mean() - b.mean()
    if method == "paired_t":
        diff = a - b
        estimate = diff.mean()
        sd = diff.std(ddof=1)
        se, df = sd / np.sqrt(n1), n1 - 1
        effect = "cohen_dz"
    else:
        s1, s2 = a.var(ddof=1), b.var(ddof=1)
        df = n1 + n2 - 2
        sd = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / df)
        se = sd * np.sqrt(1 / n1 + 1 / n2)
        effect = "cohen_d_pooled"
        if method == "welch_t":
            u, v = s1 / n1, s2 / n2
            if u + v <= 0:
                raise ValueError("两组都无变异，无法进行 Welch 检验")
            se = np.sqrt(u + v)
            df = (u + v)**2 / (u**2 / (n1 - 1) + v**2 / (n2 - 1))
    if se <= 0 or not np.isfinite([estimate, se, sd, df]).all():
        raise ValueError("标准误为零或非有限，无法进行 t 检验")
    t = estimate / se
    half = stats.t.ppf(1 - alpha / 2, df) * se
    return {"estimate": estimate, "statistic": t, "df": df, "se": se,
            "p_value": 2 * stats.t.sf(abs(t), df), "alternative": "two-sided",
            "effect_type": effect, "effect_size": estimate / sd,
            "ci_level": 1 - alpha, "ci_low": estimate - half, "ci_high": estimate + half}


def _factorial(df, value, factors):
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm

    # Internal categorical codes prevent column names from entering a formula.
    model_frame = pd.DataFrame({"response": df[value].to_numpy()})
    terms = {}
    cells = 1
    for index, col in enumerate(factors):
        codes, levels = pd.factorize(df[col], sort=False)
        if len(levels) < 2:
            raise ValueError(f"{col} 不足两个有效水平")
        cells *= len(levels)
        key = f"f{index}"
        terms[f"C({key})"] = col
        model_frame[key] = codes
    if cells >= len(df) or df.groupby(factors, observed=True).ngroups != cells:
        raise ValueError("完整交互模型存在空单元或缺少残差自由度")
    model = ols("response ~ " + " * ".join(terms), data=model_frame).fit()
    if model.model.rank != cells or model.df_resid <= 0 or model.ssr <= 0:
        raise ValueError("因子设计矩阵秩不足或残差无变异")
    table = anova_lm(model, typ=2)
    rows = []
    for term, row in table.iterrows():
        if term == "Residual":
            continue
        ss, f, p = row["sum_sq"], row["F"], row["PR(>F)"]
        if not np.isfinite([ss, f, p]).all() or f < 0:
            raise ValueError("方差分析的效应无法估计")
        rows.append({"term": " × ".join(terms[k] for k in term.split(":")),
                     "ss_type": "II", "sum_sq": ss, "df1": row["df"], "df2": model.df_resid,
                     "statistic": f, "p_value": p, "partial_eta_sq": ss / (ss + model.ssr)})
    return rows


def compute(frame, method, params, design):
    if method in _T or method == "anova":
        samples, row, notes = grouped(frame, method, params, design)
        return _compare(method, samples, row, notes, design)
    sample = validate(frame, method, params, design)
    subject = subject_id(params, design, repeated=method in _REPEATED)
    value, factors = params["value"], _factors(method, params)
    levels = params.get("levels")
    if method in _REPEATED and levels is None:
        levels = list(pd.unique(frame[factors[0]].dropna()))
    df, notes = data(frame, value, factors, subject, design, levels=levels, repeated=method in _REPEATED)
    if method == "factorial_anova":
        rows = _factorial(df, value, factors)
        for row in rows:
            row.update(value=value, n=len(df))
        notes.append("各效应报告 II 型平方和与未校正 p 值，存在交互作用时请结合条件差异解释")
        return {"rows": rows, "warnings": notes}
    matrix, groups = align(df, value, factors, subject, levels, design, notes)
    result = repeated_anova(matrix, groups, value, factors, levels, notes)
    for row in result["rows"]:
        row.update(sample)
    return result


def _compare(method, samples, row, notes, design):
    sizes = list(map(len, samples))
    row.update(means=[x.mean() for x in samples], sizes=sizes)
    if method in _T:
        row.update(_t(method, *samples, design["alpha"]))
        row["contrast"] = "first - second"
    else:
        if all(np.ptp(a) == 0 for a in samples):
            raise ValueError("组内均无变异，无法进行方差分析")
        f, p = stats.f_oneway(*samples)
        if not np.isfinite([f, p]).all():
            raise ValueError("单因素方差分析无有效结果")
        df1, df2 = len(samples) - 1, sum(sizes) - len(samples)
        row.update(statistic=f, p_value=p, df1=df1, df2=df2, eta_sq=(df1 * f) / (df1 * f + df2))
    return {"rows": [row], "warnings": notes}
