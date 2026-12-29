"""Independent-observation models. Optional libraries are loaded at execution."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..assumptions._data import columns, data, subject_id
from . import latent, paths, survival


def _spec(title, required, optional=(), deps=()):
    return {"title": title, "required": required.split(), "optional": [*optional, "subject"],
            "dependencies": list(deps)}


SPECS = {
    "kaplan_meier": _spec("Kaplan–Meier 生存曲线", "duration event", ["group"], ["lifelines"]),
    "cox": _spec("Cox 比例风险模型", "duration event predictors", deps=["lifelines"]),
    "efa": _spec("探索性因子分析", "columns factors", deps=["sklearn"]),
    "cfa": _spec("验证性因子分析", "factors", deps=["semopy"]),
    "mediation": _spec("线性中介效应", "x y mediator", ["covariates", "n_bootstrap", "seed"]),
    "moderation": _spec("线性调节效应", "x y moderator", ["covariates"]),
    "manova": _spec("单因素多元方差分析", "outcomes group", deps=["statsmodels"]),
    "cca": _spec("典型相关分析", "x_columns y_columns", ["components"]),
}


def _list(value, minimum=1):
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError(f"至少需要 {minimum} 个列名")
    return value


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} 须为 {low} 至 {high} 的整数")


def _fields(method, p):
    if method == "kaplan_meier":
        return [p["duration"], p["event"]]
    if method == "cox":
        return [p["duration"], p["event"], *_list(p["predictors"])]
    if method == "manova":
        return _list(p["outcomes"], 2)
    if method == "cca":
        x, y = _list(p["x_columns"]), _list(p["y_columns"])
        _integer(p.get("components", 1), "components", 1, min(len(x), len(y)))
        return x + y
    if method == "cfa":
        factors = p["factors"]
        if not isinstance(factors, dict) or not factors:
            raise ValueError("factors 应将潜变量名映射到指标列列表")
        if any(not isinstance(name, str) or not name.strip() for name in factors):
            raise ValueError("潜变量名不能为空")
        indicators = [col for names in factors.values() for col in _list(names, 3)]
        if any(col in indicators for col in factors):
            raise ValueError("潜变量不能与指标列重名")
        return indicators
    if method == "efa":
        names = _list(p["columns"], 3)
        k, m = p["factors"], len(names)
        _integer(k, "factors", 1, m - 1)
        if m * (m + 1) < 2 * (m * k + m) - k * (k - 1):
            raise ValueError("因子个数过多，参数多于独立协方差元素")
        return names
    key = "mediator" if method == "mediation" else "moderator"
    if key == "mediator":
        _integer(p.get("n_bootstrap", 2000), "n_bootstrap", 100, 100000)
        _integer(p.get("seed", 42), "seed", 0, 2**63 - 1)
    return [p["x"], p["y"], p[key], *_list(p.get("covariates", []), 0)]


def validate(frame, method, params, design):
    if method not in SPECS:
        raise ValueError("高级模型编号无效")
    spec = SPECS[method]
    if (set(spec["required"]) - params.keys()
            or params.keys() - set(spec["required"] + spec["optional"])):
        raise ValueError(f"{method} 参数缺失或未识别")
    fields = _fields(method, params)
    subject = subject_id(params, design)
    if "group" in params:
        fields = [*fields, params["group"]]
    columns(frame, *fields, *([subject] if subject else []))


def compute(frame, method, params, design):
    validate(frame, method, params, design)
    fields = _fields(method, params)
    subject = subject_id(params, design)
    others = fields[1:] + ([params["group"]] if "group" in params else [])
    df, notes = data(frame, fields[0], others, subject, design)
    for name in fields[1:]:
        series = df[name]
        if (pd.api.types.is_complex_dtype(series) or pd.api.types.is_datetime64_any_dtype(series)
                or pd.api.types.is_timedelta64_dtype(series)):
            raise ValueError(f"{name} 应为实数列")
        converted = pd.to_numeric(series, errors="coerce")
        if pd.api.types.is_complex_dtype(converted) or not np.isfinite(converted.to_numpy(float)).all():
            raise ValueError(f"{name} 存在无效数值或无穷值")
        df[name] = converted.astype(float)
    fit = {"kaplan_meier": survival.kaplan_meier, "cox": survival.cox, "efa": latent.efa,
           "cfa": latent.cfa, "manova": latent.manova, "cca": latent.cca,
           "mediation": paths.mediation, "moderation": paths.moderation}[method]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = fit(df.reset_index(drop=True), params, design)
        except (ZeroDivisionError, FloatingPointError, OverflowError) as exc:
            raise ValueError(f"{method} 估计出现数值异常") from exc
    for issue in caught:
        if "Convergence" in issue.category.__name__ or issubclass(issue.category, RuntimeWarning):
            raise ValueError(f"{method} 拟合未收敛或出现数值警告，无法交付")
        if issubclass(issue.category, UserWarning):
            notes.append(f"{method} 模型警告 {issue.message}")
    for row in result["rows"]:
        row.update(n=len(df), n_excluded=len(frame) - len(df),
                   n_subjects=len(df) if subject else None)
    result.setdefault("warnings", []).extend(notes)
    return result
