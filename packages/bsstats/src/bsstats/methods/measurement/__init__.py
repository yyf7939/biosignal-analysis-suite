"""Reliability, agreement and diagnostic methods for one observation per row."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from ..assumptions._data import columns
from ._reliability import icc_options, reliability_result


def _spec(title, required, *optional):
    return {"title": title, "required": required, "optional": ["subject", *optional]}


_ICC = ("model", "definition", "unit")
SPECS = {
    "icc": _spec("组内相关系数", ["columns"], *_ICC),
    "sem": _spec("测量标准误", ["columns"], *_ICC, "reliability"),
    "mdc": _spec("最小可检测变化量", ["columns"], *_ICC, "reliability", "confidence"),
    "cronbach_alpha": _spec("Cronbach α 内部一致性", ["columns"]),
    "kappa": _spec("Cohen Kappa 一致性", ["x", "y"], "levels", "weights"),
    "bland_altman": _spec("Bland–Altman 一致性界限", ["x", "y"], "coverage"),
    "roc": _spec("二分类 ROC 与 AUC", ["label", "score", "positive"], "threshold"),
}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _label(value):
    return ((isinstance(value, str) and bool(value.strip()))
            or isinstance(value, bool) or _number(value))


def _prepare(frame, method, params, design):
    spec = SPECS[method]
    required = set(spec["required"])
    if required - params.keys() or params.keys() - required - set(spec["optional"]):
        raise ValueError(f"{method} 参数不完整或包含未知项")
    names = params.get("columns")
    if "columns" in required:
        if not isinstance(names, list) or len(names) < 2:
            raise ValueError("columns 须指定至少两列，每行一名被试，评定者、重复测量或题项各占一列")
    else:
        names = [params[k] for k in spec["required"][:2]]
    subject = params.get("subject", design.get("subject"))
    if "subject" in design and subject != design["subject"]:
        raise ValueError("被试列与设计不一致")
    columns(frame, *names, *([subject] if subject is not None else []))
    notes = []
    if subject is not None:
        ids = frame[subject].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
            raise ValueError("被试编号缺失或重复，需采用每位被试一行的宽表")
    elif design.get("unit") in ("channel", "visit", "trial", "window"):
        raise ValueError("需指定被试编号列，检查每位被试只有一行")
    else:
        notes.append("未提供被试列，无法核验每行是否为独立被试")
    if method in ("icc", "sem", "mdc", "bland_altman"):
        units = frame.attrs.get("units", {})
        if len({units.get(n) for n in names}) != 1:
            raise ValueError("重复测量的单位不一致或仅部分列声明单位")
    numeric = set(names)
    if method == "kappa":
        numeric.clear()
    elif method == "roc":
        numeric.remove(params["label"])
    df = frame[names].copy()
    for name in names:
        col = frame[name]
        blank = col.isna() | col.astype("string").str.strip().eq("").fillna(False)
        if name not in numeric:
            df[name] = col.mask(blank)
            continue
        if (pd.api.types.is_datetime64_any_dtype(col)
                or pd.api.types.is_timedelta64_dtype(col)
                or pd.api.types.is_complex_dtype(col)):
            raise ValueError(f"{name} 需要实数")
        number = pd.to_numeric(col.mask(blank), errors="coerce")
        if (number.isna() & ~blank).any() or pd.api.types.is_complex_dtype(number):
            raise ValueError(f"{name} 含非数值或复数")
        df[name] = number.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(df[name]).any():
            raise ValueError(f"{name} 含无穷大")
    if design.get("missing", "error") not in ("error", "drop"):
        raise ValueError("missing 仅支持 error 或 drop")
    missing = df.isna().any(axis=1)
    if missing.any():
        if design.get("missing") != "drop":
            raise ValueError("测量存在缺失，请明确指定 missing=drop 才能整行剔除")
        notes.append(f"完整案例分析排除 {int(missing.sum())} 行")
        df = df.loc[~missing]
    if len(df) < 2:
        raise ValueError("至少需要两行完整独立观测")
    return df, notes


def _validate(frame, method, params, design):
    if method not in SPECS:
        raise ValueError(f"未知测量方法 {method}")
    df, notes = _prepare(frame, method, params, design)
    for field in ("coverage", "confidence"):
        if field in params and (not _number(params[field]) or not 0 < params[field] < 1):
            raise ValueError(f"{field} 应在 0 与 1 之间")
    if method in ("icc", "sem", "mdc"):
        icc_options(params)
    elif method == "roc":
        positive = params["positive"]
        labels = df[params["label"]].unique()
        if len(labels) != 2 or not _label(positive) or positive not in labels:
            raise ValueError("ROC 需两个实际类别，positive 须为其中一个")
        if "threshold" in params and not _number(params["threshold"]):
            raise ValueError("threshold 应为有限数值")
    elif method == "kappa":
        weight = params.get("weights", "none")
        if weight not in ("none", "linear", "quadratic"):
            raise ValueError("weights 应为 none、linear 或 quadratic")
        levels = params.get("levels")
        if weight != "none" and levels is None:
            raise ValueError("加权 Kappa 必须用 levels 按等级顺序指定类别")
        if levels is not None:
            if (not isinstance(levels, list) or not all(map(_label, levels))
                    or len(set(levels)) != len(levels) or len(levels) < 2
                    or not df.isin(levels).all().all()):
                raise ValueError("levels 应为非重复的有序类别列表且覆盖所有观测")
    return df, notes


def validate(frame, method, params, design):
    _validate(frame, method, params, design)


def _kappa(df, params):
    # Avoid constructing an unbounded square contingency table.
    levels = params.get("levels")
    if levels is None:
        levels = pd.unique(df.to_numpy().ravel()).tolist()
    if len(levels) < 2:
        raise ValueError("两位评定者仅使用同一类别，Kappa 不可估计")
    x, y = (pd.Categorical(df[col], categories=levels).codes.astype(float) for col in df)
    m = len(levels)
    px, py = (np.bincount(v.astype(int), minlength=m) / len(df) for v in (x, y))
    weight = params.get("weights", "none")
    if weight == "none":
        observed = np.mean(x != y)
        expected = 1 - px @ py
    elif weight == "linear":
        observed = np.abs(x - y).mean() / (m - 1)
        a, b = px.cumsum()[:-1], py.cumsum()[:-1]
        expected = np.mean(a * (1 - b) + b * (1 - a))
    else:
        observed = np.mean((x - y) ** 2) / (m - 1) ** 2
        expected = (x.var() + y.var() + (x.mean() - y.mean()) ** 2) / (m - 1) ** 2
    if expected <= 0:
        raise ValueError("随机期望不一致率为零，Kappa 不可估计")
    return {"estimate": 1 - observed / expected, "weights": weight,
            "observed_agreement": 1 - observed, "expected_agreement": 1 - expected,
            "levels": levels, "raw_agreement": np.mean(x == y)}


def _roc(df, params):
    label = df[params["label"]].eq(params["positive"]).to_numpy(dtype=bool)
    score = df[params["score"]].to_numpy()
    cases = int(label.sum())
    controls = len(label) - cases
    order = np.argsort(-score, kind="stable")
    y, s = label[order], score[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = np.r_[0, y.cumsum()[ends]]
    fp = np.r_[0, ends + 1] - tp
    tpr, fpr = tp / cases, fp / controls
    # A tied score enters the curve in one block. A null threshold denotes all negative.
    curve = [{"threshold": None if i == 0 else s[ends[i - 1]],
              "sensitivity": tpr[i], "specificity": 1 - fpr[i], "false_positive_rate": fpr[i]}
             for i in range(len(tp))]
    area = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
    row = {"estimate": area, "auc": area, "positive": params["positive"],
           "cases": cases, "controls": controls, "rule": "score >= threshold"}
    if "threshold" in params:
        cutoff = params["threshold"]
        predicted = score >= cutoff
        hit, false = int(label[predicted].sum()), int((~label[predicted]).sum())
        row.update(threshold=cutoff, sensitivity=hit / cases, specificity=1 - false / controls,
                   tp=hit, fp=false, tn=controls - false, fn=cases - hit)
    return row, {"roc_curve": curve}


def compute(frame, method, params, design):
    df, notes = _validate(frame, method, params, design)
    tables = {}
    if method == "roc":
        row, tables = _roc(df, params)
        if df[params["score"]].nunique() == 1:
            notes.append("全部预测分数相同，无区分能力")
    elif method == "kappa":
        row = _kappa(df, params)
    elif method == "bland_altman":
        x, y = df.to_numpy(dtype=float).T
        delta = x - y
        coverage = params.get("coverage", 0.95)
        mean, sd = delta.mean(), delta.std(ddof=1)
        half_width = stats.norm.isf((1 - coverage) / 2) * sd
        row = {"estimate": mean, "bias_x_minus_y": mean, "sd_difference": sd,
               "coverage": coverage, "loa_low": mean - half_width, "loa_high": mean + half_width}
        notes.append("一致性界限采用差值近似正态假设，请核对差值的分布和随幅度变化的离散程度")
    elif method == "cronbach_alpha":
        x = df.to_numpy(dtype=float)
        k, total = x.shape[1], x.sum(axis=1).var(ddof=1)
        if total <= 0:
            raise ValueError("量表总分恒定，无法计算内部一致性")
        row = {"estimate": k / (k - 1) * (1 - x.var(axis=0, ddof=1).sum() / total),
               "n_items": k, "standardized": False}
        notes.append("使用原始题项分数，请先完成反向计分")
    else:
        row = reliability_result(df.to_numpy(dtype=float), method, params)
        if row.get("icc", 0) < 0:
            notes.append("估计的 ICC 为负值，请核对被试间变异及测量误差")
        if row.get("source") == "external":
            notes.append("请确认传入的信度系数与参照测量的定义相符")
        if method == "mdc":
            notes.append("MDC 假定两次测量的误差独立且测量标准误相同")
    if any(isinstance(v, (float, np.floating)) and not np.isfinite(v) for v in row.values()):
        raise ValueError("测量结果非有限，请核查输入尺度")
    row.update(columns=list(df.columns), n=len(df), n_excluded=len(frame) - len(df))
    if method in ("bland_altman", "sem", "mdc"):
        row["units"] = frame.attrs.get("units", {}).get(df.columns[0])
    return {"rows": [row], "warnings": notes, "tables": tables}
