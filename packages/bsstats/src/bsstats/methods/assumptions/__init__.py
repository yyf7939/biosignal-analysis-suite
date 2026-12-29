"""Descriptive summaries and explicitly requested assumption checks."""
from __future__ import annotations

import numpy as np
from scipy import stats

from ._data import columns, data, split, subject_id, validate_levels


SPECS = {
    "describe": {"title": "描述统计", "required": ["columns"], "optional": ["group", "subject"]},
    "shapiro": {"title": "Shapiro–Wilk 正态性检验", "required": ["columns"],
                "optional": ["group", "subject", "target", "levels"]},
    "levene": {"title": "Levene 方差齐性检验", "required": ["value", "group"],
               "optional": ["levels", "subject"]},
    "brown_forsythe": {"title": "Brown–Forsythe 方差齐性检验", "required": ["value", "group"],
                       "optional": ["levels", "subject"]},
}


def validate(frame, method, params, design):
    if method not in SPECS:
        raise ValueError(f"未知方法 {method}")
    group = params.get("group")
    if method in {"describe", "shapiro"}:
        names = params.get("columns")
        if not isinstance(names, list) or not names:
            raise ValueError("columns 需要非空测量列列表")
        subject = params.get("subject", design.get("subject"))
        if "subject" in design and design["subject"] != subject:
            raise ValueError("被试列与设计不符")
        columns(frame, *names, *([group] if group is not None else []),
                *([subject] if subject is not None else []))
        if method == "shapiro":
            target = params.get("target", "observations")
            if target not in ("observations", "difference", "residuals"):
                raise ValueError("shapiro.target 可选 observations、difference 或 residuals")
            if target == "difference":
                if not group or not subject or not params.get("levels"):
                    raise ValueError("差值正态性检验须指定 subject、group 和两个有序 levels")
                for col in names:
                    _paired(frame, params, design, col)
            elif "levels" in params:
                raise ValueError("仅配对差值检验使用 levels，分组筛选请使用 where")
    else:
        subject = subject_id(params, design)
        columns(frame, params.get("value"), group, *([subject] if subject else []))
        validate_levels(frame, group, params.get("levels"))


def _paired(frame, params, design, col):
    from ..rank._samples import grouped
    return grouped(frame, "wilcoxon", {"value": col, "group": params["group"],
                                       "levels": params["levels"],
                                       "subject": params.get("subject", design.get("subject"))}, design)


def _summary(values, alpha, independent):
    n = len(values)
    mean = float(np.mean(values))
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    sd = float(np.std(values, ddof=1)) if n > 1 else None
    sem = low = high = None
    if sd is not None and independent:
        sem = sd / np.sqrt(n)
        margin = stats.t.ppf(1 - alpha / 2, n - 1) * sem
        low, high = mean - margin, mean + margin
    return {"mean": mean, "sd": sd, "sem": sem, "median": median, "q1": q1, "q3": q3,
            "iqr": q3 - q1, "min": values.min(), "max": values.max(),
            "ci_level": 1 - alpha if low is not None else None, "ci_low": low, "ci_high": high}


def compute(frame, method, params, design):
    validate(frame, method, params, design)
    group = params.get("group")
    subject = params.get("subject", design.get("subject"))
    if method in {"levene", "brown_forsythe"}:
        col = params["value"]
        levels = params.get("levels")
        df, notes = data(frame, col, [group], subject, design, levels=levels)
        labels, samples = split(df, col, group, levels)
        center = "mean" if method == "levene" else "median"
        deviations = [np.abs(x - (np.mean(x) if center == "mean" else np.median(x))) for x in samples]
        if not any(np.ptp(d) > 0 for d in deviations):
            raise ValueError("组内绝对离差没有变异，无法检验方差齐性")
        f, p = stats.levene(*samples, center=center)
        if not np.isfinite([f, p]).all():
            raise ValueError("方差齐性检验无有效结果")
        return {"rows": [{"column": col, "group": group, "levels": labels, "center": center,
                          "n": len(df), "sizes": list(map(len, samples)), "statistic": f,
                          "df1": len(samples) - 1, "df2": len(df) - len(samples), "p_value": p}],
                "warnings": notes}

    rows, warnings = [], []
    if not subject:
        warnings.append("缺少被试标识，无法自动核对观测独立性")
    for col in params["columns"]:
        if method == "shapiro" and params.get("target") == "difference":
            samples, details, notes = _paired(frame, params, design, col)
            diff = samples[0] - samples[1]
            if len(diff) < 3 or np.ptp(diff) == 0 or not np.isfinite(diff).all():
                raise ValueError("差值正态性检验需要至少三个有效配对，且差值存在变异")
            w, p = stats.shapiro(diff)
            rows.append({"column": col, "target": "difference", "levels": details["levels"],
                         "n_subjects": len(diff), "n": len(diff), "n_excluded_rows": details["n_excluded"],
                         "statistic": w, "p_value": p})
            warnings.extend(notes)
            if len(diff) > 5000:
                warnings.append("超过 5000 个配对，Shapiro–Wilk 的 p 值可能不准确")
            continue
        df, notes = data(frame, col, [group] if group else [], subject, design, independent=False)
        warnings.extend(notes)
        blocks = df.groupby(group, sort=False, observed=True) if group else [(None, df)]
        for label, sub in blocks:
            y = sub[col].to_numpy(float)
            n = len(y)
            raw = frame if not group else frame.loc[frame[group].eq(label)]
            n_subjects = sub[subject].nunique() if subject else None
            independent = (n_subjects == n if subject else not frame.attrs.get("repeated_source") and design.get("unit") not in
                           ("visit", "trial", "channel", "window") and not design.get("paired"))
            row = {"column": col, "level": label, "n": n, "n_missing": len(raw) - n,
                   "n_subjects": n_subjects}
            if method == "describe":
                row.update(_summary(y, design.get("alpha", 0.05), independent))
                if not independent:
                    warnings.append("包含重复观测或未能核验分析层级，按行描述，省略独立样本标准误及区间")
            else:
                if not independent:
                    raise ValueError("请对独立观测、配对差值或适当残差做正态性检验")
                if n < 3 or np.ptp(y) == 0:
                    raise ValueError(f"{col} 的 Shapiro–Wilk 检验需要至少三个观测且存在变异")
                w, p = stats.shapiro(y)
                row.update(statistic=w, p_value=p, target=params.get("target", "observations"))
                if row["target"] == "residuals":
                    warnings.append("按已提供的残差列进行诊断，需核对模型拟合引入的相关性")
                if n > 5000:
                    warnings.append("超过 5000 个观测时，Shapiro–Wilk 的 p 值近似可能不准确")
            rows.append(row)
    if method == "shapiro" and len(rows) > 1:
        warnings.append("逐组逐列报告原始 p 值，未启用多重校正")
    return {"rows": rows, "warnings": list(dict.fromkeys(warnings))}
