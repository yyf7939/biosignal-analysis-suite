"""Explicit statistical methods on a prepared observation table."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


_PAIR = {"spearman": "Spearman 秩相关", "pearson": "Pearson 线性相关", "kendall": "Kendall τ-b 秩相关"}
SPECS = {
    **{name: {"required": ["x", "y"], "optional": ["subject"], "title": title}
       for name, title in _PAIR.items()},
    "partial": {"required": ["x", "y", "covariates"], "optional": ["subject"], "title": "Pearson 偏相关"},
    "rmcorr": {"required": ["x", "y"], "optional": ["subject"], "title": "重复测量相关"},
    "cross_correlation": {"required": ["x", "y", "max_lag"], "optional": ["subject", "time"],
                          "title": "单序列互相关"},
    "correlation_matrix": {"required": ["columns"], "optional": ["subject", "coefficient", "correction"],
                           "title": "相关矩阵"},
}


def _variables(method, params):
    if method == "correlation_matrix":
        columns = params.get("columns")
        if not isinstance(columns, list) or len(columns) < 2:
            raise ValueError("columns 至少指定两列")
        return columns
    columns = [params.get("x"), params.get("y")]
    if method == "partial":
        covariates = params.get("covariates")
        if not isinstance(covariates, list) or not covariates:
            raise ValueError("covariates 须指定至少一个控制变量")
        columns.extend(covariates)
    return columns


def validate(frame, method, params, design):
    """Validate the request without fitting a model or running a test in preview."""
    if method not in SPECS:
        raise ValueError(f"未知相关方法 {method}")
    if not frame.columns.is_unique:
        raise ValueError("输入表有重名列")
    spec = SPECS[method]
    unknown = set(params) - set(spec["required"]) - set(spec["optional"])
    if unknown:
        raise ValueError(f"{method} 不支持参数 {sorted(unknown)}")
    columns = _variables(method, params)
    for name in columns:
        if not isinstance(name, str) or not name.strip() or name not in frame:
            raise ValueError(f"{method} 需要指定有效变量列")
    if len(set(columns)) != len(columns):
        raise ValueError("相关变量与控制变量不得重名")
    if design.get("missing", "error") not in ("drop", "error"):
        raise ValueError("missing 只接受 error 或 drop")
    subject = params.get("subject", design.get("subject"))
    if design.get("subject") and subject != design["subject"]:
        raise ValueError("方法和研究设计中的被试列冲突")
    if subject is not None:
        if not isinstance(subject, str) or subject not in frame:
            raise ValueError("请指定有效的被试编号列")
        if subject in columns:
            raise ValueError("不能将被试编号作为相关分析变量")
    elif method == "rmcorr" or (method != "cross_correlation"
                                and design.get("unit") in ("channel", "visit", "trial", "window")):
        raise ValueError("请指定被试编号列以核对重复观测")
    if method == "rmcorr" and design.get("independent_rows"):
        raise ValueError("重复测量相关不能声明各行独立")
    if method == "correlation_matrix":
        if params.get("coefficient", "pearson") not in tuple(_PAIR):
            raise ValueError("矩阵 coefficient 须为 pearson、spearman 或 kendall")
        if params.get("correction", "fdr_bh") not in ("fdr_bh", "holm", "bonferroni", "none"):
            raise ValueError("未知的矩阵多重校正方法")
    if method == "cross_correlation":
        lag = params.get("max_lag")
        if type(lag) is not int or not 0 <= lag <= len(frame) - 3:
            raise ValueError("max_lag 须为非负样本数，最大延迟仍须保留至少三行")
        time = params.get("time", design.get("time"))
        if time is not None and (not isinstance(time, str) or time not in frame or time in columns or time == subject):
            raise ValueError("请指定独立的时间列（秒）")
        if design.get("time") and time != design["time"]:
            raise ValueError("互相关的时间列与研究设计冲突")
        if time and frame.attrs.get("units", {}).get(time, "s") not in ("s", "sec", "second", "seconds", "秒"):
            raise ValueError("互相关的时间列需先换算为秒")
        for field in (subject, *(design.get(k) for k in ("visit", "channel", "trial"))):
            if field and (frame[field].isna().any() or frame[field].nunique() != 1):
                raise ValueError(f"互相关不能拼接多个序列，请先筛选唯一的 {field}")


def _numeric(frame, names, design):
    values = []
    for name in names:
        column = frame[name]
        if (pd.api.types.is_datetime64_any_dtype(column)
                or pd.api.types.is_timedelta64_dtype(column)
                or pd.api.types.is_complex_dtype(column)):
            raise ValueError(f"{name} 需要实数列")
        blank = column.isna() | column.astype("string").str.strip().eq("").fillna(False)
        converted = pd.to_numeric(column.mask(blank), errors="coerce")
        if (converted.isna() & ~blank).any() or pd.api.types.is_complex_dtype(converted):
            raise ValueError(f"{name} 含非数值或复数，不能作为缺失值删除")
        array = converted.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(array).any():
            raise ValueError(f"{name} 含无穷值")
        values.append(array)
    matrix = np.column_stack(values)
    if np.isnan(matrix).any() and design.get("missing", "error") != "drop":
        raise ValueError("变量含缺失值。若需成对剔除，请明确设置 missing=drop")
    return matrix


def _check(matrix, names):
    if len(matrix) < 3:
        raise ValueError("相关分析至少需要 3 对完整观测")
    for name, col in zip(names, matrix.T):
        if np.all(col == col[0]):
            raise ValueError(f"{name} 在有效观测中为常数，无法估计相关系数")


def _pair(method, matrix):
    estimator = {"spearman": stats.spearmanr, "pearson": stats.pearsonr, "kendall": stats.kendalltau}[method]
    coefficient, p_value = estimator(*matrix.T, alternative="two-sided")
    if not (np.isfinite(coefficient) and np.isfinite(p_value)):
        raise ValueError(f"{method} 没有得到有效统计结果")
    return {"estimate": float(coefficient), "p_value": float(p_value)}


def _adjusted_correlation(method, matrix, ids, names):
    """Remove covariates or subject intercepts and account for lost degrees of freedom."""
    xy = matrix[:, :2]
    centered = xy - xy.mean(axis=0)
    if method == "partial":
        controls = matrix[:, 2:] - matrix[:, 2:].mean(axis=0)
        scales = np.linalg.norm(controls, axis=0)
        if not np.isfinite(scales).all() or np.any(scales == 0):
            raise ValueError("控制变量无法标准化，请核对数值范围")
        controls /= scales
        fit, _, rank, _ = np.linalg.lstsq(controls, centered, rcond=None)
        if rank != controls.shape[1]:
            raise ValueError("控制变量线性相关，无法唯一估计调整模型")
        residuals = centered - controls @ fit
        df = len(xy) - int(rank) - 2
        details = {"covariates": names[2:]}
    else:
        group, levels = pd.factorize(ids)
        counts = np.bincount(group)
        if len(counts) < 2 or counts.min() < 2:
            raise ValueError("重复测量相关至少需要两名被试，每人至少两对完整观测")
        means = np.column_stack([np.bincount(group, weights=v) / counts for v in centered.T])
        residuals = centered - means[group]
        df = len(xy) - len(levels) - 1
        details = {"min_repeats": int(counts.min()), "max_repeats": int(counts.max())}
    if df <= 0:
        raise ValueError("调整后没有足够的剩余自由度")
    norms = np.linalg.norm(residuals, axis=0)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12 * np.linalg.norm(centered, axis=0)):
        raise ValueError("调整后变量缺少有效变异")
    x, y = (residuals / norms).T
    r = float(np.clip(x @ y, -1., 1.))
    if not np.isfinite(r):
        raise ValueError("调整后相关系数无效")
    p = 0. if abs(r) == 1 else 2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r*r)), df)
    return {**details, "estimate": r, "df": df, "p_value": float(p)}


def _cross(frame, data, params, design):
    """Positive lag pairs x(t) with y(t + lag); preserve gaps on the original axis."""
    time = params.get("time", design.get("time"))
    step = 1.
    notes = ["各滞后只报告共同有效位置的 Pearson 相关，未检验显著性。正滞后表示 x 在前、y 在后。"]
    if time:
        times = _numeric(frame, [time], {"missing": "error"})[:, 0]
        dt = np.diff(times)
        step = float(np.median(dt))
        if (not np.isfinite(dt).all() or np.any(dt <= 0)
                or not np.allclose(dt, step, rtol=1e-6, atol=0)):
            raise ValueError("时间列必须以秒计，且严格递增、等间隔")
    else:
        notes.append("未给出时间列，按原始行序等间距对齐，滞后单位为样本")
    rows = []
    for lag in range(-params["max_lag"], params["max_lag"] + 1):
        n = len(data) - abs(lag)
        x, y = max(-lag, 0), max(lag, 0)
        aligned = np.column_stack([data[x:x+n, 0], data[y:y+n, 1]])
        valid = aligned[np.isfinite(aligned).all(axis=1)]
        row = {"x": params["x"], "y": params["y"], "lag_samples": lag,
               "lag": lag * step, "lag_unit": "s" if time else "samples",
               "n": len(valid), "n_excluded": n - len(valid), "estimate": None}
        try:
            _check(valid, [params["x"], params["y"]])
            r = float(np.corrcoef(valid.T)[0, 1])
            if not np.isfinite(r):
                raise ValueError("相关估计无效")
            row["estimate"] = r
        except ValueError as exc:
            row["issue"] = str(exc)
        rows.append(row)
    if all(row["estimate"] is None for row in rows):
        raise ValueError("所有滞后均缺少可计算的配对")
    if any("issue" in row for row in rows):
        notes.append("部分滞后未能计算，请查看 issue 字段")
    return {"rows": rows, "warnings": notes}


def _correction(p, method):
    if method == "none":
        return p
    if method == "fdr_bh":
        return stats.false_discovery_control(p, method="bh")
    if method == "bonferroni":
        return np.minimum(1., len(p) * p)
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def _matrix(data, names, params, ids, notes):
    method = params.get("coefficient", "pearson")
    correction = params.get("correction", "fdr_bh")
    rows, tested = [], []
    for i, x in enumerate(names):
        for j in range(i + 1, len(names)):
            y = names[j]
            pair = data[:, [i, j]]
            complete = pair[np.isfinite(pair).all(axis=1)]
            row = {"x": x, "y": y, "coefficient": method, "n": len(complete),
                   "n_subjects": len(complete) if ids is not None else None,
                   "n_excluded": len(pair) - len(complete), "alternative": "two-sided",
                   "estimate": None, "p_value": None, "p_corrected": None, "correction": correction}
            try:
                _check(complete, [x, y])
                row.update(_pair(method, complete))
                tested.append(row)
            except ValueError as exc:
                row["issue"] = str(exc)
            rows.append(row)
    if not tested:
        raise ValueError("矩阵中无有效变量对，请检查缺失值、常数列和样本量")
    adjusted = _correction(np.array([row["p_value"] for row in tested]), correction)
    for row, p in zip(tested, adjusted, strict=True):
        row.update(p_corrected=float(p), family_size=len(tested))
    notes.append(f"校正设置 {correction}，范围为当前矩阵的 {len(tested)} 个有效变量对，各计一次")
    if len(tested) != len(rows):
        notes.append("部分单元无效，相关系数与 p 值留空，请查看 issue 字段")
    if np.isnan(data).any():
        notes.append("按变量对剔除缺失记录。各对样本可能不同，矩阵未必半正定")
    # The upper triangle is the canonical data. The mirror is for display only.
    lookup = {(row["x"], row["y"]): row["estimate"] for row in rows}
    label = "variable"
    while label in names:
        label += "_"
    cells = [{label: x, **{y: lookup.get((x, y), lookup.get((y, x))) for y in names}} for x in names]
    return {"rows": rows, "tables": {"matrix": cells}, "warnings": notes}


def compute(frame, method, params, design):
    validate(frame, method, params, design)
    names = _variables(method, params)
    data = _numeric(frame, names, design)
    if method == "cross_correlation":
        return _cross(frame, data, params, design)
    missing = np.isnan(data).all(axis=1) if method == "correlation_matrix" else np.isnan(data).any(axis=1)
    subject = params.get("subject", design.get("subject"))
    ids, notes = None, []
    if subject:
        ids = frame.loc[~missing, subject].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any():
            raise ValueError("有效观测中缺少被试编号")
        if method != "rmcorr" and ids.duplicated().any():
            raise ValueError("同一被试贡献多行，请按被试汇总、筛选访视或选择重复测量方法")
    else:
        notes.append("未指定被试编号，按行独立处理，无法核对重复观测")
    if method == "spearman" or params.get("coefficient") == "spearman":
        notes.append("Spearman 双侧 p 值使用渐近近似，小样本或存在大量并列秩时需谨慎解释")
    if method == "correlation_matrix":
        return _matrix(data, names, params, ids, notes)
    matrix = data[~missing]
    _check(matrix, names)
    if missing.any():
        notes.append(f"已按完整观测剔除 {int(missing.sum())} 行")
    if method == "rmcorr":
        notes.append("按被试去均值并估计共同的组内关联，需核对各被试斜率一致性及残差相关性")
    result = (_pair(method, matrix) if method in _PAIR
              else _adjusted_correlation(method, matrix, ids, names))
    return {"rows": [{"x": names[0], "y": names[1], "alternative": "two-sided",
                      "n": len(matrix), "n_excluded": int(missing.sum()),
                      "n_subjects": int(ids.nunique()) if ids is not None else None, **result}],
            "warnings": notes}
