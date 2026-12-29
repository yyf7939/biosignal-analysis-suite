"""Shared column, missingness and repeated-observation guards."""
from __future__ import annotations

import numpy as np
import pandas as pd


def columns(frame, *names):
    if (not names or not frame.columns.is_unique
            or any(not isinstance(n, str) or n not in frame for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("需声明有效且不重复的列")


def subject_id(params, design, *, repeated=False):
    subject = params.get("subject", design.get("subject"))
    if "subject" in design and subject != design["subject"]:
        raise ValueError("方法与设计中的被试列不一致")
    if subject is not None and (not isinstance(subject, str) or not subject.strip()):
        raise ValueError("被试列名无效")
    if not subject and (repeated or design.get("unit") in ("visit", "channel", "trial", "window")):
        raise ValueError("需要被试列核对配对或独立样本")
    if design.get("paired") and not repeated:
        raise ValueError("配对数据不能直接用于独立样本检验")
    return subject


def validate_levels(frame, factor, levels, *, pair=False):
    if levels is None:
        return
    if (not isinstance(levels, list) or len(levels) < 2
            or any(not isinstance(x, (str, int, float)) or pd.isna(x) for x in levels)
            or len(set(levels)) != len(levels) or (pair and len(levels) != 2)):
        raise ValueError("levels 须按顺序给出不同的比较水平")
    if not set(levels) <= set(frame[factor].dropna()):
        raise ValueError("指定的比较水平未在数据中出现")


def _blank(s):
    return s.isna() | s.astype("string").str.strip().eq("").fillna(False)


def data(frame, value, factors, subject, design, *, levels=None, repeated=False, independent=True):
    """Return complete data for one endpoint. Retain its original column names."""
    cols = [value, *factors, *([subject] if subject else [])]
    columns(frame, *cols)
    df = frame[cols].copy()
    notes = []
    if levels is not None:
        keep = df[factors[0]].isin(levels) | _blank(df[factors[0]])
        if not keep.all():
            notes.append(f"按指定水平排除 {int((~keep).sum())} 行")
        df = df.loc[keep].copy()
    if subject:
        if _blank(df[subject]).any():
            raise ValueError("被试编号缺失，无法核验配对或独立性")
        df[subject] = df[subject].astype("string").str.strip()
        if independent:
            subset = [subject, *factors[:1]] if repeated else [subject]
            if df.duplicated(subset).any():
                raise ValueError("同一被试在分析单位内重复出现，请明确汇总规则或改用重复观测模型")
    elif independent:
        notes.append("未指定被试列，按行独立处理，无法核对重复观测")
    original = df[value]
    if (pd.api.types.is_datetime64_any_dtype(original)
            or pd.api.types.is_timedelta64_dtype(original)
            or pd.api.types.is_complex_dtype(original)):
        raise ValueError(f"{value} 须为实数列")
    missing = _blank(original)
    y = pd.to_numeric(original.mask(missing), errors="coerce")
    if pd.api.types.is_complex_dtype(y) or (y.isna() & ~missing).any():
        raise ValueError(f"{value} 存在非数值内容")
    array = y.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(array).any():
        raise ValueError(f"{value} 含无穷值")
    df[value] = array
    for factor in factors:
        missing |= _blank(df[factor])
    if missing.any():
        if design.get("missing") != "drop":
            raise ValueError("存在缺失观测，请核对数据或明确指定 missing=drop")
        notes.append(f"{value} 已排除 {int(missing.sum())} 条缺失观测")
        df = df.loc[~missing].copy()
    if df.empty:
        raise ValueError("没有完整观测")
    return df, notes


def split(df, value, factor, levels=None, *, pair=False):
    groups = list(levels) if levels is not None else list(pd.unique(df[factor]))
    if len(groups) < 2 or (pair and len(groups) != 2):
        raise ValueError("双组检验需要两个水平，其他组间检验至少需要两个水平")
    samples = [df.loc[df[factor].eq(g), value].to_numpy(float) for g in groups]
    if min(map(len, samples)) < 2:
        raise ValueError("每组至少需要两个有效观测")
    return groups, samples
