"""Prepare independent groups or complete, explicitly keyed within-subject blocks."""
from __future__ import annotations

import pandas as pd

from ..assumptions._data import columns, data, split, subject_id, validate_levels


def check_request(method, specs, params, design):
    if method not in specs:
        raise ValueError(f"未登记的统计方法 {method}")
    spec = specs[method]
    required = set(spec["required"])
    if required - params.keys() or params.keys() - required - set(spec["optional"]):
        raise ValueError(f"{method} 参数缺失或包含未登记的字段")
    if design.get("missing", "error") not in ("error", "drop"):
        raise ValueError("missing 应为 error 或 drop")


def grouped(frame, method, params, design):
    """Validate structure and missingness without computing a rank or a test."""
    paired = (params.get("paired", design.get("paired", False))
              if method in ("permutation", "bootstrap", "effect_size")
              else method in ("paired_t", "wilcoxon", "friedman"))
    if type(paired) is not bool or any(source.get("paired", paired) is not paired for source in (params, design)):
        raise ValueError(f"{method} 与指定的配对设计冲突")
    if paired and design.get("independent_rows"):
        raise ValueError("同一被试的配对条件不是独立观测")
    value, group = params["value"], params["group"]
    subject = subject_id(params, design, repeated=paired)
    columns(frame, value, group, *([subject] if subject else []))
    series = frame[group]
    missing_group = series.isna() | series.astype("string").str.strip().eq("").fillna(False)
    if missing_group.any() and (paired or design.get("missing") != "drop"):
        raise ValueError("分组或条件标识缺失，不能确定比较范围")
    two = method not in ("kruskal", "friedman", "anova")
    levels = params.get("levels")
    validate_levels(frame, group, levels, pair=two)
    if levels is None:
        levels = list(pd.unique(series[~missing_group]))
    if method == "friedman" and len(levels) < 3:
        raise ValueError("Friedman 检验需要至少三个条件")
    if two and len(levels) != 2:
        raise ValueError("本方法仅支持两个水平，请明确指定 levels 及对比方向")
    df, notes = data(frame, value, [group], subject, design, levels=levels, repeated=paired)
    selected = series.isin(levels)
    if paired:
        # The source roster includes participants with no complete observations.
        roster = pd.unique(frame.loc[selected, subject].astype("string").str.strip())
        blocks = df.pivot(index=subject, columns=group, values=value)
        blocks = blocks.reindex(index=roster, columns=levels)
        incomplete = blocks.isna().any(axis=1)
        if incomplete.any():
            if design.get("missing") != "drop":
                raise ValueError("存在缺少一个或多个条件的被试，不能按行号或部分条件配对")
            notes.append(f"已整组排除 {int(incomplete.sum())} 名条件不完整的被试")
            blocks = blocks.loc[~incomplete]
        if len(blocks) < 2:
            raise ValueError("至少需要两名具备所有比较条件的被试")
        samples = list(blocks.to_numpy(float).T)
    else:
        _, samples = split(df, value, group, levels=levels, pair=two)
    n = sum(map(len, samples))
    details = {"value": value, "group": group, "levels": levels, "paired": paired,
               "n_by_level": list(map(len, samples)), "n": len(samples[0]) if paired else n,
               "n_observations": n,
               "n_subjects": len(samples[0]) if paired else n if subject else None,
               "n_outside_levels": int((~selected & ~missing_group).sum()),
               "n_excluded": int((selected | missing_group).sum()) - n}
    if paired:
        details["n_incomplete_subjects"] = int(incomplete.sum())
    return samples, details, notes
