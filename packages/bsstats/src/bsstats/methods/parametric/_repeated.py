"""One within-subject factor, optionally crossed with one between-subject factor."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def align(df, value, factors, subject, levels, design, notes):
    within = factors[0]
    if len(levels) < 2 or not set(levels) <= set(df[within]):
        raise ValueError("重复测量至少需要两个有观测的条件，某些水平可能全部缺失")
    wide = df.pivot(index=subject, columns=within, values=value).reindex(columns=levels)
    incomplete = wide.isna().any(axis=1)
    if incomplete.any():
        if design.get("missing") != "drop":
            raise ValueError(f"有 {int(incomplete.sum())} 名被试的配对不完整")
        notes.append(f"已整人剔除 {int(incomplete.sum())} 名条件不完整的被试")
        wide = wide.loc[~incomplete]
    if len(wide) < 2:
        raise ValueError("完整配对不足两名被试")
    if len(factors) == 1:
        return wide.to_numpy(float), None
    between = factors[1]
    assignments = df.groupby(subject, observed=True)[between]
    if assignments.nunique().ne(1).any():
        raise ValueError("同一被试跨越多个独立组")
    groups = assignments.first().reindex(wide.index)
    if groups.nunique() != df[between].nunique() or groups.nunique() < 2:
        raise ValueError("组间因素需要至少两组，且每组均有完整配对")
    if groups.value_counts().min() < 2:
        raise ValueError("每组至少需要两名完整配对的被试")
    return wide.to_numpy(float), groups.to_numpy()


def _effect(name, ss, df1, error, df2, epsilon=None):
    if not np.isfinite([ss, error]).all() or error <= 0 or df2 <= 0:
        raise ValueError(f"{name} 对应的误差项无变异或自由度不足")
    f = (ss / df1) / (error / df2)
    raw = stats.f.sf(f, df1, df2)
    result = {"term": name, "statistic": f, "sum_sq": ss, "error_sum_sq": error,
              "df1": df1, "df2": df2, "partial_eta_sq": ss / (ss + error),
              "p_uncorrected": raw, "p_value": raw, "correction": "none"}
    if epsilon is not None:
        num, den = epsilon * df1, epsilon * df2
        result.update(epsilon_gg=epsilon, corrected_df1=num, corrected_df2=den,
                      p_value=stats.f.sf(f, num, den), correction="Greenhouse-Geisser")
    return result


def repeated_anova(matrix, groups, value, factors, levels, notes):
    n, k = matrix.shape
    labels = list(pd.unique(groups)) if groups is not None else []
    blocks = [matrix[groups == g] for g in labels] if labels else [matrix]
    sizes = np.asarray([len(b) for b in blocks])
    g = len(blocks)
    means = np.stack([block.mean(axis=0) for block in blocks])
    profiles = means - means.mean(axis=1, keepdims=True)
    centered = [block - block.mean(axis=1, keepdims=True) for block in blocks]
    residual = np.vstack([rows - center for rows, center in zip(centered, profiles)])
    scatter = residual.T @ residual
    error = float(np.trace(scatter))
    if error <= 0 or not np.isfinite(error):
        raise ValueError("被试内残差无变异，无法进行重复测量检验")
    epsilon = None
    if k > 2:
        # A normalized scatter matrix avoids squaring large raw sums of squares.
        ratio = np.sum((scatter / error)**2)
        epsilon = float(np.clip(1 / ((k - 1) * ratio), 1 / (k - 1), 1))
        notes.append("被试内效应与交互作用使用 Greenhouse–Geisser 自由度校正，同时提供原始 p 值")
    residual_df = (n - g) * (k - 1)
    rows = []
    if groups is not None:
        group_means = means.mean(axis=1)
        between_ss = k * np.sum(sizes * (group_means - matrix.mean())**2)
        between_error = k * sum(np.sum((block.mean(axis=1) - group_means[i])**2)
                                for i, block in enumerate(blocks))
        rows.append(_effect(factors[1], between_ss, g - 1, between_error, n - g))
    # Test the equally weighted marginal condition means. Reciprocal cell sizes
    # determine the variance of the average profile in an unbalanced design.
    within_ss = np.sum(profiles.mean(axis=0)**2) * g**2 / np.sum(1 / sizes)
    rows.append(_effect(factors[0], within_ss, k - 1, error, residual_df, epsilon))
    if groups is not None:
        overall = np.average(profiles, axis=0, weights=sizes)
        interaction_ss = np.sum(sizes[:, None] * (profiles - overall)**2)
        rows.append(_effect(" × ".join(factors), interaction_ss, (g - 1) * (k - 1),
                            error, residual_df, epsilon))
        notes.append("被试内主效应按组等权估计。组间主效应基于每名被试的跨条件均值")
    for row in rows:
        row.update(value=value, n_subjects=n, n_observations=n * k, levels=levels,
                   groups=labels, group_sizes=sizes.tolist())
    cells = [{"group": labels[i] if labels else None, "condition": level, "n": len(block),
              "mean": means[i, j], "sd": block[:, j].std(ddof=1)}
             for i, block in enumerate(blocks) for j, level in enumerate(levels)]
    return {"rows": rows, "warnings": notes, "tables": {"cells": cells}}
