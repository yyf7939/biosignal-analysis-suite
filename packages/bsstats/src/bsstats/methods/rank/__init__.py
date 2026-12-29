"""Two-sided rank comparisons and omnibus tests for observations in long form."""
from __future__ import annotations

import numpy as np
from scipy import stats

from ._samples import check_request, grouped


SPECS = {
    code: {"title": title, "required": ["value", "group"], "optional": ["levels", "subject", "paired"]}
    for code, title in (
        ("mann_whitney", "Mann–Whitney U 独立样本秩和检验"),
        ("wilcoxon", "Wilcoxon 配对符号秩检验"),
        ("kruskal", "Kruskal–Wallis 独立样本秩检验"),
        ("friedman", "Friedman 重复测量秩检验"),
    )
}


def validate(frame, method, params, design):
    check_request(method, SPECS, params, design)
    return grouped(frame, method, params, design)[1]


def _signed_rank(diff):
    """Drop zero differences. Use the observed midranks for the sign-flip null."""
    if not np.isfinite(diff).all():
        raise ValueError("配对差值超出实数范围")
    delta = diff[diff != 0]
    n = len(delta)
    if n < 2:
        raise ValueError("Wilcoxon 检验至少需要两对非零差值")
    ranks = stats.rankdata(abs(delta))
    w_plus = float(ranks[delta > 0].sum())
    w_minus = float(ranks[delta < 0].sum())
    observed = min(w_plus, w_minus)
    if n <= 50:
        # Midranks are half-integers. Counting signed subsets of doubled ranks
        # handles ties without assuming that all ranks are distinct.
        counts = [1]
        for step in (2 * ranks).astype(int):
            counts.extend([0] * step)
            for j in range(len(counts) - 1, step - 1, -1):
                counts[j] += counts[j - step]
        p = min(1.0, 2 * sum(counts[:int(2 * observed) + 1]) / (1 << n))
        inference = "exact_sign_flip"
    else:
        z = abs(w_plus - w_minus) / np.linalg.norm(ranks)
        p = 2 * stats.norm.sf(z)
        inference = "normal_midrank"
    return {"statistic": observed, "w_plus": w_plus, "w_minus": w_minus,
            "p_value": p, "alternative": "two-sided", "p_method": inference,
            "rank_biserial": (w_plus - w_minus) / (w_plus + w_minus),
            "zero_pairs": len(diff) - n, "effective_pairs": n}


def compute(frame, method, params, design):
    check_request(method, SPECS, params, design)
    samples, row, notes = grouped(frame, method, params, design)
    if method == "wilcoxon":
        row.update(_signed_rank(samples[0] - samples[1]))
        if row["zero_pairs"]:
            notes.append("Wilcoxon 检验已剔除零差值对，保留完整配对数和实际检验对数")
    elif method == "friedman":
        if np.all(np.vstack(samples) == samples[0]):
            raise ValueError("各被试的所有条件值均相同，Friedman 统计量不可估计")
        chi, p = stats.friedmanchisquare(*samples)
        df = len(samples) - 1
        row.update(statistic=chi, p_value=p, df=df, p_method="chi_square",
                   kendall_w=chi / (df * len(samples[0])))
        notes.append("Friedman 的 p 值使用卡方近似，需注意小样本与条件数较少时的局限")
    elif method == "kruskal":
        h, p = stats.kruskal(*samples)
        row.update(statistic=h, p_value=p, df=len(samples) - 1, p_method="chi_square")
        if min(row["n_by_level"]) < 5:
            notes.append("存在不足 5 个观测的组，Kruskal–Wallis 卡方近似可能不稳定")
    else:
        x, y = samples
        distinct = len(np.unique(np.concatenate(samples)))
        if distinct <= 1:
            raise ValueError("全部观测相同，无法估计有效秩差异")
        exact = distinct == row["n"] and min(len(x), len(y)) <= 8 and row["n"] <= 200
        mode = "exact" if exact else "asymptotic"
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided", method=mode)
        row.update(statistic=u, p_value=p, p_method=mode, alternative="two-sided",
                   rank_biserial=2 * u / (len(x) * len(y)) - 1)
        if not exact and min(len(x), len(y)) <= 8:
            notes.append("小样本含并列秩或组规模悬殊，Mann–Whitney 使用渐近近似")
    if not np.isfinite([row["statistic"], row["p_value"]]).all():
        raise ValueError("无法得到有限的检验统计量和 p 值")
    return {"rows": [row], "warnings": notes}
