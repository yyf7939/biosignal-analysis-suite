"""Independent table tests, effect estimates, post-hoc contrasts and multiplicity."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..assumptions._data import columns, data, split, subject_id, validate_levels
from ..rank._samples import grouped


_ADJUST = ("bonferroni", "holm", "fdr_bh")
_BINARY = ("bootstrap", "effect_size")
_CONTINGENCY = ("chi_square", "fisher")


def _spec(title, required, *optional):
    return {"title": title, "required": required.split(), "optional": list(optional)}


SPECS = {
    "chi_square": _spec("Pearson 卡方独立性检验", "x y", "subject"),
    "fisher": _spec("Fisher 双侧精确检验", "x y", "subject"),
    "effect_size": _spec("Cohen d 或配对 dz 与非中心 t 区间", "value group", "subject", "levels", "paired"),
    "bootstrap": _spec("均值差 Bootstrap 百分位区间", "value group", "subject", "levels", "paired",
                       "seed", "n_resamples"),
    "tukey": _spec("Tukey–Kramer 两两比较", "value group", "subject", "levels"),
    "games_howell": _spec("Games–Howell 两两比较", "value group", "subject", "levels"),
    "dunn": _spec("Dunn 秩和事后比较", "value group", "subject", "levels", "correction"),
    "p_adjust": _spec("多重比较校正", "value", "correction"),
    "bonferroni": _spec("Bonferroni 校正", "value"),
    "holm": _spec("Holm 校正", "value"),
    "fdr_bh": _spec("Benjamini–Hochberg FDR 校正", "value"),
}


def validate(frame, method, params, design):
    if method not in SPECS:
        raise ValueError(f"未知推断方法 {method}")
    if "correction" in params and params["correction"] not in _ADJUST:
        raise ValueError("correction 仅支持 bonferroni、holm、fdr_bh")
    if method in (*_ADJUST, "p_adjust"):
        columns(frame, params["value"])
        return
    paired = params.get("paired", design.get("paired", False)) if method in _BINARY else False
    if type(paired) is not bool:
        raise ValueError("paired 应为布尔值")
    subject = subject_id(params, design, repeated=paired)
    ids = [subject] if subject else []
    if method in _CONTINGENCY:
        columns(frame, params["x"], params["y"], *ids)
        return
    columns(frame, params["value"], params["group"], *ids)
    validate_levels(frame, params["group"], params.get("levels"), pair=method in _BINARY)
    if method == "bootstrap":
        count, seed = params.get("n_resamples", 5000), params.get("seed", design.get("seed", 42))
        if type(count) is not int or not 100 <= count <= 1000000 or type(seed) is not int or seed < 0:
            raise ValueError("需要 100 至 1000000 次重采样及非负整数种子")
    if method in _BINARY:
        return grouped(frame, method, params, design)[1]


def _adjust(p, method):
    values = np.asarray(p, dtype=float)
    if not values.size or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("校正的 p 值须完整且介于 0 和 1 之间")
    if method == "fdr_bh":
        return stats.false_discovery_control(values, method="bh")
    if method == "bonferroni":
        return np.minimum(1, len(values) * values)
    order = np.argsort(values)
    out = np.empty_like(values)
    out[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return out


def _contingency(frame, method, params, design):
    x, y = params["x"], params["y"]
    subject = subject_id(params, design)
    notes = []
    temp = frame[[x, y] + ([subject] if subject else [])].copy()
    missing = temp.isna() | temp.astype("string").apply(lambda col: col.str.strip().eq(""))
    if subject and missing[subject].any():
        raise ValueError("被试标识缺失")
    if missing.any(axis=None):
        if design["missing"] != "drop":
            raise ValueError("列联表包含缺失值")
        notes.append(f"已排除 {int(missing.any(axis=1).sum())} 条缺失记录")
        temp = temp.loc[~missing.any(axis=1)]
    if subject and temp[subject].astype("string").str.strip().duplicated().any():
        raise ValueError("独立列联表要求每名被试只贡献一次观测")
    if not subject:
        notes.append("未提供被试编号，按行独立处理")
    labels_x, labels_y = list(pd.unique(temp[x])), list(pd.unique(temp[y]))
    if min(len(labels_x), len(labels_y)) < 2:
        raise ValueError("两个分类变量都至少需要两个水平")
    # Encode the supplied order explicitly, including mixed string/number labels.
    counts = np.zeros((len(labels_x), len(labels_y)), dtype=np.int64)
    np.add.at(counts, (pd.factorize(temp[x], sort=False)[0], pd.factorize(temp[y], sort=False)[0]), 1)
    result = {"x": x, "y": y, "x_levels": labels_x, "y_levels": labels_y, "n": len(temp)}
    if method == "fisher":
        if counts.shape != (2, 2):
            raise ValueError("当前 Fisher 检验要求 2 × 2 列联表")
        odds, p = stats.fisher_exact(counts, alternative="two-sided")
        if not np.isfinite(odds):
            notes.append("零单元格使样本比值比无穷大，仅报告双侧精确 p 值")
        result.update(odds_ratio=odds if np.isfinite(odds) else None, p_value=p)
    else:
        chi, p, df, expected = stats.chi2_contingency(counts, correction=False)
        result.update(statistic=chi, p_value=p, df=df, continuity_correction=False,
                      cramers_v=np.sqrt(chi / (len(temp) * (min(counts.shape) - 1))))
        if np.min(expected) < 5:
            notes.append("部分期望频数低于 5，卡方近似可能不可靠")
    cells = []
    for i, j in np.ndindex(counts.shape):
        cell = {"x_level": labels_x[i], "y_level": labels_y[j], "count": counts[i, j]}
        if method == "chi_square":
            cell["expected"] = expected[i, j]
        cells.append(cell)
    return {"rows": [result], "tables": {"counts": cells}, "warnings": notes}


def _effect(a, b, paired, alpha):
    delta = np.mean(a - b) if paired else np.mean(a) - np.mean(b)
    if paired:
        df, sd, scale = len(a) - 1, np.std(a - b, ddof=1), np.sqrt(len(a))
    else:
        df = len(a) + len(b) - 2
        sd = np.sqrt(sum(np.var(x, ddof=1) * (len(x) - 1) for x in (a, b)) / df)
        scale = 1 / np.sqrt(1 / len(a) + 1 / len(b))
    if sd <= 0 or not np.isfinite([delta, sd]).all():
        raise ValueError("标准化效应量缺少有效标准差")
    observed = (delta / sd) * scale

    def bound(prob):
        width = 4 * (abs(observed) + 10)
        root = optimize.brentq(lambda nc: stats.nct.cdf(observed, df, nc) - prob,
                               -width, width)
        return root / scale

    return {"estimate": delta / sd, "effect": "cohen_dz" if paired else "cohen_d_pooled",
            "difference": delta, "ci_method": "noncentral_t", "ci_level": 1 - alpha,
            "ci_low": bound(1 - alpha / 2), "ci_high": bound(alpha / 2)}


def _bootstrap(a, b, paired, params, design):
    seed = params.get("seed", design["seed"])
    count = params.get("n_resamples", 5000)
    rng = np.random.default_rng(seed)
    # Keep entire repeated pairs together, or independently resample each group.
    draws = np.empty(count)
    for i in range(count):
        left = rng.integers(0, len(a), size=len(a))
        right = left if paired else rng.integers(0, len(b), size=len(b))
        draws[i] = a[left].mean() - b[right].mean()
    if not np.isfinite(draws).all():
        raise ValueError("重采样结果超出数值范围，请核对量纲")
    alpha = design["alpha"]
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"estimate": a.mean() - b.mean(), "seed": seed, "n_resamples": count,
            "ci_level": 1 - alpha, "ci_low": low, "ci_high": high, "ci_method": "percentile",
            "resampling_unit": "pair" if paired else "independent observation within group"}


def _posthoc(samples, labels, method, alpha, correction):
    k = len(samples)
    sizes = np.array(list(map(len, samples)))
    n = int(sizes.sum())
    pairs = list(combinations(range(k), 2))
    rows = []
    if method == "dunn":
        ranks = stats.rankdata(np.concatenate(samples))
        rank_groups = np.split(ranks, np.cumsum(sizes)[:-1])
        means = [np.mean(group) for group in rank_groups]
        variance = n * (n + 1) * stats.tiecorrect(ranks) / 12
        if variance <= 0:
            raise ValueError("全体观测秩次相同")
        for i, j in pairs:
            diff = means[i] - means[j]
            z = diff / np.sqrt(variance * (1 / sizes[i] + 1 / sizes[j]))
            rows.append({"first": labels[i], "second": labels[j], "mean_rank_diff": diff,
                         "z": z, "p_value": 2 * stats.norm.sf(abs(z)), "correction": correction})
        adjusted = _adjust([r["p_value"] for r in rows], correction)
        for row, adj in zip(rows, adjusted):
            row.update(p_corrected=adj, family_size=len(rows))
        return rows

    means = [np.mean(group) for group in samples]
    variances = np.array([a.var(ddof=1) for a in samples])
    pooled = np.dot(sizes - 1, variances) / (n - k)
    if pooled <= 0 or not np.isfinite(pooled):
        raise ValueError("组内无有效变异")
    critical = stats.studentized_range.ppf(1 - alpha, k, n - k) if method == "tukey" else None
    for i, j in pairs:
        diff = means[i] - means[j]
        if method == "tukey":
            df = n - k
            se = np.sqrt(pooled * (1 / sizes[i] + 1 / sizes[j]) / 2)
        else:
            u, v = variances[i] / sizes[i], variances[j] / sizes[j]
            if min(u, v) <= 0:
                raise ValueError("Games–Howell 需要每组存在变异")
            df = (u + v)**2 / (u**2 / (sizes[i] - 1) + v**2 / (sizes[j] - 1))
            se = np.sqrt((u + v) / 2)
            critical = stats.studentized_range.ppf(1 - alpha, k, df)
        q = abs(diff) / se
        adj = stats.studentized_range.sf(q, k, df)
        if not np.isfinite([adj, q, critical]).all():
            raise ValueError("学生化极差统计量或区间不可估")
        rows.append({"first": labels[i], "second": labels[j], "estimate": diff,
                     "q": q, "df": df, "family_size": len(pairs), "p_corrected": adj,
                     "ci_level": 1 - alpha, "ci_low": diff - critical * se,
                     "ci_high": diff + critical * se})
    return rows


def compute(frame, method, params, design):
    validate(frame, method, params, design)
    if method in _CONTINGENCY:
        return _contingency(frame, method, params, design)
    value = params["value"]
    if method in (*_ADJUST, "p_adjust"):
        col = frame[value]
        if pd.api.types.is_datetime64_any_dtype(col) or pd.api.types.is_timedelta64_dtype(col):
            raise ValueError("p 值列必须为实数列")
        p = pd.to_numeric(col, errors="raise")
        if pd.api.types.is_complex_dtype(p):
            raise ValueError("p 值列不能是复数")
        p = p.to_numpy(float, na_value=np.nan)
        correction = params.get("correction", "fdr_bh") if method == "p_adjust" else method
        adjusted = _adjust(p, correction)
        return {"rows": [{"position": i + 1, "p_value": x, "p_corrected": adjusted[i],
                          "family_size": len(p), "correction": correction} for i, x in enumerate(p)],
                "warnings": []}

    group, levels = params["group"], params.get("levels")
    paired = params.get("paired", design.get("paired", False)) if method in _BINARY else False
    subject = subject_id(params, design, repeated=paired)
    if method in _BINARY:
        samples, sample, notes = grouped(frame, method, params, design)
        a, b = samples
        row = (_effect(a, b, paired, design["alpha"]) if method == "effect_size"
               else _bootstrap(a, b, paired, params, design))
        row.update(sample, contrast="first - second", sizes=[len(a), len(b)])
        rows = [row]
    else:
        df, notes = data(frame, value, [group], subject, design, levels=levels)
        levels, samples = split(df, value, group, levels)
        rows = _posthoc(samples, levels, method, design["alpha"], params.get("correction", "holm"))
        for row in rows:
            row.update(sizes=list(map(len, samples)), levels=levels)
    return {"rows": rows, "warnings": notes}
