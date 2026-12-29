"""Review-first randomization tests. Randomness is local to each approved call."""
from __future__ import annotations

from itertools import combinations, permutations, product
from math import comb, isfinite

import numpy as np
import pandas as pd

from ..assumptions._data import data, subject_id
from ..rank._samples import check_request, grouped


SPECS = {
    "permutation": {"title": "两水平双侧均值差置换检验",
                    "required": ["value", "group"],
                    "optional": ["subject", "paired", "levels", "n_permutations", "seed"]},
    "trend": {"title": "单序列双侧线性斜率置换检验",
              "required": ["value", "time"],
              "optional": ["subject", "n_permutations", "seed"]},
}


def _settings(method, params, design):
    check_request(method, SPECS, params, design)
    seed = params.get("seed", design.get("seed", 42))
    budget = params.get("n_permutations", 9999)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed 须为非负整数")
    if type(budget) is not int or not 1 <= budget <= 1_000_000:
        raise ValueError("n_permutations 须为 1 至 1000000 的整数")
    return seed, budget


def _sequence(frame, params, design):
    value, time = params["value"], params["time"]
    subject = subject_id(params, design)
    if "time" in design and design["time"] != time:
        raise ValueError("趋势时间列与 design.time 不一致")
    df, notes = data(frame, value, [time], subject, design, independent=False)
    if subject and df[subject].nunique() != 1:
        raise ValueError("trend 仅接受单被试单序列，不能合并多名被试的时间轴")
    for role in ("channel", "visit", "trial", "condition"):
        key = design.get(role)
        if key and key != time and frame[key].nunique(dropna=False) > 1:
            raise ValueError(f"检测到多个 {role} 水平，请先选择单条时间序列")
    if pd.api.types.is_datetime64_any_dtype(df[time]) or pd.api.types.is_timedelta64_dtype(df[time]):
        raise ValueError("time 请使用明确单位的实数时间")
    raw = pd.to_numeric(df[time], errors="coerce")
    if pd.api.types.is_complex_dtype(raw):
        raise ValueError("时间不能为复数")
    t = raw.to_numpy(dtype=float, na_value=np.nan)
    if len(t) < 3 or not np.isfinite(t).all() or len(np.unique(t)) != len(t):
        raise ValueError("趋势检验至少需要三个不同且有限的时间点")
    notes.append("斜率检验要求零假设下观测可交换。重叠时间窗或自相关可能使普通置换失效")
    if not subject:
        notes.append("未指定被试列，无法核验是否为同一人的单段记录")
    row = {"time": time, "value": value, "n": len(df), "n_excluded": len(frame) - len(df),
           "n_subjects": 1 if subject else None}
    return (t, df[value].to_numpy(float)), row, notes


def _prepare(frame, method, params, design):
    if method == "trend":
        return _sequence(frame, params, design)
    return grouped(frame, method, params, design)


def validate(frame, method, params, design):
    _settings(method, params, design)
    return _prepare(frame, method, params, design)[1]


def _randomization(method, paired, a, b, budget, rng):
    """Enumerate the null if within budget. Otherwise draw with replacement."""
    n = len(a)
    if method == "trend":
        x, y = a - a.mean(), b - b.mean()
        divisor = float(x @ x)
        if not isfinite(divisor) or divisor <= 0 or np.ptp(b) == 0:
            raise ValueError("趋势数据恒定或时间尺度无效")
        observed = float(x @ y / divisor)
        count = 1
        for k in range(2, n + 1):
            count *= k
            if count > budget:
                break
        exact = count <= budget
        draws = (permutations(y) if exact else (rng.permutation(y) for _ in range(budget)))
        return observed, (x @ draw / divisor for draw in draws), exact, "time_permutation"
    if paired:
        delta = a - b
        observed = float(delta.mean())
        exact = n < budget.bit_length()
        signs = (product((-1, 1), repeat=n) if exact
                 else (rng.choice((-1, 1), size=n) for _ in range(budget)))
        return observed, (delta @ s / n for s in signs), exact, "paired_sign_flip"
    values = np.concatenate((a, b))
    observed = float(a.mean() - b.mean())
    # For k <= N/2, C(N, k) >= 2**k. Avoid constructing huge integers.
    k = min(n, len(b))
    exact = len(values) <= budget and k < budget.bit_length() and comb(len(values), k) <= budget
    if exact:
        def enumerate_labels():
            mask = np.zeros(len(values), dtype=bool)
            for indices in combinations(range(len(values)), n):
                mask.fill(False)
                mask[list(indices)] = True
                yield values[mask].mean() - values[~mask].mean()
        draws = enumerate_labels()
    else:
        draws = (sample[:n].mean() - sample[n:].mean()
                 for sample in (rng.permutation(values) for _ in range(budget)))
    return observed, draws, exact, "independent_labels"


def compute(frame, method, params, design):
    seed, budget = _settings(method, params, design)
    samples, row, notes = _prepare(frame, method, params, design)
    observed, draws, exact, scheme = _randomization(
        method, row.get("paired", False), *samples, budget, np.random.default_rng(seed))
    if not isfinite(observed):
        raise ValueError("观测统计量非有限，请核对输入尺度")
    threshold = abs(observed) * (1 - 100 * np.finfo(float).eps)
    exceed = 0
    total = 0
    for total, score in enumerate(draws, 1):
        if not isfinite(score):
            raise ValueError("置换统计量非有限，已停止")
        exceed += int(abs(score) >= threshold)
    p = exceed / total if exact else (exceed + 1) / (total + 1)
    row.update(estimate=observed, statistic=observed, p_value=p, alternative="two-sided",
               estimate_type="slope" if method == "trend" else "mean_first_minus_second",
               scheme=scheme, seed=seed, n_permutations=total, requested_permutations=budget,
               p_method="exact" if exact else "monte_carlo_add_one")
    return {"rows": [row], "warnings": notes}
