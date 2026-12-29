"""A priori independent, paired and balanced-design power calculations."""
from __future__ import annotations

import math
from fractions import Fraction


_TESTS = {
    "one_sample_t": ("cohen_d", "participants"),
    "paired_t": ("cohen_dz", "complete_pairs"),
    "two_sample_t": ("cohen_d", "group_1"),
    "anova": ("cohen_f", "total_participants"),
}
SPECS = {
    method: {"title": title, "required": ["test", "effect_size", parameter],
             "optional": ["alpha", "alternative", "ratio", "groups"],
             "dependencies": ["statsmodels"], "no_data": True}
    for method, title, parameter in (
        ("power", "统计功效", "n"),
        ("sample_size", "目标功效所需样本量", "power"),
    )
}


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _allocation(n, ratio):
    # Round the requested decimal ratio, not a binary approximation such as
    # 100 * 0.07 -> 7.000000000000001.
    return math.ceil(n * Fraction(str(ratio)))


def validate(frame, method, params, design):
    if method not in SPECS:
        raise ValueError(f"未知研究设计方法 {method}")
    spec = SPECS[method]
    required = set(spec["required"])
    if required - params.keys() or params.keys() - required - set(spec["optional"]):
        raise ValueError(f"{method} 参数不完整或包含未知项")
    test = params["test"]
    if not isinstance(test, str) or test not in _TESTS:
        raise ValueError(f"test 支持 {', '.join(_TESTS)}")
    if "paired" in design and (test == "paired_t") != design["paired"]:
        raise ValueError("功效检验与指定的配对关系冲突")
    alpha = params.get("alpha", design.get("alpha", 0.05))
    if not _finite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha 须在 0 与 1 之间")
    if not _finite(params["effect_size"]) or params["effect_size"] <= 0:
        raise ValueError(f"effect_size 须提供 {_TESTS[test][0]} 的正数幅度")
    if test == "anova":
        groups = params.get("groups")
        if type(groups) is not int or groups < 2:
            raise ValueError("单因素 ANOVA 需要 groups 指定至少两组")
        if "alternative" in params:
            raise ValueError("ANOVA 使用上尾 F 检验，不指定 alternative")
    elif "groups" in params or params.get("alternative", "two-sided") not in ("two-sided", "larger", "smaller"):
        raise ValueError("t 检验不指定 groups，alternative 可选 two-sided、larger 或 smaller")
    if test == "two_sample_t":
        ratio = params.get("ratio", 1)
        if not _finite(ratio) or ratio <= 0:
            raise ValueError("ratio 应为正数，表示第二组与第一组的人数比")
    elif "ratio" in params:
        raise ValueError("只有独立双样本 t 检验使用 ratio")
    if method == "power":
        n = params["n"]
        if type(n) is not int or n < 2:
            raise ValueError("n 须为至少 2 的整数")
        if test == "two_sample_t" and _allocation(n, ratio) < 2:
            raise ValueError("第二组至少需要 2 人")
        if test == "anova" and (n < 2 * groups or n % groups):
            raise ValueError("仅支持平衡 ANOVA，n 为可均分且每组至少 2 人的总人数")
    else:
        target = params["power"]
        if not _finite(target) or not alpha < target < 1:
            raise ValueError("目标 power 须大于 alpha 且小于 1")


def compute(frame, method, params, design):
    validate(frame, method, params, design)
    from statsmodels.stats.power import FTestAnovaPower, TTestIndPower, TTestPower

    test = params["test"]
    effect = params["effect_size"]
    ratio = params.get("ratio", 1.0)
    groups = params.get("groups", 1)
    alpha = params.get("alpha", design.get("alpha", 0.05))
    alt = "upper_f" if test == "anova" else params.get("alternative", "two-sided")
    signed = -effect if alt == "smaller" else effect

    def achieved(n):
        if test == "anova":
            result = FTestAnovaPower().power(effect, nobs=n, alpha=alpha, k_groups=groups)
        elif test == "two_sample_t":
            n2 = _allocation(n, ratio)
            result = TTestIndPower().power(signed, nobs1=n, alpha=alpha, ratio=n2 / n, alternative=alt)
        else:
            result = TTestPower().power(signed, nobs=n, alpha=alpha, alternative=alt)
        if not math.isfinite(result) or not 0 <= result <= 1:
            raise ValueError("功效超出数值稳定范围，无法确定样本量")
        return float(result)

    if method == "power":
        n = params["n"]
        actual = achieved(n)
    else:
        target = params["power"]
        # Search integer allocations. Ceiling decisions affect power for unequal groups.
        low, high = 1, 2
        while True:
            valid = test != "two_sample_t" or _allocation(high, ratio) >= 2
            if valid and achieved(high * groups) >= target:
                break
            if high >= 2**31:
                raise ValueError("目标功效超出整数搜索范围，请核对效应量和分配比例")
            low, high = high, high * 2
        while low + 1 < high:
            mid = (low + high) // 2
            valid = test != "two_sample_t" or _allocation(mid, ratio) >= 2
            if valid and achieved(mid * groups) >= target:
                high = mid
            else:
                low = mid
        n = high * groups
        actual = achieved(n)
        if actual < target:
            raise ValueError("最终样本量未达到目标功效")
    metric, unit = _TESTS[test]
    row = {"test": test, "alpha": alpha, "alternative": alt,
           "effect_type": metric, "effect_size": effect, "n": n, "n_unit": unit,
           "n_total": n, "power": actual, "estimate": n if method == "sample_size" else actual}
    if method == "sample_size":
        row["target_power"] = params["power"]
    notes = ["按预先指定的标准化效应量规划，人数未包含脱落调整"]
    if test == "anova":
        row.update(groups=groups, n_per_group=n // groups)
        notes.append("单因素独立组设计，假设各组等方差、等人数")
    elif test == "two_sample_t":
        n2 = _allocation(n, ratio)
        row.update(n1=n, n2=n2, n_total=n + n2, requested_ratio=ratio, actual_ratio=n2 / n)
        notes.append("按等方差独立样本 t 检验计算，第二组人数按比例向上取整")
    elif test == "paired_t":
        notes.append("n 表示完整配对数，效应量为差值均值绝对值除以差值标准差")
    return {"rows": [row], "warnings": notes}
