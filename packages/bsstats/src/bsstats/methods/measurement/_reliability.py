"""Balanced, complete wide-table ICC and absolute measurement error."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def icc_options(params):
    unit = params.get("unit", "single")
    if unit not in ("single", "average"):
        raise ValueError("unit 仅支持 single 或 average")
    if "reliability" in params:
        r = params["reliability"]
        if type(r) not in (int, float) or not 0 <= r <= 1:
            raise ValueError("外部信度系数必须在 0 至 1 之间")
        if "model" in params or "definition" in params:
            raise ValueError("使用外部信度时无法重新指定 ICC 模型或定义")
        return None, None, unit
    model = params.get("model", "two_way_random")
    definition = params.get("definition", "absolute")
    if model not in ("one_way", "two_way_random", "two_way_mixed"):
        raise ValueError("model 应为 one_way、two_way_random 或 two_way_mixed")
    if definition not in ("absolute", "consistency"):
        raise ValueError("definition 应为 absolute 或 consistency")
    if model == "one_way" and definition != "absolute":
        raise ValueError("单因素随机模型仅支持绝对一致")
    return model, definition, unit


def reliability_result(x, method, params):
    n, k = x.shape
    model, definition, unit = icc_options(params)
    row = {"unit": unit, "n_measurements": k}
    if "reliability" in params:
        # A supplied coefficient must describe the declared reference score.
        reference = x[:, 0] if unit == "single" else x.mean(axis=1)
        sd = reference.std(ddof=1)
        if sd <= 0:
            raise ValueError("参照测量没有变异，不能使用外部信度估计测量标准误")
        sem = sd * np.sqrt(1 - params["reliability"])
        row.update(reliability=params["reliability"], reference_sd=sd,
                   source="external", reference="first_column" if unit == "single" else "average")
    else:
        row_means = x.mean(axis=1, keepdims=True)
        ms_subject = k * row_means.var(ddof=1)
        centered = x - row_means
        if model == "one_way":
            residual = np.sum(centered ** 2) / (n * (k - 1))
            error = residual
        else:
            ms_rater = n * x.mean(axis=0).var(ddof=1)
            residual = np.sum((centered - centered.mean(axis=0)) ** 2) / ((n - 1) * (k - 1))
            # Include the rater mean offset only for absolute agreement.
            error = residual + ((ms_rater - residual) / n if definition == "absolute" else 0)
            row["ms_rater"] = ms_rater
        between = (ms_subject - residual) / k
        error /= k if unit == "average" else 1
        denominator = between + error
        if denominator <= 0:
            raise ValueError("ICC 方差分母非正，无法估计")
        icc = between / denominator
        row.update(model=model, definition=definition, ms_subject=ms_subject,
                   ms_residual=residual, icc=icc, source="anova")
        if method == "icc":
            return dict(row, estimate=icc)
        sem = np.sqrt(error)
    row.update(sem=sem, estimate=sem)
    if method == "mdc":
        confidence = params.get("confidence", 0.95)
        mdc = norm.isf((1 - confidence) / 2) * np.sqrt(2) * sem
        row.update(confidence=confidence, mdc=mdc, estimate=mdc)
    return row
