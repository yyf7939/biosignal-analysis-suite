"""Right-censored, single-endpoint data; one record per participant."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _check(df, p):
    if (df[p["duration"]] < 0).any() or not df[p["event"]].isin([0., 1.]).all():
        raise ValueError("生存时间必须非负，事件列仅接受 1 表示发生、0 表示右删失")


def kaplan_meier(df, p, design):
    from lifelines import KaplanMeierFitter

    _check(df, p)
    groups = (df.groupby(p["group"], sort=False, observed=True)
              if "group" in p else [(None, df)])
    rows, curves = [], []
    for label, block in groups:
        fitter = KaplanMeierFitter(alpha=design["alpha"])
        fitter.fit(block[p["duration"]], event_observed=block[p["event"]])
        median = fitter.median_survival_time_
        events = int(block[p["event"]].sum())
        rows.append({"group": label, "group_n": len(block), "events": events,
                     "censored": len(block) - events, "median_reached": bool(np.isfinite(median)),
                     "median_survival": float(median) if np.isfinite(median) else None,
                     "confidence": 1 - design["alpha"]})
        ci = fitter.confidence_interval_survival_function_
        for time, counts in fitter.event_table.iterrows():
            low, high = ci.loc[time].to_numpy()
            curves.append({"group": label, "time": time, "at_risk": int(counts["at_risk"]),
                           "events": int(counts["observed"]), "censored": int(counts["censored"]),
                           "survival": fitter.survival_function_.loc[time].iloc[0],
                           "ci_low": low, "ci_high": high})
    return {"rows": rows, "tables": {"survival": curves},
            "warnings": ["右删失分析假定删失独立。随访期内未达到中位生存时间时保留空值。"]}


def cox(df, p, design):
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError

    _check(df, p)
    predictors = p["predictors"]
    x = df[predictors].to_numpy(float)
    events = int(df[p["event"]].sum())
    if events <= len(predictors) or np.linalg.matrix_rank(x - x.mean(axis=0)) < len(predictors):
        raise ValueError("Cox 事件数须大于协变量数，协变量不可恒定或线性相关")
    safe = [f"x{i}" for i in range(len(predictors))]
    table = pd.DataFrame(x, columns=safe)
    table["duration"] = df[p["duration"]]
    table["event"] = df[p["event"]]
    fit = CoxPHFitter(alpha=design["alpha"])
    try:
        fit.fit(table, duration_col="duration", event_col="event")
    except ConvergenceError as exc:
        raise ValueError("Cox 模型未收敛，请复核事件稀疏、共线性及完全分离") from exc
    cov = fit.variance_matrix_.to_numpy()
    if (not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() <= 0
            or not np.isfinite(fit.log_likelihood_)):
        raise ValueError("Cox 似然或方差估计不可用")
    rows = []
    for col, name in zip(safe, predictors, strict=True):
        beta, se, z, pval = fit.summary.loc[col, ["coef", "se(coef)", "z", "p"]]
        low, high = fit.confidence_intervals_.loc[col].to_numpy()
        hr, lower, upper = np.exp([beta, low, high])
        if (not np.isfinite([beta, se, z, pval, hr, lower, upper]).all()
                or min(se, hr, lower, upper) <= 0):
            raise ValueError("Cox 系数或风险比不可估计")
        rows.append({"predictor": name, "coefficient": beta, "se": se, "z": z, "p_value": pval,
                     "hazard_ratio": hr, "hr_low": lower, "hr_high": upper,
                     "confidence": 1 - design["alpha"], "events": events,
                     "log_likelihood": fit.log_likelihood_, "ties": "Efron"})
    return {"rows": rows, "warnings": [
        "采用未惩罚 Cox 模型和数值协变量。需独立复核比例风险假设、删失机制与稀疏事件。"
    ]}
