"""Statistical testing capabilities."""

from __future__ import annotations

import numpy as np
from scipy import stats as spstats

from ..contracts import CapabilitySpec, ModuleResult, PortSpec, RunContext, SkipStep, StatsResult
from ..registry import register
from .util import BaseCapability, as_features, require_labels


@register("stats.permutation_test")
class PermutationTest(BaseCapability):
    spec = CapabilitySpec(
        name="stats.permutation_test",
        version="1.0.0",
        title="置换检验",
        description="逐特征比较组间差异，置换分布求 p 值，Benjamini-Hochberg 校正，并报告效应量。",
        stage="stats",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "带标签特征")},
        output_ports={"stats": PortSpec("stats", "stats", True, "检验结果表")},
        params_schema={
            "type": "object",
            "properties": {
                "n_permutations": {"type": "integer", "minimum": 100, "maximum": 20000},
                "correction": {"type": "string", "enum": ["fdr_bh", "none"]},
                "paired": {"type": "boolean"},
                "seed": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        limitations=["配对设计须有两种条件，且 metadata.pair_ids 为每个观测明确指定配对编号"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features(inputs["features"])
        y = require_labels(features)
        classes = list(np.unique(y))
        n_perm = int(params.get("n_permutations", 500))
        rng = np.random.default_rng(int(params.get("seed", ctx.seed)))
        warnings = []
        paired = params.get("paired", False)
        if paired:
            ids = features.metadata.get("pair_ids")
            if len(classes) != 2 or not isinstance(ids, (list, tuple, np.ndarray)) or len(ids) != len(y):
                raise ValueError("配对置换需要两种条件和逐行明确的 metadata.pair_ids")
            pairs = {}
            for i, key in enumerate(ids):
                if not isinstance(key, (str, int, np.integer)) or not str(key).strip():
                    raise ValueError("配对编号必须为非空字符串或整数")
                pair = pairs.setdefault(str(key).strip(), {})
                if y[i] in pair:
                    raise ValueError("同一配对的同一条件有重复观测")
                pair[y[i]] = i
            if len(pairs) < 2 or any(set(p) != set(classes) for p in pairs.values()):
                raise ValueError("配对置换至少需要两个完整配对，不能自动转为独立样本")
            left, right = np.array([[p[c] for c in classes] for p in pairs.values()]).T
        records = []
        for j, name in enumerate(features.feature_names):
            values = np.asarray(features.X[:, j], dtype=np.float64)
            if not np.all(np.isfinite(values)):
                continue
            groups = [values[y == cls] for cls in classes]
            if any(len(g) < 2 for g in groups):
                continue
            null = np.empty(n_perm)
            if paired:
                differences = values[left] - values[right]
                observed = effect = float(differences.mean())
                for k in range(n_perm):
                    null[k] = np.mean(differences * rng.choice((-1, 1), len(differences)))
            else:
                observed, effect = _statistic(groups)
                for k in range(n_perm):
                    perm = rng.permutation(y)
                    null[k] = _statistic([values[perm == cls] for cls in classes])[0]
            p = float((1 + np.sum(np.abs(null) >= abs(observed))) / (n_perm + 1))
            records.append(
                {
                    "feature": name,
                    "statistic": float(observed),
                    "p_value": p,
                    "effect_size": float(effect),
                    "group_means": {str(cls): float(np.mean(g)) for cls, g in zip(classes, groups)},
                }
            )
        if not records:
            raise SkipStep("no feature had enough finite samples in every class")
        if params.get("correction", "fdr_bh") == "fdr_bh":
            corrected = _bh([r["p_value"] for r in records])
            for record, q in zip(records, corrected):
                record["p_corrected"] = float(q)
        else:
            for record in records:
                record["p_corrected"] = record["p_value"]
        records.sort(key=lambda r: r["p_corrected"])
        best = records[0]
        result = StatsResult(
            test="paired_sign_flip" if paired else "permutation",
            statistic=float(best["statistic"]),
            pvalue=float(best["p_value"]),
            corrected_pvalue=float(best["p_corrected"]),
            effect_size=best["effect_size"],
            per_feature=records,
            metadata={
                "n_permutations": n_perm,
                "correction": params.get("correction", "fdr_bh"),
                "n_features_tested": len(records),
                "n_significant_fdr_0.05": int(sum(1 for r in records if r["p_corrected"] < 0.05)),
                "classes": [str(c) for c in classes],
                "effect_type": "paired_mean_difference" if paired else
                               ("mean_difference" if len(classes) == 2 else "eta_squared"),
            },
        )
        return ModuleResult(
            outputs={"stats": result},
            metrics={"min_p": best["p_value"], "min_q": best["p_corrected"], "n_tested": len(records)},
            warnings=warnings,
        )


@register("stats.describe")
class Describe(BaseCapability):
    spec = CapabilitySpec(
        name="stats.describe",
        version="1.0.0",
        title="描述统计",
        description="对指定特征计算均值、标准差、标准误与 95% 置信区间。",
        stage="stats",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "特征矩阵")},
        output_ports={"stats": PortSpec("stats", "stats", True, "描述统计表")},
        params_schema={
            "type": "object",
            "properties": {"metrics": {"type": "array"}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features(inputs["features"])
        wanted = params.get("metrics") or features.feature_names
        records = []
        for name in wanted:
            if name not in features.feature_names:
                continue
            values = np.asarray(features.X[:, features.feature_names.index(name)], dtype=np.float64)
            values = values[np.isfinite(values)]
            if len(values) == 0:
                continue
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            sem = sd / np.sqrt(len(values)) if len(values) > 1 else 0.0
            ci = 1.96 * sem
            records.append(
                {"feature": name, "n": int(len(values)), "mean": mean, "sd": sd, "sem": sem, "ci_low": mean - ci, "ci_high": mean + ci}
            )
        if not records:
            raise SkipStep("no requested feature was found")
        first = records[0]
        result = StatsResult(
            test="descriptive",
            statistic=float(first["mean"]),
            pvalue=1.0,
            effect_size=None,
            ci_low=float(first["ci_low"]),
            ci_high=float(first["ci_high"]),
            per_feature=records,
            metadata={"n_features": len(records)},
        )
        return ModuleResult(outputs={"stats": result})


@register("stats.trend")
class Trend(BaseCapability):
    spec = CapabilitySpec(
        name="stats.trend",
        version="1.0.0",
        title="趋势检验",
        description="对单个特征随时间的线性斜率做置换检验；用于 EMG 疲劳等单调趋势。",
        stage="stats",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "逐窗特征")},
        output_ports={"stats": PortSpec("stats", "stats", True, "趋势检验结果")},
        params_schema={
            "type": "object",
            "properties": {
                "metric": {"type": "string"},
                "n_permutations": {"type": "integer", "minimum": 100, "maximum": 20000},
                "seed": {"type": "integer"},
            },
            "required": ["metric"],
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features(inputs["features"])
        metric = params["metric"]
        if metric not in features.feature_names:
            raise SkipStep(f"metric not found: {metric}")
        j = features.feature_names.index(metric)
        y = np.asarray(features.X[:, j], dtype=np.float64)
        times = np.asarray(features.metadata.get("window_times_s", np.arange(len(y))), dtype=np.float64)
        if len(times) != len(y) or len(y) < 4:
            raise SkipStep("not enough windows for a trend test")
        slope, intercept = np.polyfit(times, y, 1)
        predicted = slope * times + intercept
        ss_res = float(np.sum((y - predicted) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
        r2 = float(1 - ss_res / ss_tot)
        rng = np.random.default_rng(int(params.get("seed", ctx.seed)))
        n_perm = int(params.get("n_permutations", 500))
        null = np.empty(n_perm)
        for k in range(n_perm):
            shuffled = rng.permutation(y)
            null[k] = np.polyfit(times, shuffled, 1)[0]
        p = float((1 + np.sum(np.abs(null) >= abs(slope))) / (n_perm + 1))
        result = StatsResult(
            test="linear_trend_permutation",
            statistic=float(slope),
            pvalue=p,
            effect_size=r2,
            per_feature=[{"feature": metric, "slope": float(slope), "r2": r2, "p_value": p, "n": int(len(y))}],
            metadata={
                "n_permutations": n_perm,
                "metric": metric,
                "time_unit": "s",
                "subject_id": features.metadata.get("subject_id"),
                "task": features.metadata.get("task"),
                "signal_id": features.metadata.get("signal_id"),
            },
        )
        return ModuleResult(outputs={"stats": result}, metrics={"slope": float(slope), "p": p})


@register("stats.correlation")
class Correlation(BaseCapability):
    spec = CapabilitySpec(
        name="stats.correlation",
        version="1.0.0",
        title="相关分析",
        description="两个特征列之间的 Pearson/Spearman 相关及 p 值。",
        stage="stats",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "特征矩阵")},
        output_ports={"stats": PortSpec("stats", "stats", True, "相关结果")},
        params_schema={
            "type": "object",
            "properties": {
                "x": {"type": "string"},
                "y": {"type": "string"},
                "method": {"type": "string", "enum": ["pearson", "spearman"]},
            },
            "required": ["x", "y"],
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features(inputs["features"])
        if params["x"] not in features.feature_names or params["y"] not in features.feature_names:
            raise SkipStep("requested correlation columns are not present")
        x = features.X[:, features.feature_names.index(params["x"])]
        y = features.X[:, features.feature_names.index(params["y"])]
        if (params["x"] == params["y"] or len(x) < 3 or not np.isfinite(x).all()
                or not np.isfinite(y).all() or np.ptp(x) == 0 or np.ptp(y) == 0):
            raise ValueError("相关检验需要两列不同、非常数的特征和至少三对完整观测")
        method = params.get("method", "pearson")
        if method == "pearson":
            r, p = spstats.pearsonr(x, y)
        else:
            r, p = spstats.spearmanr(x, y)
        if not np.isfinite(r) or not np.isfinite(p):
            raise ValueError("未获得有效的相关系数或 p 值")
        result = StatsResult(
            test=method,
            statistic=float(r),
            pvalue=float(p),
            effect_size=float(r**2),
            per_feature=[{"x": params["x"], "y": params["y"], "r": float(r), "p_value": float(p)}],
            metadata={"n": int(len(x))},
        )
        return ModuleResult(outputs={"stats": result})


def _statistic(groups: list[np.ndarray]) -> tuple[float, float]:
    if len(groups) == 2:
        a, b = groups
        pooled = np.sqrt((np.var(a, ddof=1) / len(a)) + (np.var(b, ddof=1) / len(b))) + 1e-12
        stat = (np.mean(a) - np.mean(b)) / pooled
        return float(stat), float(np.mean(a) - np.mean(b))
    grand = np.mean(np.concatenate(groups))
    ss_between = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups)
    ss_total = np.sum((np.concatenate(groups) - grand) ** 2) + 1e-12
    stat = float(np.sqrt(ss_between / ss_total))
    return stat, float(ss_between / ss_total)


def _bh(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n)
    out[order] = q
    return out.tolist()
