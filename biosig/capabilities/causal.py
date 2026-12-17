"""Causal analysis capabilities."""

from __future__ import annotations

import numpy as np
from scipy import stats as spstats

from ..contracts import (
    CapabilitySpec,
    CausalResult,
    ModuleResult,
    PortSpec,
    RunContext,
    SkipStep,
)
from ..registry import register
from .util import BaseCapability, as_epochs, finite


@register("causal.granger")
class GrangerCausality(BaseCapability):
    spec = CapabilitySpec(
        name="causal.granger",
        version="1.0.0",
        title="Granger 因果",
        description="双变量 VAR 的 F 检验；矩阵方向为 target x source，并给出解析 p 值。",
        stage="causal",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"causal": PortSpec("causal", "causal", True, "因果矩阵与 p 值")},
        params_schema={
            "type": "object",
            "properties": {
                "channels": {"type": "array"},
                "maxlag": {"type": "integer", "minimum": 1, "maximum": 50},
                "n_permutations": {"type": "integer", "minimum": 0},
                "seed": {"type": "integer"},
            },
            "required": ["channels"],
            "additionalProperties": False,
        },
        limitations=["Granger 依赖平稳性与线性 VAR 假设；不能等同于物理因果"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        channels = [c for c in params["channels"] if c in epochs.ch_names]
        if len(channels) < 2:
            raise SkipStep("Granger needs at least two selected channels")
        idx = [epochs.ch_names.index(c) for c in channels]
        maxlag = int(params.get("maxlag", 5))
        n = len(channels)
        f_mat = np.zeros((n, n), dtype=np.float64)
        p_mat = np.ones((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                fs, ps = [], []
                for epoch in epochs.data:
                    data = finite(epoch[idx])
                    try:
                        f, p = _granger_pair(data[j], data[i], maxlag)
                    except ValueError:
                        continue
                    fs.append(f)
                    ps.append(p)
                if fs:
                    f_mat[i, j] = float(np.mean(fs))
                    p_mat[i, j] = float(np.mean(ps))
        result = CausalResult(
            matrix=f_mat,
            pvalues=p_mat,
            ch_names=channels,
            method="granger",
            lag=maxlag,
            metadata={
                "matrix_orientation": "target_x_source",
                "interpretation": "F statistic; larger = stronger source->target prediction gain",
                "n_epochs": epochs.n_epochs,
            },
        )
        return ModuleResult(
            outputs={"causal": result},
            metrics={"max_f": float(np.max(f_mat)), "min_p": float(np.min(p_mat))},
        )


@register("causal.transfer_entropy")
class TransferEntropy(BaseCapability):
    spec = CapabilitySpec(
        name="causal.transfer_entropy",
        version="1.0.0",
        title="转移熵",
        description="基于分箱的转移熵，捕捉非线性有向依赖；矩阵方向为 target x source。",
        stage="causal",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"causal": PortSpec("causal", "causal", True, "转移熵矩阵")},
        params_schema={
            "type": "object",
            "properties": {
                "channels": {"type": "array"},
                "bins": {"type": "integer", "minimum": 2, "maximum": 20},
                "history": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["channels"],
            "additionalProperties": False,
        },
        limitations=["分箱估计对样本量敏感；长 epoch 更可靠"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        channels = [c for c in params["channels"] if c in epochs.ch_names]
        if len(channels) < 2:
            raise SkipStep("transfer entropy needs at least two channels")
        idx = [epochs.ch_names.index(c) for c in channels]
        bins = int(params.get("bins", 6))
        history = int(params.get("history", 1))
        n = len(channels)
        matrix = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                values = []
                for epoch in epochs.data:
                    data = finite(epoch[idx])
                    values.append(_transfer_entropy(data[j], data[i], bins, history))
                matrix[i, j] = float(np.mean(values)) if values else 0.0
        result = CausalResult(
            matrix=matrix,
            ch_names=channels,
            method="transfer_entropy",
            metadata={"matrix_orientation": "target_x_source", "bins": bins, "history": history},
        )
        return ModuleResult(outputs={"causal": result}, metrics={"max_te": float(np.max(matrix))})


def _granger_pair(source: np.ndarray, target: np.ndarray, maxlag: int) -> tuple[float, float]:
    n = len(target)
    if n < 3 * maxlag + 5:
        raise ValueError("series too short for the requested lag")
    y = target[maxlag:]
    rows_r, rows_u = [], []
    for t in range(maxlag, n):
        target_lags = [target[t - k] for k in range(1, maxlag + 1)]
        source_lags = [source[t - k] for k in range(1, maxlag + 1)]
        rows_r.append([1.0] + target_lags)
        rows_u.append([1.0] + target_lags + source_lags)
    Xr = np.asarray(rows_r)
    Xu = np.asarray(rows_u)
    br, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    bu, *_ = np.linalg.lstsq(Xu, y, rcond=None)
    rss_r = float(np.sum((y - Xr @ br) ** 2))
    rss_u = float(np.sum((y - Xu @ bu) ** 2))
    df1 = maxlag
    df2 = len(y) - Xu.shape[1]
    if df2 <= 0 or rss_u <= 0:
        raise ValueError("ill-conditioned VAR")
    f = ((rss_r - rss_u) / df1) / (rss_u / df2)
    f = max(0.0, f)
    p = float(1.0 - spstats.f.cdf(f, df1, df2))
    return f, p


def _transfer_entropy(source: np.ndarray, target: np.ndarray, bins: int, history: int) -> float:
    n = len(target)
    if n < history + 3:
        return 0.0
    edges = np.quantile(np.concatenate([source, target]), np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    s = np.digitize(source, edges[1:-1])
    t = np.digitize(target, edges[1:-1])
    joint = {}
    marginal = {}
    total = 0
    for i in range(history, n - 1):
        t_hist = tuple(t[i - history : i])
        s_hist = tuple(s[i - history : i])
        key_full = (t_hist, s_hist, int(t[i + 1]))
        key_base = (t_hist, int(t[i + 1]))
        joint[key_full] = joint.get(key_full, 0) + 1
        marginal[key_base] = marginal.get(key_base, 0) + 1
        total += 1
    if total == 0:
        return 0.0
    te = 0.0
    for key, count in joint.items():
        t_hist, s_hist, nxt = key
        p_full = count / total
        p_next_given = count / sum(v for k, v in joint.items() if k[0] == t_hist and k[1] == s_hist)
        p_next = marginal[(t_hist, nxt)] / total
        p_next_given_t = marginal[(t_hist, nxt)] / sum(
            v for k, v in marginal.items() if k[0] == t_hist
        )
        te += p_full * np.log2((p_next_given + 1e-12) / (p_next_given_t + 1e-12))
    return float(max(0.0, te))