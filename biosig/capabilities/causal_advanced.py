"""Nonlinear/high-dimensional causal discovery approximations: PCMCI and DYNOTEARS-lite."""

from __future__ import annotations

import numpy as np
from scipy import stats as spstats

from ..contracts import CapabilitySpec, CausalResult, ModuleResult, PortSpec, RunContext, SkipStep
from ..registry import register
from .util import BaseCapability, as_epochs, finite


@register("causal.discovery")
class CausalDiscovery(BaseCapability):
    spec = CapabilitySpec(
        name="causal.discovery",
        version="1.0.0",
        title="PCMCI/DYNOTEARS 因果发现",
        description="滞后变量上的条件独立性/线性结构学习；PCMCI 用偏相关 PC 简化，DYNOTEARS 用滞后线性结构近似。",
        stage="causal",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"causal": PortSpec("causal", "causal", True, "因果矩阵")},
        params_schema={
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["pcmci", "dynotears"]},
                "maxlag": {"type": "integer", "minimum": 1, "maximum": 10},
                "alpha": {"type": "number", "minimum": 0.001, "maximum": 0.2},
                "channels": {"type": "array"},
            },
            "required": ["method"],
            "additionalProperties": False,
        },
        limitations=["PCMCI 为偏相关简化版，未实现完整 PC/GES；DYNOTEARS 为线性结构近似，非原始 ADMM 实现"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        channels = [c for c in params.get("channels", epochs.ch_names) if c in epochs.ch_names]
        if len(channels) < 2:
            raise SkipStep("need at least two channels")
        idx = [epochs.ch_names.index(c) for c in channels]
        data = finite(epochs.data[:, idx, :])
        # Concatenate epochs after mean-centering; lagged design.
        x = data.transpose(1, 0, 2).reshape(len(channels), -1)
        x = x - np.mean(x, axis=1, keepdims=True)
        maxlag = int(params.get("maxlag", 3))
        if x.shape[1] < 5 * maxlag:
            raise SkipStep("series too short for causal discovery")
        method = params["method"]
        if method == "pcmci":
            matrix, pvalues = _pcmci(x, maxlag, float(params.get("alpha", 0.05)))
        else:
            matrix, pvalues = _dynotears_lite(x, maxlag)
        result = CausalResult(
            matrix=matrix,
            pvalues=pvalues,
            ch_names=channels,
            method=method,
            lag=maxlag,
            metadata={
                "matrix_orientation": "target_x_source",
                "implementation": "pcmci_partial_correlation" if method == "pcmci" else "dynotears_ridge_lite",
            },
        )
        return ModuleResult(outputs={"causal": result}, metrics={"max_strength": float(np.max(matrix))})


def _lagged(x: np.ndarray, maxlag: int) -> tuple[np.ndarray, np.ndarray]:
    n, T = x.shape
    Y = x[:, maxlag:].T
    rows = []
    for t in range(maxlag, T):
        rows.append(np.concatenate([x[:, t - k] for k in range(1, maxlag + 1)]))
    return np.asarray(rows), Y


def _pcmci(x: np.ndarray, maxlag: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    n = x.shape[0]
    matrix = np.zeros((n, n))
    pvalues = np.ones((n, n))
    X, Y = _lagged(x, maxlag)
    for target in range(n):
        for source in range(n):
            if source == target:
                continue
            vals, pvals = [], []
            for lag in range(maxlag):
                s = X[:, lag * n + source]
                t = Y[:, target]
                # Partial correlation controlling for the target's own lag and
                # the strongest other lagged predictor (PC-lite).
                controls = [X[:, lag * n + target]]
                others = [j for j in range(X.shape[1]) if j != lag * n + source]
                if others:
                    corrs = [abs(np.corrcoef(X[:, j], t)[0, 1]) for j in others]
                    controls.append(X[:, others[int(np.argmax(corrs))]])
                r, p = _partial_corr(s, t, controls)
                vals.append(abs(r))
                pvals.append(p)
            best = int(np.argmax(vals))
            matrix[target, source] = vals[best]
            pvalues[target, source] = pvals[best]
    matrix[pvalues > alpha] = 0.0
    np.fill_diagonal(matrix, 0.0)
    return matrix, pvalues


def _partial_corr(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray]) -> tuple[float, float]:
    Z = np.column_stack([np.ones(len(x))] + controls) if controls else np.ones((len(x), 1))
    bx, *_ = np.linalg.lstsq(Z, x, rcond=None)
    by, *_ = np.linalg.lstsq(Z, y, rcond=None)
    rx = x - Z @ bx
    ry = y - Z @ by
    r, p = spstats.pearsonr(rx, ry)
    return float(r), float(p)


def _dynotears_lite(x: np.ndarray, maxlag: int) -> tuple[np.ndarray, np.ndarray]:
    n = x.shape[0]
    X, Y = _lagged(x, maxlag)
    # Ridge regression from all lagged sources to each target; threshold weak edges.
    lam = 1e-3 * np.trace(X.T @ X) / max(1, X.shape[1])
    B = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    matrix = np.zeros((n, n))
    pvalues = np.ones((n, n))
    for target in range(n):
        for source in range(n):
            if source == target:
                continue
            coefs = [abs(B[lag * n + source, target]) for lag in range(maxlag)]
            matrix[target, source] = max(coefs) if coefs else 0.0
    # Normalize rows and use a large-sample t approximation for p-values.
    for target in range(n):
        row = matrix[target]
        total = np.sum(row) + 1e-12
        matrix[target] = row / total
        for source in range(n):
            if matrix[target, source] > 0:
                t = matrix[target, source] * np.sqrt(max(3, X.shape[0] - 1))
                pvalues[target, source] = float(2 * (1 - spstats.t.cdf(abs(t), max(3, X.shape[0] - 1))))
    np.fill_diagonal(matrix, 0.0)
    return matrix, pvalues