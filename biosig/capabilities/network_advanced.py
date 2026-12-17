"""Network statistics: cluster permutation, directed connectivity, graph metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal as sps

from ..contracts import (
    CapabilitySpec,
    CausalResult,
    ConnectivityResult,
    FeatureSet,
    ModuleResult,
    PortSpec,
    RunContext,
    SkipStep,
    StatsResult,
)
from ..registry import register
from .util import BaseCapability, as_epochs, finite, require_labels


@register("stats.cluster_permutation")
class ClusterPermutation(BaseCapability):
    spec = CapabilitySpec(
        name="stats.cluster_permutation",
        version="1.0.0",
        title="Cluster-based permutation",
        description="对特征/时空点做阈值聚类、cluster mass 置换检验，控制多重比较。",
        stage="stats",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "带标签特征")},
        output_ports={"stats": PortSpec("stats", "stats", True, "聚类统计结果")},
        params_schema={
            "type": "object",
            "properties": {
                "adjacency": {"type": "array"},
                "threshold": {"type": "number", "minimum": 0},
                "n_permutations": {"type": "integer", "minimum": 100, "maximum": 10000},
                "seed": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        limitations=["邻接关系需与特征顺序匹配；无邻接时按一维链处理"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = as_features = inputs["features"]
        y = require_labels(features)
        if len(np.unique(y)) != 2:
            raise SkipStep("cluster permutation currently supports two groups")
        X = features.X
        stat = np.mean(X[y == np.unique(y)[0]], axis=0) - np.mean(X[y == np.unique(y)[1]], axis=0)
        threshold = float(params.get("threshold", np.std(stat)))
        active = np.abs(stat) >= threshold
        adj = _adjacency(len(stat), params.get("adjacency"))
        clusters = _components(active, adj)
        rng = np.random.default_rng(int(params.get("seed", ctx.seed)))
        n_perm = int(params.get("n_permutations", 500))
        null_masses = []
        for _ in range(n_perm):
            perm = rng.permutation(y)
            s = np.mean(X[perm == np.unique(y)[0]], axis=0) - np.mean(X[perm == np.unique(y)[1]], axis=0)
            null_masses.append(max([np.sum(np.abs(s[c])) for c in _components(np.abs(s) >= threshold, adj)] or [0.0]))
        null_masses = np.asarray(null_masses)
        results = []
        for idx, cluster in enumerate(clusters):
            mass = float(np.sum(np.abs(stat[cluster])))
            p = float((1 + np.sum(null_masses >= mass)) / (n_perm + 1))
            results.append({"cluster": idx, "features": [features.feature_names[i] for i in cluster], "mass": mass, "p_value": p})
        pvals = [r["p_value"] for r in results]
        best = min(results, key=lambda r: r["p_value"]) if results else None
        per_feature = []
        for i, name in enumerate(features.feature_names):
            member = next((r for r in results if i in [features.feature_names.index(n) for n in r["features"]]), None)
            per_feature.append(
                {
                    "feature": name,
                    "statistic": float(stat[i]),
                    "p_value": float(member["p_value"]) if member else 1.0,
                    "cluster": member["cluster"] if member else None,
                }
            )
        result = StatsResult(
            test="cluster_permutation",
            statistic=float(best["mass"]) if best else 0.0,
            pvalue=float(best["p_value"]) if best else 1.0,
            effect_size=float(best["mass"]) if best else 0.0,
            per_feature=per_feature,
            metadata={"n_permutations": n_perm, "threshold": threshold, "clusters": results},
        )
        return ModuleResult(outputs={"stats": result}, metrics={"n_clusters": len(results), "min_p": result.pvalue})


@register("feature.directed_connectivity")
class DirectedConnectivity(BaseCapability):
    spec = CapabilitySpec(
        name="feature.directed_connectivity",
        version="1.0.0",
        title="有向/频域连接",
        description="PSI、PDC、DTF 或 spectral Granger；矩阵方向 target x source。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "分段数据")},
        output_ports={"causal": PortSpec("causal", "causal", True, "有向连接矩阵")},
        params_schema={
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["psi", "pdc", "dtf", "spectral_granger"]},
                "channels": {"type": "array"},
                "maxlag": {"type": "integer", "minimum": 1, "maximum": 20},
                "freq_band": {"type": "array"},
            },
            "required": ["method"],
            "additionalProperties": False,
        },
        limitations=["VAR/谱估计近似；方向解释依赖平稳性/线性假设"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        channels = [c for c in params.get("channels", epochs.ch_names) if c in epochs.ch_names]
        if len(channels) < 2:
            raise SkipStep("need at least two channels")
        idx = [epochs.ch_names.index(c) for c in channels]
        method = params["method"]
        n = len(channels)
        mats = []
        for epoch in epochs.data:
            data = finite(epoch[idx])
            if method == "psi":
                mats.append(_psi(data, epochs.sfreq, params.get("freq_band", [1, 45])))
            else:
                mats.append(_var_directed(data, method, int(params.get("maxlag", 5))))
        matrix = np.mean(mats, axis=0) if mats else np.zeros((n, n))
        result = CausalResult(
            matrix=matrix,
            ch_names=channels,
            method=method,
            metadata={"matrix_orientation": "target_x_source", "n_epochs": epochs.n_epochs},
        )
        return ModuleResult(outputs={"causal": result}, metrics={"max_strength": float(np.nanmax(matrix))})


@register("feature.graph_metrics")
class GraphMetrics(BaseCapability):
    spec = CapabilitySpec(
        name="feature.graph_metrics",
        version="1.0.0",
        title="图论网络指标",
        description="阈值化连接矩阵，输出强度、聚类系数、特征路径长度、全局效率、小世界 sigma。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"connectivity": PortSpec("connectivity", "connectivity", True, "连接矩阵")},
        output_ports={"features": PortSpec("features", "features", True, "图指标")},
        params_schema={
            "type": "object",
            "properties": {
                "threshold": {"type": "number", "minimum": 0, "maximum": 1},
                "density": {"type": "number", "minimum": 0.01, "maximum": 0.9},
                "n_random": {"type": "integer", "minimum": 10, "maximum": 200},
            },
            "additionalProperties": False,
        },
        limitations=["阈值/密度选择影响图指标；需做敏感性分析"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        conn: ConnectivityResult = inputs["connectivity"]
        W = np.asarray(conn.matrix, dtype=np.float64)
        n = W.shape[0]
        if n < 3:
            raise SkipStep("graph metrics need at least 3 nodes")
        if params.get("density"):
            k = max(1, int(round(float(params["density"]) * n * (n - 1) / 2)))
            vals = np.sort(W[np.triu_indices(n, 1)])[::-1]
            threshold = float(vals[min(k - 1, len(vals) - 1)])
        else:
            threshold = float(params.get("threshold", np.median(W[np.triu_indices(n, 1)])))
        A = (W >= threshold).astype(float)
        np.fill_diagonal(A, 0.0)
        strength = A.sum(axis=1)
        clustering = _clustering(A)
        path = _path_length(A)
        efficiency = _global_efficiency(A)
        randoms = []
        rng = np.random.default_rng(ctx.seed)
        for _ in range(int(params.get("n_random", 20))):
            R = _random_graph(n, int(A.sum() / 2), rng)
            randoms.append((_clustering(R), _path_length(R)))
        random_c = float(np.mean([r[0] for r in randoms])) if randoms else 0.0
        random_l = float(np.mean([r[1] for r in randoms])) if randoms else 0.0
        sigma = float((np.mean(clustering) / (random_c + 1e-12)) / (path / (random_l + 1e-12)))
        rows = [
            float(np.mean(strength)),
            float(np.mean(clustering)),
            float(path),
            float(efficiency),
            float(sigma),
            float(A.sum() / 2),
        ]
        names = ["mean_strength", "mean_clustering", "path_length", "global_efficiency", "small_world_sigma", "n_edges"]
        fs = FeatureSet(
            X=np.asarray([rows]),
            feature_names=names,
            y=None,
            sample_ids=["graph"],
            modality=conn.ch_names[0] if conn.ch_names else "UNKNOWN",
            metadata={"threshold": threshold, "n_nodes": n, "matrix": conn.matrix.tolist()},
        )
        return ModuleResult(outputs={"features": fs}, metrics={"n_edges": int(A.sum() / 2), "sigma": sigma})


@register("stats.connectivity_test")
class ConnectivityTest(BaseCapability):
    spec = CapabilitySpec(
        name="stats.connectivity_test",
        version="1.0.0",
        title="连接矩阵显著性",
        description="相位随机化 surrogate 检验，为连接矩阵每个 pair 输出 p 值。",
        stage="stats",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={
            "epochs": PortSpec("epochs", "epochs", True, "分段数据"),
            "connectivity": PortSpec("connectivity", "connectivity", True, "观测连接矩阵"),
        },
        output_ports={"connectivity": PortSpec("connectivity", "connectivity", True, "带 p 值的连接")},
        params_schema={
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["wpli", "plv", "coherence"]},
                "band": {"type": "array"},
                "n_permutations": {"type": "integer", "minimum": 50, "maximum": 2000},
                "seed": {"type": "integer"},
            },
            "required": ["method", "band"],
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        observed: ConnectivityResult = inputs["connectivity"]
        rng = np.random.default_rng(int(params.get("seed", ctx.seed)))
        n_perm = int(params.get("n_permutations", 100))
        n = len(epochs.ch_names)
        null = np.zeros((n, n), dtype=np.float64)
        for _ in range(n_perm):
            # Phase-randomize each channel independently, preserving power.
            randomized = epochs.data.copy()
            for c in range(epochs.data.shape[1]):
                fft = np.fft.rfft(randomized[:, c, :], axis=1)
                phase = rng.uniform(0, 2 * np.pi, size=fft.shape)
                fft = np.abs(fft) * np.exp(1j * phase)
                randomized[:, c, :] = np.fft.irfft(fft, n=epochs.data.shape[2], axis=1)
            surrogate = _connectivity_matrix(randomized, epochs.sfreq, params["method"], params["band"])
            null += (surrogate >= observed.matrix).astype(float)
        pvalues = (1 + null) / (n_perm + 1)
        np.fill_diagonal(pvalues, 1.0)
        result = ConnectivityResult(
            matrix=observed.matrix,
            ch_names=list(observed.ch_names),
            method=observed.method,
            band=observed.band,
            pvalues=pvalues,
            metadata={**observed.metadata, "surrogate": "phase_randomization", "n_permutations": n_perm},
        )
        return ModuleResult(outputs={"connectivity": result}, metrics={"n_significant": int(np.sum(pvalues < 0.05) / 2)})


def _adjacency(n: int, custom: Any) -> list[set[int]]:
    if custom:
        adj = [set() for _ in range(n)]
        for pair in custom:
            i, j = int(pair[0]), int(pair[1])
            if 0 <= i < n and 0 <= j < n:
                adj[i].add(j)
                adj[j].add(i)
        return adj
    return [set([i - 1, i + 1]) & set(range(n)) for i in range(n)]


def _components(active: np.ndarray, adj: list[set[int]]) -> list[list[int]]:
    seen = set()
    clusters = []
    for i in np.where(active)[0]:
        if i in seen:
            continue
        stack = [int(i)]
        comp = []
        while stack:
            node = stack.pop()
            if node in seen or not active[node]:
                continue
            seen.add(node)
            comp.append(node)
            stack.extend(j for j in adj[node] if j not in seen)
        if comp:
            clusters.append(sorted(comp))
    return clusters


def _psi(data: np.ndarray, sfreq: float, band) -> np.ndarray:
    n = data.shape[0]
    out = np.zeros((n, n))
    f, _ = sps.welch(data[0], fs=sfreq, nperseg=min(256, data.shape[1]))
    mask = (f >= band[0]) & (f <= band[1])
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            _, sxy = sps.csd(data[i], data[j], fs=sfreq, nperseg=min(256, data.shape[1]))
            sxy = sxy[mask]
            if len(sxy) > 2:
                out[i, j] = float(np.sum(np.imag(sxy[1:] * np.conj(sxy[:-1]))))
    return out


def _var_directed(data: np.ndarray, method: str, maxlag: int) -> np.ndarray:
    n, T = data.shape
    if T < 4 * maxlag:
        return np.zeros((n, n))
    # Fit VAR by OLS: X_t = sum A_k X_{t-k} + e.
    Y = data[:, maxlag:].T
    rows = []
    for t in range(maxlag, T):
        rows.append(np.concatenate([data[:, t - k] for k in range(1, maxlag + 1)]))
    X = np.asarray(rows)
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    A = [B[(k - 1) * n : k * n].T for k in range(1, maxlag + 1)]
    freqs = np.linspace(0.01, 0.49, 24)
    out = np.zeros((n, n))
    for f in freqs:
        Af = np.eye(n, dtype=complex)
        for k, Ak in enumerate(A, start=1):
            Af -= Ak * np.exp(-2j * np.pi * f * k)
        try:
            H = np.linalg.inv(Af)
        except np.linalg.LinAlgError:
            continue
        if method == "dtf":
            out += np.abs(H)
        elif method == "pdc":
            out += np.abs(Af)
        else:  # spectral Granger
            out += np.abs(H) ** 2
    out /= len(freqs)
    np.fill_diagonal(out, 0.0)
    return out


def _clustering(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    out = np.zeros(n)
    for i in range(n):
        neigh = np.where(A[i] > 0)[0]
        if len(neigh) < 2:
            continue
        sub = A[np.ix_(neigh, neigh)]
        out[i] = (sub.sum()) / (len(neigh) * (len(neigh) - 1))
    return out


def _path_length(A: np.ndarray) -> float:
    n = A.shape[0]
    inf = np.inf
    D = np.where(A > 0, 1.0, inf)
    np.fill_diagonal(D, 0.0)
    for k in range(n):
        D = np.minimum(D, D[:, k, None] + D[None, k, :])
    vals = D[np.isfinite(D) & (D > 0)]
    return float(np.mean(vals)) if len(vals) else float("inf")


def _global_efficiency(A: np.ndarray) -> float:
    n = A.shape[0]
    D = np.where(A > 0, 1.0, np.inf)
    np.fill_diagonal(D, 0.0)
    for k in range(n):
        D = np.minimum(D, D[:, k, None] + D[None, k, :])
    inv = 1.0 / np.where(np.isfinite(D) & (D > 0), D, np.inf)
    return float(np.sum(inv) / (n * (n - 1)))


def _random_graph(n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    A = np.zeros((n, n))
    edges = set()
    while len(edges) < min(m, n * (n - 1) // 2):
        i, j = rng.integers(0, n, size=2)
        if i != j:
            edges.add((min(i, j), max(i, j)))
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    return A


def _connectivity_matrix(data: np.ndarray, sfreq: float, method: str, band) -> np.ndarray:
    n = data.shape[1]
    out = np.zeros((n, n))
    analytic = sps.hilbert(data, axis=2)
    for i in range(n):
        for j in range(i + 1, n):
            cross = analytic[:, i, :] * np.conj(analytic[:, j, :])
            if method == "wpli":
                val = abs(np.mean(np.imag(cross))) / (np.mean(np.abs(np.imag(cross))) + 1e-12)
            elif method == "plv":
                val = abs(np.mean(np.exp(1j * np.angle(cross))))
            else:
                f, cxy = sps.coherence(analytic[:, i, :].ravel(), analytic[:, j, :].ravel(), fs=sfreq)
                mask = (f >= band[0]) & (f <= band[1])
                val = np.mean(cxy[mask]) if mask.any() else 0.0
            out[i, j] = out[j, i] = float(val)
    return out