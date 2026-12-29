"""Inputs specific to the signal statistics routes."""

import numpy as np

from ...capabilities.network_advanced import _connectivity_matrix
from ...capabilities.util import BaseCapability, as_epochs
from ...contracts import CapabilitySpec, ConnectivityResult, FeatureSet, ModuleResult, PortSpec


class SurrogateObserved(BaseCapability):
    spec = CapabilitySpec(
        name="feature.surrogate_observed",
        version="1.0.0",
        title="相位随机化检验的观察矩阵",
        description="与 stats.connectivity_test 共用跨分段连接估计。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG"),
        input_ports={"epochs": PortSpec("epochs", "epochs")},
        output_ports={"connectivity": PortSpec("connectivity", "connectivity")},
        params_schema={
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["plv", "wpli", "coherence"]},
                "band": {"type": "array"},
            },
            "required": ["method", "band"],
            "additionalProperties": False,
        },
        limitations=["PLV 和 wPLI 输入必须已按目标频段滤波。"],
    )

    def run(self, ctx, inputs, params):
        epochs = as_epochs(inputs["epochs"])
        method = params["method"]
        lo, hi = params["band"]
        if not 0 < lo < hi < epochs.sfreq / 2:
            raise ValueError("连接检验频段须在零与 Nyquist 之间")
        if len(epochs.ch_names) < 2 or not epochs.n_epochs:
            raise ValueError("连接检验至少需要两个通道和一个完整窗")
        if np.any(np.std(epochs.data, axis=(0, 2)) == 0):
            raise ValueError("连接检验无法处理恒定通道")
        matrix = _connectivity_matrix(epochs.data, epochs.sfreq, method, [lo, hi])
        if not np.isfinite(matrix).all():
            raise ValueError("观察连接矩阵含非有限值，请检查信号能量与通道质量")
        result = ConnectivityResult(
            matrix=matrix, ch_names=list(epochs.ch_names), method=method, band=f"{lo:g}-{hi:g}Hz",
            metadata={
                "band_hz": [lo, hi], "n_epochs": epochs.n_epochs,
                "aggregation": "pooled_epochs", "pvalue_adjustment": "none",
                "matrix_orientation": "channel_x_channel",
            },
        )
        return ModuleResult(outputs={"connectivity": result})


class EventChannelSummary(BaseCapability):
    spec = CapabilitySpec(
        name="feature.event_channel_summary",
        version="1.0.0",
        title="按事件提取单项通道指标",
        description="保留通道顺序和两组事件标签，按试次提取均值或均方根。",
        stage="feature",
        modalities=("EEG", "EMG", "ECG"),
        input_ports={"epochs": PortSpec("epochs", "epochs")},
        output_ports={"features": PortSpec("features", "features")},
        params_schema={
            "type": "object",
            "properties": {"metric": {"type": "string", "enum": ["mean", "rms"]}},
            "required": ["metric"],
            "additionalProperties": False,
        },
        limitations=["用于两组可交换试次的簇置换，不处理配对或重复测量设计。"],
    )

    def run(self, ctx, inputs, params):
        epochs = as_epochs(inputs["epochs"])
        if epochs.labels is None or epochs.labels.shape != (epochs.n_epochs,):
            raise ValueError("每个试次需要一个事件标签")
        labels, counts = np.unique(epochs.labels, return_counts=True)
        if len(labels) != 2 or min(counts) < 2 or any(not str(label).strip() for label in labels):
            raise ValueError("事件剔除后必须保留两组非空标签，每组至少两个试次")
        metric = params["metric"]
        values = (np.mean(epochs.data, axis=2) if metric == "mean"
                  else np.sqrt(np.mean(np.square(epochs.data), axis=2)))
        if not np.isfinite(values).all():
            raise ValueError("事件通道指标含非有限值")
        features = FeatureSet(
            X=values, y=epochs.labels, feature_names=[f"{ch}_{metric}" for ch in epochs.ch_names],
            sample_ids=list(epochs.sample_ids), modality=epochs.modality,
            metadata={**epochs.metadata, "metric": metric, "label_order": labels.tolist()},
        )
        return ModuleResult(outputs={"features": features}, metrics={"n_epochs": epochs.n_epochs})
