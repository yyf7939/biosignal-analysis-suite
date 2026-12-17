"""Extra feature capabilities: ERP component detection and Woody alignment."""

from __future__ import annotations

import numpy as np

from ..contracts import CapabilitySpec, Epochs, FeatureSet, ModuleResult, PortSpec, RunContext, SkipStep
from ..registry import register
from .util import BaseCapability, as_epochs, finite


@register("feature.erp_components")
class ERPComponents(BaseCapability):
    spec = CapabilitySpec(
        name="feature.erp_components",
        version="1.0.0",
        title="ERP 成分检测与对齐",
        description="在 N1/P300 等窗口提取峰值/潜伏期/平均幅值；可选 Woody 迭代对齐。",
        stage="feature",
        modalities=("EEG", "ANY"),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "事件锁时分段")},
        output_ports={"features": PortSpec("features", "features", True, "逐 epoch 成分特征")},
        params_schema={
            "type": "object",
            "properties": {
                "components": {"type": "object"},
                "woody": {"type": "boolean"},
                "max_shift_s": {"type": "number", "minimum": 0},
                "n_iter": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "additionalProperties": False,
        },
        limitations=["窗口/极性依赖实验设计；Woody 对齐可能吸收真实 latency 差异"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        if epochs.labels is None:
            raise SkipStep("ERP components need labels")
        components = params.get("components") or {"N1": [-0.1, 0.2], "P300": [0.25, 0.6]}
        data = finite(epochs.data)
        if params.get("woody", False):
            data = _woody_align(data, epochs.times, float(params.get("max_shift_s", 0.05)), int(params.get("n_iter", 3)))
        columns, names = [], []
        for ch_idx, ch in enumerate(epochs.ch_names):
            for comp_name, window in components.items():
                lo, hi = float(window[0]), float(window[1])
                mask = (epochs.times >= lo) & (epochs.times <= hi)
                if not mask.any():
                    continue
                seg = data[:, ch_idx, mask]
                peak_idx = np.argmax(np.abs(seg), axis=1)
                peak = seg[np.arange(len(seg)), peak_idx]
                latency = epochs.times[mask][peak_idx]
                columns.extend([np.mean(seg, axis=1), peak, latency])
                names.extend(
                    [f"{ch}_{comp_name}_mean", f"{ch}_{comp_name}_peak", f"{ch}_{comp_name}_latency_s"]
                )
        if not columns:
            raise SkipStep("no ERP component window overlaps epoch times")
        X = np.column_stack(columns)
        fs = FeatureSet(
            X=X,
            feature_names=names,
            y=epochs.labels.copy(),
            sample_ids=list(epochs.sample_ids),
            modality=epochs.modality,
            metadata={"components": components, "woody": bool(params.get("woody", False))},
        )
        return ModuleResult(outputs={"features": fs}, metrics={"n_features": X.shape[1]})


def _woody_align(data: np.ndarray, times: np.ndarray, max_shift_s: float, n_iter: int) -> np.ndarray:
    """Iterative Woody alignment of each epoch to the current average."""
    out = data.copy()
    max_shift = max(1, int(round(max_shift_s * (len(times) / max(1e-9, times[-1] - times[0])))))
    for _ in range(n_iter):
        template = np.mean(out, axis=0)
        for i in range(out.shape[0]):
            best_shift, best_score = 0, -np.inf
            for shift in range(-max_shift, max_shift + 1):
                shifted = np.roll(out[i], shift, axis=1)
                score = float(np.sum(shifted * template))
                if score > best_score:
                    best_shift, best_score = shift, score
            out[i] = np.roll(out[i], best_shift, axis=1)
    return out