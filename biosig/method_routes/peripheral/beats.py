"""Read annotations from the current recording, never from portable step parameters."""
from __future__ import annotations

from ...capabilities.emg_ecg_advanced import aligned_beats
from ...capabilities.util import BaseCapability, as_signal
from ...contracts import CapabilitySpec, FeatureSet, ModuleResult, PortSpec, SkipStep


def annotations(request, signal, params):
    records = [r for r in request.signals if r.signal_id == signal.signal_id]
    if signal.modality != "ECG" or len(records) != 1:
        raise ValueError("AAMI 需要唯一对应的 ECG 记录")
    metadata = records[0].metadata
    if not isinstance(metadata, dict):
        raise ValueError("ECG metadata 应为对象")
    if "aami" not in metadata:
        return None
    values = metadata["aami"]
    fields = {"reference_labels", "predicted_labels", "r_peaks_s"}
    if (not isinstance(values, dict) or fields - values.keys()
            or values.keys() - fields - {"predicted_r_peaks_s"}
            or ("predicted_r_peaks_s" in values and values["predicted_r_peaks_s"] is None)):
        raise ValueError("metadata.aami 需要 reference_labels、predicted_labels、r_peaks_s，"
                         "可选 predicted_r_peaks_s")
    _, _, peaks, _ = aligned_beats(
        values["reference_labels"], values["predicted_labels"], values["r_peaks_s"],
        values.get("predicted_r_peaks_s"), params.get("match_window_ms", 150),
        duration_s=signal.duration_s,
    )
    return peaks, values


class AAMIInput(BaseCapability):
    spec = CapabilitySpec(
        name="feature.aami_input", version="1.0.0", stage="feature",
        title="ECG 逐搏分类评价输入", modalities=("ECG",),
        description="按 signal_id 读取本次请求的已配对标签，校验时间轴与长度。",
        input_ports={"signal": PortSpec("signal", "signal", True, "当前 ECG")},
        output_ports={"features": PortSpec("features", "features", True, "已校验逐搏数据")},
        params_schema={"type": "object", "properties": {
            "match_window_ms": {"type": "number", "minimum": 20, "maximum": 500}},
            "additionalProperties": False},
    )

    def run(self, ctx, inputs, params):
        signal = as_signal(inputs["signal"])
        aligned = annotations(ctx.request, signal, params)
        if aligned is None:
            raise SkipStep("ECG metadata.aami annotations missing")
        peaks, values = aligned
        features = FeatureSet(
            X=peaks[:, None], feature_names=["r_peak_s"], modality="ECG",
            metadata={"source": self.spec.name, "signal_id": signal.signal_id, **values},
        )
        return ModuleResult(outputs={"features": features}, metrics={"n_beats": len(peaks)})
