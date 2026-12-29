"""Artifact removal capabilities.

ICA is the default EEG method; reference regression is the conservative fallback
for low-channel-count recordings or when a rule avoids ICA.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats as spstats

from ..contracts import CapabilitySpec, ModuleResult, PortSpec, RunContext, Signal, SkipStep
from ..registry import register
from .util import BaseCapability, as_signal, finite


@register("artifact.ica")
class ICAArtifactRemoval(BaseCapability):
    spec = CapabilitySpec(
        name="artifact.ica",
        version="1.0.1",
        title="ICA 伪迹去除",
        description="FastICA 分解，按峰度与参考导联相关筛选伪迹成分并重构。",
        stage="artifact",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={
            "signal": PortSpec("signal", "signal", True, "去伪迹后的信号"),
            "components": PortSpec("components", "any", False, "成分摘要与剔除索引"),
        },
        params_schema={
            "type": "object",
            "properties": {
                "n_components": {"type": "integer", "minimum": 1},
                "max_iter": {"type": "integer", "minimum": 50},
                "remove_kurtosis": {"type": "number", "minimum": 2},
                "max_remove": {"type": "integer", "minimum": 0, "maximum": 10},
                "reference_channels": {"type": "array"},
                "random_state": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        deterministic=False,
        cost="medium",
        limitations=["需要足够通道数；成分解释需人工复核，不能保证剔除正确"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        if signal.n_channels < 3:
            raise SkipStep("ICA requires at least 3 channels")
        from sklearn.decomposition import FastICA
        from sklearn.exceptions import ConvergenceWarning

        data = finite(signal.data)
        # Average-referenced EEG is rank-deficient; asking FastICA for more
        # components than the effective rank can collapse the reconstruction.
        effective_rank = int(np.linalg.matrix_rank(data - np.mean(data, axis=1, keepdims=True)))
        n_components = int(params.get("n_components") or min(signal.n_channels, 12))
        n_components = max(2, min(n_components, signal.n_channels, effective_rank))
        max_iter = int(params.get("max_iter", 1000))
        ica = FastICA(
            n_components=n_components,
            random_state=int(params.get("random_state", ctx.seed)),
            max_iter=max_iter,
            tol=1e-3,
            whiten="unit-variance",
        )
        try:
            # A non-converged fit still returns sources. Never score or
            # reconstruct them, even when the caller ignores sklearn warnings.
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                sources = ica.fit_transform(data.T).T
        except ConvergenceWarning:
            status = {"converged": False, "fallback": "passthrough", "max_iter": max_iter}
            return ModuleResult(
                outputs={
                    "signal": signal,
                    "components": {
                        **status, "n_components": n_components, "removed_components": [],
                        "kurtosis": [], "scores": [],
                    },
                },
                metrics={**status, "removed_components": 0},
                warnings=[
                    f"{signal.signal_id}：FastICA 未收敛（迭代上限 {max_iter} 次），"
                    "未剔除任何成分。后续分析使用进入 ICA 前的信号，伪迹可能仍存在。"
                ],
            )
        except Exception as exc:
            raise SkipStep(f"ICA fit failed: {exc}") from exc

        kurt = spstats.kurtosis(sources, axis=1, fisher=True)
        refs = [c for c in params.get("reference_channels", []) if c in signal.ch_names]
        scores = []
        for comp in sources:
            score = 0.0
            if refs:
                for ref in refs:
                    r = np.corrcoef(comp, data[signal.ch_names.index(ref)])[0, 1]
                    score = max(score, abs(r) if np.isfinite(r) else 0.0)
            else:
                score = max(0.0, (float(kurt[len(scores)]) - 3.0) / 10.0)
            scores.append(score)

        threshold = float(params.get("remove_kurtosis", 5.0))
        candidates = [
            i for i, k in enumerate(kurt) if k > threshold and i < sources.shape[0]
        ]
        if refs:
            candidates = [
                i
                for i in candidates
                if scores[i] >= 0.5
            ] or [int(np.argmax(scores))] if scores else []
        max_remove = int(params.get("max_remove", 2))
        removed = sorted(candidates, key=lambda i: scores[i], reverse=True)[:max_remove]
        clean_sources = sources.copy()
        for i in removed:
            clean_sources[i] = 0.0
        reconstructed = ica.inverse_transform(clean_sources.T).T
        out = Signal(
            data=reconstructed,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={
                **signal.metadata,
                "ica_removed": removed,
                "ica_kurtosis": [float(x) for x in kurt],
            },
        )
        summary = {
            "converged": True,
            "n_components": n_components,
            "removed_components": removed,
            "kurtosis": [round(float(x), 3) for x in kurt],
            "scores": [round(float(x), 3) for x in scores],
        }
        return ModuleResult(
            outputs={"signal": out, "components": summary},
            metrics={"converged": True, "removed_components": len(removed)},
            warnings=[] if removed else ["ICA found no component above the removal threshold"],
        )


@register("artifact.regression")
class ReferenceRegression(BaseCapability):
    spec = CapabilitySpec(
        name="artifact.regression",
        version="1.0.0",
        title="参考回归去伪迹",
        description="用 EOG/ECG 等参考导联回归并扣除伪迹成分；无参考时保守地仅去均值。",
        stage="artifact",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "回归后的信号")},
        params_schema={
            "type": "object",
            "properties": {
                "reference_channels": {"type": "array"},
                "mode": {"type": "string", "enum": ["auto", "strict"]},
            },
            "additionalProperties": False,
        },
        limitations=["只能去除与参考导联线性相关的伪迹；非线性/运动伪迹效果有限"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        data = finite(signal.data).copy()
        refs = [c for c in params.get("reference_channels", []) if c in signal.ch_names]
        if not refs:
            refs = [c for c in signal.ch_names if c.upper() in {"EOG", "VEOG", "HEOG", "ECG", "EKG"}]
        warnings = []
        if not refs:
            warnings.append("no reference channels found; only mean centering was applied")
            data = data - np.mean(data, axis=1, keepdims=True)
        else:
            for ref_name in refs:
                ref = data[signal.ch_names.index(ref_name)]
                design = np.column_stack([np.ones_like(ref), ref])
                for i in range(data.shape[0]):
                    if signal.ch_names[i] == ref_name:
                        continue
                    beta, *_ = np.linalg.lstsq(design, data[i], rcond=None)
                    data[i] = data[i] - design @ beta
        out = Signal(
            data=data,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "regression_references": refs},
        )
        return ModuleResult(outputs={"signal": out}, warnings=warnings)
