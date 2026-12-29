"""Advanced artifact handling: ASR and heuristic ICLabel-style component labeling."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.integrate import trapezoid
from scipy import signal as sps
from scipy import stats as spstats

from ..contracts import CapabilitySpec, ModuleResult, PortSpec, RunContext, Signal, SkipStep
from ..registry import register
from .util import BaseCapability, as_signal, finite


@register("artifact.asr")
class ASR(BaseCapability):
    spec = CapabilitySpec(
        name="artifact.asr",
        version="1.0.0",
        title="Artifact Subspace Reconstruction",
        description="基于校准协方差的子空间重建，抑制瞬态/大幅伪迹；适合连续 EEG。",
        stage="artifact",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={"signal": PortSpec("signal", "signal", True, "ASR 重建后的信号")},
        params_schema={
            "type": "object",
            "properties": {
                "calibration_s": {"type": "number", "minimum": 1},
                "cutoff": {"type": "number", "minimum": 1, "maximum": 30},
                "window_s": {"type": "number", "minimum": 0.1},
                "overlap": {"type": "number", "minimum": 0, "maximum": 0.9},
            },
            "additionalProperties": False,
        },
        limitations=["校准段应尽量无伪迹；强运动伪迹可能残留"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        data = finite(signal.data)
        if signal.n_channels < 2:
            raise SkipStep("ASR needs at least 2 channels")
        cal_s = float(params.get("calibration_s", min(10.0, signal.duration_s)))
        n_cal = max(int(cal_s * signal.sfreq), int(2 * signal.sfreq))
        n_cal = min(n_cal, signal.n_samples // 2)
        if n_cal < 8:
            raise SkipStep("not enough samples for ASR calibration")
        cal = data[:, :n_cal]
        cal_cov = np.cov(cal)
        eigvals, eigvecs = np.linalg.eigh(cal_cov)
        eigvals = np.maximum(eigvals, 1e-12)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        threshold = float(params.get("cutoff", 5.0)) * np.median(eigvals)
        win = max(8, int(float(params.get("window_s", 0.5)) * signal.sfreq))
        step = max(1, int(win * (1 - float(params.get("overlap", 0.5)))))
        cleaned = data.copy()
        n_removed = 0
        for start in range(0, signal.n_samples - win + 1, step):
            segment = data[:, start : start + win]
            projected = eigvecs.T @ segment
            variances = np.var(projected, axis=1)
            bad = variances > threshold
            if bad.any():
                projected[bad] = 0.0
                cleaned[:, start : start + win] = eigvecs @ projected
                n_removed += int(bad.sum())
        out = Signal(
            data=cleaned,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "asr_threshold": threshold, "asr_removed": n_removed},
        )
        return ModuleResult(
            outputs={"signal": out},
            metrics={"removed_components": n_removed, "threshold": threshold},
        )


@register("artifact.iclabel")
class ICLabelHeuristic(BaseCapability):
    spec = CapabilitySpec(
        name="artifact.iclabel",
        version="1.1.0",
        title="ICLabel 风格成分分类",
        description="FastICA 后按频谱/峭度/参考相关给出 brain/eye/muscle/heart/noise 概率并剔除高置信伪迹。",
        stage="artifact",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "输入信号")},
        output_ports={
            "signal": PortSpec("signal", "signal", True, "去伪迹后的信号"),
            "labels": PortSpec("labels", "any", True, "每个成分的类别概率"),
        },
        params_schema={
            "type": "object",
            "properties": {
                "n_components": {"type": "integer", "minimum": 2},
                "threshold": {"type": "number", "minimum": 0.3, "maximum": 0.99},
                "max_remove": {"type": "integer", "minimum": 0, "maximum": 10},
                "random_state": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        limitations=["启发式分类，不是 ICLabel 官方模型；需人工复核"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        if signal.n_channels < 3:
            raise SkipStep("ICLabel-style classification needs at least 3 channels")
        from sklearn.decomposition import FastICA
        from sklearn.exceptions import ConvergenceWarning

        data = finite(signal.data)
        rank = int(np.linalg.matrix_rank(data - np.mean(data, axis=1, keepdims=True)))
        if rank < 2:
            raise SkipStep("ICLabel needs a centered signal of rank at least two")
        n_comp = min(int(params.get("n_components", signal.n_channels - 1)), signal.n_channels, rank)
        n_comp = max(2, n_comp)
        ica = FastICA(
            n_components=n_comp,
            random_state=int(params.get("random_state", ctx.seed)),
            max_iter=1000,
            tol=1e-3,
            whiten="unit-variance",
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                sources = ica.fit_transform(data.T).T
        except ConvergenceWarning:
            status = {"converged": False, "fallback": "passthrough", "max_iter": 1000}
            return ModuleResult(
                outputs={"signal": signal, "labels": {**status, "components": [], "removed": []}},
                metrics={**status, "removed_components": 0},
                warnings=[f"{signal.signal_id}：FastICA 未收敛，跳过启发式分类和剔除，保留输入信号。"],
            )
        except Exception as exc:
            raise SkipStep(f"ICA failed: {exc}") from exc
        if not np.all(np.isfinite(sources)):
            raise SkipStep("ICLabel received non-finite ICA sources")
        labels = []
        for idx, comp in enumerate(sources):
            labels.append(_classify_component(comp, data, signal, idx))
        # Remove components whose best non-brain label exceeds threshold.
        non_brain = ["eye", "muscle", "heart", "noise"]
        scored = []
        for idx, row in enumerate(labels):
            best = max(non_brain, key=lambda k: row[k])
            scored.append((row[best], best, idx))
        scored.sort(reverse=True)
        threshold = float(params.get("threshold", 0.6))
        max_remove = int(params.get("max_remove", 2))
        removed = [idx for score, label, idx in scored if score >= threshold][:max_remove]
        # Subtract only rejected components; a reduced-rank fit must not
        # discard the residual subspace, even when no component is rejected.
        reconstructed = data - ica.mixing_[:, removed] @ sources[removed] if removed else data.copy()
        out = Signal(
            data=reconstructed,
            sfreq=signal.sfreq,
            ch_names=list(signal.ch_names),
            units=signal.units,
            modality=signal.modality,
            signal_id=signal.signal_id,
            events=list(signal.events),
            metadata={**signal.metadata, "iclabel_removed": removed, "iclabel": labels},
        )
        return ModuleResult(
            outputs={"signal": out, "labels": {"converged": True, "components": labels, "removed": removed}},
            metrics={"converged": True, "removed_components": len(removed)},
            warnings=[] if removed else ["no component exceeded the non-brain threshold"],
        )


def _classify_component(comp: np.ndarray, data: np.ndarray, signal: Signal, idx: int) -> dict[str, float]:
    comp = finite(comp)
    freqs, psd = sps.welch(comp, fs=signal.sfreq, nperseg=min(1024, len(comp)))
    total = trapezoid(psd, freqs) + 1e-12
    low = _band(freqs, psd, 0.5, 4) / total
    alpha = _band(freqs, psd, 8, 13) / total
    high = _band(freqs, psd, 20, min(signal.sfreq / 2, 100)) / total
    kurt = float(spstats.kurtosis(comp, fisher=True))
    slope = _spectral_slope(freqs, psd)
    flatness = float(np.exp(np.mean(np.log(psd[1:] + 1e-12))) / (np.mean(psd[1:]) + 1e-12))
    eye = _sigmoid(2.0 * low + 0.4 * kurt - 1.0)
    muscle = _sigmoid(2.5 * high + 1.2 * flatness - 1.2)
    heart = 0.0
    for name in ("ECG", "EKG", "II"):
        if name in signal.ch_names:
            ref = data[signal.ch_names.index(name)]
            corr = abs(np.corrcoef(comp, ref)[0, 1])
            heart = max(heart, _sigmoid(5.0 * (corr - 0.3)))
    brain = _sigmoid(2.0 * alpha - 0.4 * abs(kurt) + 0.3 * slope)
    noise = _sigmoid(2.0 * flatness - 0.5)
    raw = {"brain": brain, "eye": eye, "muscle": muscle, "heart": heart, "noise": noise}
    total_p = sum(raw.values()) + 1e-9
    return {k: float(v / total_p) for k, v in raw.items()}


def _band(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs < hi)
    return float(trapezoid(psd[mask], freqs[mask])) if mask.any() else 0.0


def _spectral_slope(freqs: np.ndarray, psd: np.ndarray) -> float:
    mask = (freqs >= 2) & (freqs <= 40) & (psd > 0)
    if mask.sum() < 3:
        return 0.0
    return float(np.polyfit(np.log10(freqs[mask]), np.log10(psd[mask]), 1)[0])


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))
