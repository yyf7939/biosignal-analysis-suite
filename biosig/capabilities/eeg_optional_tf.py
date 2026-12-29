"""Optional EEG time-frequency analyses.

This module contains two opt-in capabilities:

``tf.itpc``
    Event-locked inter-trial phase consistency (ITPC) with Morlet wavelets,
    plus descriptive ERP and unbaselined wavelet power.  There are no p-values.

``tf.multitaper``
    Equal-weight DPSS multitaper PSD using the same frequency bands and
    ``SpectralResult`` contract as the existing Welch implementation.

The module is intentionally not imported by ``capabilities/__init__.py`` yet;
integration can register it explicitly once the planner/report wiring is ready.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy.signal import windows

from ..contracts import (
    CapabilitySpec,
    Epochs,
    ModuleResult,
    PortSpec,
    RunContext,
    Signal,
    SkipStep,
    SpectralResult,
)
from ..registry import register
from .timefreq import _band, _bands, _relative_powers
from .util import BaseCapability, as_epochs, as_signal, finite


def _itpc_params(epochs: Epochs, params) -> tuple[np.ndarray, float, int]:
    if "freqs_hz" not in params:
        raise ValueError("tf.itpc requires explicit freqs_hz")
    freqs = np.asarray(params["freqs_hz"], dtype=np.float64)
    if freqs.ndim != 1 or freqs.size == 0:
        raise ValueError("freqs_hz must be a non-empty one-dimensional list")
    if not np.all(np.isfinite(freqs)) or np.any(freqs <= 0):
        raise ValueError("freqs_hz must contain finite positive frequencies")
    if np.any(np.diff(freqs) <= 0):
        raise ValueError("freqs_hz must be strictly increasing")
    nyquist = float(epochs.sfreq) / 2.0
    if np.any(freqs >= nyquist):
        raise ValueError(f"freqs_hz must be below Nyquist ({nyquist:g} Hz)")

    n_cycles = params.get("n_cycles", 5)
    if isinstance(n_cycles, bool) or not isinstance(n_cycles, (int, float, np.integer, np.floating)):
        raise ValueError("n_cycles must be a positive number")
    n_cycles = float(n_cycles)
    if not np.isfinite(n_cycles) or n_cycles <= 0:
        raise ValueError("n_cycles must be a finite positive number")

    n_resamples = params.get("n_resamples", 100)
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)):
        raise ValueError("n_resamples must be a positive integer")
    n_resamples = int(n_resamples)
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    return freqs, n_cycles, n_resamples


def _condition_labels(epochs: Epochs) -> tuple[np.ndarray, list[str]]:
    if epochs.labels is None:
        raise SkipStep(
            "tf.itpc requires event-locked epochs with condition labels; "
            "fixed-window epochs have no event labels"
        )
    labels = np.asarray(epochs.labels)
    if labels.ndim != 1 or len(labels) != epochs.n_epochs:
        raise SkipStep("epoch labels must be one-dimensional and match the epoch count")
    text = np.asarray([str(value) for value in labels], dtype=str)
    if np.any(
        [
            value.strip() == "" or value.strip().lower() == "nan"
            for value in text
        ]
    ):
        raise SkipStep("event epoch labels must be non-empty and non-NaN")
    conditions = sorted({str(value) for value in text})
    if not conditions:
        raise SkipStep("tf.itpc requires at least one event condition")

    metadata = epochs.metadata or {}
    if metadata.get("window_s") is not None and metadata.get("tmin") is None:
        raise SkipStep(
            "tf.itpc rejects fixed-window epochs; provide event epochs with tmin/tmax"
        )
    if metadata.get("start_samples") is not None and metadata.get("tmin") is None:
        raise SkipStep(
            "tf.itpc rejects fixed-window epochs; provide event epochs with tmin/tmax"
        )
    meta_sfreq = metadata.get("sfreq")
    if meta_sfreq is not None:
        try:
            meta_sfreq = float(meta_sfreq)
        except (TypeError, ValueError) as exc:
            raise SkipStep("event epoch metadata sfreq is invalid") from exc
        if not np.isfinite(meta_sfreq) or abs(meta_sfreq - float(epochs.sfreq)) > 1e-9:
            raise SkipStep("event epoch metadata sfreq disagrees with Epochs.sfreq")
    return text, conditions


def _time_axis(epochs: Epochs) -> np.ndarray:
    times = np.asarray(epochs.times, dtype=np.float64)
    if times.ndim != 1 or times.size < 2:
        raise SkipStep("epoch times must contain at least two samples")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise SkipStep("epoch times must be finite and strictly increasing")
    return times


def _edge_mask(times: np.ndarray, freqs: np.ndarray, n_cycles: float) -> tuple[np.ndarray, np.ndarray]:
    """Morlet 3-sigma cone-of-influence mask, shape frequencies x times."""
    sigma = n_cycles / (2.0 * np.pi * freqs)
    margin = 3.0 * sigma
    start, stop = float(times[0]), float(times[-1])
    mask = (times[None, :] - start >= margin[:, None]) & (
        stop - times[None, :] >= margin[:, None]
    )
    return mask, margin


def _morlet_kernel(freq: float, sfreq: float, n_cycles: float) -> np.ndarray:
    sigma = n_cycles / (2.0 * np.pi * freq)
    half = max(1, int(np.ceil(3.0 * sigma * sfreq)))
    offsets = np.arange(-half, half + 1, dtype=np.float64) / sfreq
    kernel = np.exp(1j * 2.0 * np.pi * freq * offsets) * np.exp(
        -0.5 * (offsets / sigma) ** 2
    )
    norm = float(np.sqrt(np.sum(np.abs(kernel) ** 2)))
    if not np.isfinite(norm) or norm <= 0:
        raise SkipStep(f"could not construct a finite Morlet kernel at {freq:g} Hz")
    return kernel / norm


def _mean_sd(values_sum: np.ndarray, values_sq: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.full(values_sum.shape, np.nan, dtype=np.float64)
    valid = count > 0
    np.divide(values_sum, count, out=mean, where=valid)
    variance = np.full(mean.shape, np.nan, dtype=np.float64)
    np.divide(values_sq, count, out=variance, where=valid)
    variance = np.maximum(variance - mean**2, 0.0)
    return mean, np.sqrt(variance)


@register("tf.itpc")
class ITPCMorlet(BaseCapability):
    spec = CapabilitySpec(
        name="tf.itpc",
        version="1.0.0",
        title="试次间相位一致性（Morlet）",
        description=(
            "对事件锁时分段计算条件 ITPC、ERP 与未基线化 Morlet 功率；"
            "以条件标签为准，不做显著性检验。"
        ),
        stage="timefreq",
        modalities=("EEG",),
        input_ports={"epochs": PortSpec("epochs", "epochs", True, "事件锁时分段")},
        output_ports={
            "report": PortSpec(
                "report",
                "bundle",
                True,
                "ITPC/ERP/功率描述统计字典（不是 ReportResult）",
            )
        },
        params_schema={
            "type": "object",
            "properties": {
                "freqs_hz": {"type": "array", "minItems": 1},
                "n_cycles": {"type": "number", "minimum": 0.1},
                "n_resamples": {"type": "integer", "minimum": 1},
            },
            "required": ["freqs_hz"],
            "additionalProperties": False,
        },
        deterministic=False,
        limitations=[
            "仅适用于带真实事件标签的 Epochs；固定窗分段会被拒绝",
            "条件间按最小有效试次数做无放回平衡子采样；结果不是推断检验",
            "Morlet 边缘按 3 sigma 锥形影响区屏蔽；零振幅相位不进入 ITPC 分母",
        ],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        epochs = as_epochs(inputs["epochs"])
        labels, conditions = _condition_labels(epochs)
        freqs, n_cycles, n_resamples = _itpc_params(epochs, params)
        times = _time_axis(epochs)
        sfreq = float(epochs.sfreq)
        if not np.isfinite(sfreq) or sfreq <= 0:
            raise SkipStep("epoch sampling rate must be finite and positive")
        data = np.asarray(epochs.data, dtype=np.float64)
        if data.ndim != 3 or data.shape[0] == 0 or data.shape[1] == 0:
            raise SkipStep("event epochs must contain at least one channel and one trial")

        edge_mask, margins = _edge_mask(times, freqs, n_cycles)
        any_edge_times = bool(edge_mask.any(axis=0).any())
        if not any_edge_times:
            raise SkipStep(
                "no epoch time sample survives the 3-sigma Morlet edge mask; "
                "use a longer epoch or a lower n_cycles"
            )
        # ERP is reported on the full epoch, so require the complete epoch to
        # be finite rather than silently dropping only edge-region samples.
        finite_trials = np.isfinite(data).all(axis=(1, 2))
        if not finite_trials.any():
            raise SkipStep("no epoch has finite data in the retained time range")

        valid_by_condition: dict[str, np.ndarray] = {}
        total_by_condition: dict[str, int] = {}
        for condition in conditions:
            indices = np.flatnonzero(labels == condition)
            total_by_condition[condition] = int(indices.size)
            valid = indices[finite_trials[indices]]
            valid_by_condition[condition] = valid
            if valid.size < 2:
                counts = ", ".join(
                    f"{name}={valid_by_condition[name].size}"
                    for name in conditions
                )
                raise SkipStep(
                    f"tf.itpc needs at least two finite trials per condition ({counts})"
                )

        n_sampled = min(int(valid.size) for valid in valid_by_condition.values())
        if n_sampled < 2:
            raise SkipStep("tf.itpc needs at least two sampled trials per condition")

        seed = int(getattr(ctx, "seed", 0) or 0)
        if seed < 0:
            seed %= 2**32
        children = np.random.SeedSequence(seed).spawn(len(conditions))
        sampled_by_condition: dict[str, np.ndarray] = {}
        for condition, child in zip(conditions, children):
            rng = np.random.default_rng(child)
            n_valid = int(valid_by_condition[condition].size)
            sampled_by_condition[condition] = np.stack(
                [
                    rng.choice(n_valid, size=n_sampled, replace=False)
                    for _ in range(n_resamples)
                ],
                axis=0,
            )

        metadata = epochs.metadata or {}
        if metadata.get("units"):
            units = str(metadata["units"])
            units_source = "epochs.metadata.units"
        elif metadata.get("signal_units"):
            units = str(metadata["signal_units"])
            units_source = "epochs.metadata.signal_units"
        else:
            units = "a.u."
            units_source = "fallback:a.u."
        baseline_raw = metadata.get("baseline")
        epoch_baseline_s: list[float] | None = None
        if isinstance(baseline_raw, (list, tuple, np.ndarray)) and len(baseline_raw) == 2:
            try:
                lo = float(baseline_raw[0])
                hi = float(baseline_raw[1])
            except (TypeError, ValueError):
                lo = hi = float("nan")
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                epoch_baseline_s = [lo, hi]
        warnings: list[str] = []
        n_nonfinite = int((~finite_trials).sum())
        if n_nonfinite:
            warnings.append(
                f"{n_nonfinite} epoch(s) excluded because non-finite values occur "
                "in the full epoch"
            )
        no_edge_freqs = [
            float(freq) for freq, row in zip(freqs, edge_mask) if not row.any()
        ]
        if no_edge_freqs:
            warnings.append(
                "no retained time samples at frequencies "
                + ", ".join(f"{freq:g}" for freq in no_edge_freqs)
                + " Hz; those bins are NaN"
            )

        channel_names = list(epochs.ch_names)
        n_channels = len(channel_names)
        n_times = times.size
        n_freqs = freqs.size
        condition_results: dict[str, dict[str, object]] = {}

        for condition in conditions:
            valid_indices = valid_by_condition[condition]
            samples = sampled_by_condition[condition]
            condition_data = data[valid_indices]
            n_valid = int(valid_indices.size)

            erp_sum = np.zeros((n_channels, n_times), dtype=np.float64)
            erp_sq = np.zeros_like(erp_sum)
            for selected in samples:
                erp = np.mean(condition_data[selected], axis=0)
                erp_sum += erp
                erp_sq += erp**2
            erp = erp_sum / n_resamples
            erp_sd = np.sqrt(np.maximum(erp_sq / n_resamples - erp**2, 0.0))

            itpc_sum = np.zeros((n_channels, n_freqs, n_times), dtype=np.float64)
            itpc_sq = np.zeros_like(itpc_sum)
            itpc_count = np.zeros((n_channels, n_freqs, n_times), dtype=np.int64)
            power_sum = np.zeros_like(itpc_sum)
            power_sq = np.zeros_like(itpc_sum)
            phase_count_sum = np.zeros_like(itpc_sum)
            phase_opportunities = 0
            phase_invalid = 0

            for freq_index, freq in enumerate(freqs):
                kernel = _morlet_kernel(float(freq), sfreq, n_cycles)
                coefficients = sps.fftconvolve(
                    condition_data,
                    kernel[None, None, :],
                    mode="same",
                    axes=-1,
                )
                edge = edge_mask[freq_index][None, None, :]
                edge_time_count = int(edge_mask[freq_index].sum())
                phase_opportunities += (
                    n_resamples * n_sampled * n_channels * edge_time_count
                )

                for selected in samples:
                    selected_coeff = coefficients[selected]
                    amplitude = np.abs(selected_coeff)
                    valid_phase = (amplitude > 0.0) & np.isfinite(selected_coeff) & edge
                    count = valid_phase.sum(axis=0)
                    unit = np.zeros_like(selected_coeff)
                    np.divide(selected_coeff, amplitude, out=unit, where=valid_phase)
                    itpc = np.full((n_channels, n_times), np.nan, dtype=np.float64)
                    np.divide(
                        np.abs(unit.sum(axis=0)),
                        np.maximum(count, 1),
                        out=itpc,
                        where=count > 0,
                    )
                    itpc[:, ~edge[0, 0]] = np.nan
                    itpc = np.clip(itpc, 0.0, 1.0)
                    count = np.where(edge[0, 0][None, :], count, 0)

                    power = np.mean(amplitude**2, axis=0)
                    power = np.where(edge[0, 0][None, :], power, np.nan)

                    valid_itpc = np.isfinite(itpc)
                    itpc_sum[:, freq_index, :] += np.where(valid_itpc, itpc, 0.0)
                    itpc_sq[:, freq_index, :] += np.where(valid_itpc, itpc**2, 0.0)
                    itpc_count[:, freq_index, :] += valid_itpc.astype(np.int64)
                    power_sum[:, freq_index, :] += np.nan_to_num(power, nan=0.0)
                    power_sq[:, freq_index, :] += np.nan_to_num(power**2, nan=0.0)
                    phase_count_sum[:, freq_index, :] += count
                    phase_invalid += int(
                        n_sampled * n_channels * edge_time_count - count.sum()
                    )

            itpc, itpc_sd = _mean_sd(itpc_sum, itpc_sq, itpc_count)
            power = power_sum / n_resamples
            power_sd = np.sqrt(np.maximum(power_sq / n_resamples - power**2, 0.0))
            power = np.where(edge_mask[None, :, :], power, np.nan)
            power_sd = np.where(edge_mask[None, :, :], power_sd, np.nan)
            phase_counts = phase_count_sum / n_resamples
            zero_fraction = (
                float(phase_invalid) / float(phase_opportunities)
                if phase_opportunities
                else 0.0
            )

            condition_results[condition] = {
                "condition": condition,
                "n_trials_total": int(total_by_condition[condition]),
                "n_trials_valid": n_valid,
                "n_trials_sampled": int(n_sampled),
                "n_resamples": int(n_resamples),
                "itpc": itpc,
                "itpc_sd": itpc_sd,
                "itpc_resample_count": itpc_count,
                "erp": erp,
                "erp_sd": erp_sd,
                "power": power,
                "power_sd": power_sd,
                "power_is_baseline_corrected": False,
                "phase_counts": phase_counts,
                "zero_amplitude_fraction": zero_fraction,
                "metric_basis": {
                    "trials": (
                        "ITPC, ERP and power use the same sampled trial indices "
                        "within each balanced resample"
                    ),
                    "itpc": (
                        "per-bin mean of unit phase vectors over finite, "
                        "non-zero amplitudes; no p-values"
                    ),
                    "erp": "mean of sampled trials, full epoch, no baseline subtraction",
                    "power": (
                        "mean squared Morlet coefficient of sampled trials, "
                        "no baseline subtraction"
                    ),
                },
            }

        report: dict[str, object] = {
            "method": "itpc_morlet",
            "signal_id": str(metadata.get("signal_id") or ""),
            "modality": str(epochs.modality),
            "channel_names": channel_names,
            "freqs_hz": freqs,
            "times_s": times,
            "edge_mask": edge_mask,
            "edge_rule": "morlet_3sigma_cone_of_influence",
            "edge_margin_s": margins,
            "condition_results": condition_results,
            "condition_order": conditions,
            "n_epochs": int(epochs.n_epochs),
            "n_channels": n_channels,
            "n_conditions": len(conditions),
            "n_freqs": n_freqs,
            "n_times": n_times,
            "sfreq": sfreq,
            "n_cycles": n_cycles,
            "n_resamples": int(n_resamples),
            "n_trials_total": total_by_condition,
            "n_trials_valid": {
                condition: int(valid_by_condition[condition].size)
                for condition in conditions
            },
            "n_trials_sampled": int(n_sampled),
            "units": units,
            "units_source": units_source,
            "epoch_baseline_s": epoch_baseline_s,
            "erp_baseline": (
                "upstream_epoch_baseline" if epoch_baseline_s is not None else "none"
            ),
            "erp_additional_correction": "none",
            "metric_units": {
                "itpc": "unitless (0-1)",
                "erp": units,
                "power": f"{units}^2",
            },
            "power_baseline": "none",
            "time_frequency_baseline": "none",
            "thresholds": {
                "phase_min_abs_coefficient": 0.0,
                "phase_comparison": "strictly_greater_than",
                "edge_sigma": 3.0,
                "min_valid_trials_per_condition": 2,
                "nyquist_rule": "freqs_hz < sfreq / 2",
            },
            "checks": {
                "event_labels_present": True,
                "event_tmin_tmax_present": bool(
                    (epochs.metadata or {}).get("tmin") is not None
                    and (epochs.metadata or {}).get("tmax") is not None
                ),
                "n_epochs_total": int(epochs.n_epochs),
                "n_epochs_finite_retained": int(finite_trials.sum()),
                "n_epochs_excluded_nonfinite": n_nonfinite,
                "n_frequencies_without_edge_samples": len(no_edge_freqs),
                "n_trials_total": dict(total_by_condition),
                "n_trials_valid": {
                    condition: int(valid_by_condition[condition].size)
                    for condition in conditions
                },
                "n_trials_sampled": int(n_sampled),
            },
            "sampling": {
                "scheme": "balanced_subsampling_without_replacement",
                "n_trials_sampled": int(n_sampled),
                "n_resamples": int(n_resamples),
                "replace": False,
                "balance_rule": "minimum valid trial count across conditions",
                "seed": seed,
                "rng": "numpy.random.SeedSequence(seed).spawn(n_conditions)",
                "independent_condition_streams": True,
                "reported_statistic": "mean across resamples",
                "sd": "population standard deviation across resamples",
            },
            "finite_policy": (
                "An epoch is retained only if all channels are finite at every "
                "time point across the full epoch; ERP is reported on that "
                "same full epoch."
            ),
            "zero_amplitude_policy": (
                "At each channel/frequency/time, a phase contributes only when "
                "the coefficient is finite and |coefficient|>0. ITPC divides by "
                "that valid-phase count, not by the sampled trial count; bins "
                "with no valid phase are NaN. phase_counts is zero outside the "
                "edge mask."
            ),
            "edge_policy": (
                "Only samples inside the valid mask are interpreted. A sample "
                "is retained at a frequency when it is at least 3*sigma_t from "
                "both epoch boundaries, with sigma_t=n_cycles/(2*pi*frequency); "
                "the two 3-sigma edge bands are not interpreted. Wavelet power "
                "and ITPC are NaN outside that mask; ERP is reported on the "
                "full input epoch."
            ),
            "no_p_values": True,
            "warnings": warnings,
        }
        return ModuleResult(
            outputs={"report": report},
            metrics={
                "n_conditions": len(conditions),
                "n_trials_sampled": int(n_sampled),
                "n_resamples": int(n_resamples),
                "n_freqs": int(n_freqs),
            },
            warnings=warnings,
        )


def _multitaper_params(signal: Signal, params) -> tuple[float, int, int]:
    nw = params.get("nw", 3.0)
    if isinstance(nw, bool) or not isinstance(nw, (int, float, np.integer, np.floating)):
        raise SkipStep("multitaper nw must be a positive number")
    nw = float(nw)
    if not np.isfinite(nw) or nw <= 0.5:
        raise SkipStep("multitaper nw must be finite and greater than 0.5")

    k = params.get("k", 5)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise SkipStep("multitaper k must be a positive integer")
    k = int(k)
    max_k = int(np.floor(2.0 * nw - 1.0 + 1e-12))
    if k < 1 or k > max_k:
        raise SkipStep(f"multitaper k must satisfy 1 <= k <= {max_k} for nw={nw:g}")

    requested = params.get("nperseg")
    if requested is None:
        nperseg = min(1024, int(signal.n_samples))
    else:
        if isinstance(requested, bool) or not isinstance(requested, (int, np.integer)):
            raise SkipStep("multitaper nperseg must be a positive integer")
        nperseg = int(requested)
        if nperseg > int(signal.n_samples):
            raise SkipStep(
                f"requested nperseg={nperseg} exceeds signal length "
                f"{int(signal.n_samples)}"
            )
    if nperseg <= 2.0 * nw or nperseg <= k:
        raise SkipStep(
            f"multitaper nperseg={nperseg} is too short for nw={nw:g}, k={k}"
        )
    return nw, k, nperseg


@register("tf.multitaper")
class MultitaperDPSS(BaseCapability):
    spec = CapabilitySpec(
        name="tf.multitaper",
        version="1.0.0",
        title="DPSS 多窗功率谱",
        description=(
            "等权 DPSS 多窗 PSD，复用既有频带与 SpectralResult；"
            "单边密度按 SciPy periodogram 归一化。"
        ),
        stage="timefreq",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "连续信号")},
        output_ports={"spectral": PortSpec("spectral", "spectral", True, "DPSS PSD 与频段功率")},
        params_schema={
            "type": "object",
            "properties": {
                "nw": {"type": "number", "minimum": 0.5},
                "k": {"type": "integer", "minimum": 1},
                "nperseg": {"type": "integer", "minimum": 3},
            },
            "additionalProperties": False,
        },
        limitations=[
            "非重叠完整窗；尾部不足一个窗长的样本会被丢弃并记录",
            "PSD 是窗加权密度，积分等于平均锥化窗能量，不等同于未锥化原始方差",
        ],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        data = np.asarray(signal.data, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
            raise SkipStep("multitaper needs a non-empty channels x samples signal")
        sfreq = float(signal.sfreq)
        if not np.isfinite(sfreq) or sfreq <= 0:
            raise SkipStep("multitaper sampling rate must be finite and positive")

        nw, k, nperseg = _multitaper_params(signal, params)
        n_samples = int(data.shape[1])
        n_segments = n_samples // nperseg
        if n_segments < 1:
            raise SkipStep(
                f"signal has {n_samples} samples, fewer than nperseg={nperseg}"
            )
        n_used = n_segments * nperseg
        dropped = n_samples - n_used

        finite_ratio = float(np.isfinite(data).mean()) if data.size else 0.0
        if finite_ratio == 0.0:
            raise SkipStep("multitaper signal contains no finite samples")
        clean = finite(data)
        warnings: list[str] = []
        if finite_ratio < 1.0:
            warnings.append(
                f"{1.0 - finite_ratio:.3%} of samples were non-finite and replaced by 0"
            )
        if dropped:
            warnings.append(
                f"{dropped} trailing sample(s) were not used to keep complete segments"
            )

        try:
            tapers = windows.dpss(nperseg, nw, Kmax=k, sym=False, norm=2)
        except Exception as exc:  # pragma: no cover - scipy version-specific guard
            raise SkipStep(f"could not construct DPSS tapers: {exc}") from exc
        taper_energy = np.sum(tapers**2, axis=1)
        if not np.all(np.isfinite(taper_energy)) or np.any(taper_energy <= 0):
            raise SkipStep("DPSS taper normalization produced invalid energy")

        segments = clean[:, :n_used].reshape(data.shape[0], n_segments, nperseg)
        tapered = segments[:, None, :, :] * tapers[None, :, None, :]
        spectra = np.fft.rfft(tapered, axis=-1)
        power = (np.abs(spectra) ** 2) / (
            sfreq * taper_energy[None, :, None, None]
        )
        psd = power.mean(axis=(1, 2))
        if nperseg % 2 == 0:
            psd[:, 1:-1] *= 2.0
        else:
            psd[:, 1:] *= 2.0
        freqs = np.fft.rfftfreq(nperseg, d=1.0 / sfreq)

        bands = _bands(str(signal.modality).upper(), sfreq / 2.0)
        band_power = {
            name: _band(freqs, psd, low, high)
            for name, (low, high) in bands.items()
            if low < high
        }
        units = str(signal.units or "a.u.")
        metadata = {
            "method": "multitaper_dpss",
            "signal_id": signal.signal_id,
            "modality": signal.modality,
            "relative_band_power": _relative_powers(freqs, bands, band_power),
            "units": units,
            "psd_units": f"{units}^2/Hz",
            "bands": {name: list(value) for name, value in bands.items()},
            "nperseg": nperseg,
            "window_length": nperseg,
            "n_segments": n_segments,
            "n_samples": n_samples,
            "n_samples_used": n_used,
            "dropped_samples": dropped,
            "sfreq": sfreq,
            "nw": nw,
            "k": k,
            "tapers": "dpss",
            "taper_norm": 2,
            "taper_weights": "equal",
            "onesided": True,
            "onesided_doubling": "dc_and_nyquist_not_doubled",
            "detrend": False,
            "scaling": "density",
            "normalization": "scipy_periodogram_density",
            "parseval_quantity": "tapered_mean_square",
            "segmenting": "non_overlapping_complete_windows",
            "n_fft": nperseg,
            "freq_range": [float(freqs[0]), float(freqs[-1])] if freqs.size else None,
            "frequency_resolution_hz": sfreq / nperseg,
            "bands": {name: [float(low), float(high)] for name, (low, high) in bands.items()},
            "finite_ratio": finite_ratio,
        }
        result = SpectralResult(
            freqs=freqs,
            psd=psd,
            ch_names=list(signal.ch_names),
            method="multitaper_dpss",
            band_power=band_power,
            metadata=metadata,
        )
        return ModuleResult(
            outputs={"spectral": result},
            metrics={
                "nperseg": nperseg,
                "n_segments": n_segments,
                "nw": nw,
                "k": k,
                "dropped_samples": dropped,
            },
            warnings=warnings,
        )


# Stable short aliases for integrators that prefer capability-name-derived names.
ITPC = ITPCMorlet
Multitaper = MultitaperDPSS
