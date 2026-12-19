"""Optional EEG analyses: DFA1 on amplitude envelopes and paired max-T.

Both capabilities are intentionally self-contained and are not imported by the
default capability package until the integration owner wires them in.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..contracts import (
    CapabilitySpec,
    ModuleResult,
    PortSpec,
    RunContext,
    Signal,
    SkipStep,
    SpectralResult,
    StatsResult,
)
from ..paired import AUX_CHANNELS, _band_mean
from ..registry import register
from .util import BaseCapability


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SkipStep(f"{name} must contain finite numbers") from exc
    if not math.isfinite(result):
        raise SkipStep(f"{name} must contain finite numbers")
    return result


def _array_like(value: Any) -> bool:
    return isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, (str, bytes))


def _scales(value: Any) -> list[float]:
    if not _array_like(value) or len(value) < 2:
        raise SkipStep("scales_s must be a list of at least two strictly increasing positive numbers")
    seconds = [_finite_float(item, "scales_s") for item in value]
    if any(item <= 0 for item in seconds):
        raise SkipStep("scales_s entries must be positive")
    if any(right <= left for left, right in zip(seconds, seconds[1:])):
        raise SkipStep("scales_s must be strictly increasing")
    return seconds


def _band(value: Any) -> list[float]:
    if not _array_like(value) or len(value) != 2:
        raise SkipStep("band_hz must be a two-element [low, high] band")
    low = _finite_float(value[0], "band_hz")
    high = _finite_float(value[1], "band_hz")
    if low <= 0 or high <= low:
        raise SkipStep("band_hz must satisfy 0 < low < high")
    return [low, high]


def _dfa_scale_plan(scales_s: list[float], sfreq: float, n_samples: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    usable: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    seen: set[int] = set()
    for seconds in scales_s:
        samples = int(round(seconds * sfreq))
        if samples < 3:
            excluded.append({"scale_s": seconds, "reason": "scale is shorter than 3 samples"})
            continue
        if samples > n_samples:
            excluded.append({"scale_s": seconds, "reason": "scale exceeds signal length"})
            continue
        windows = n_samples // samples
        if windows < 2:
            excluded.append({"scale_s": seconds, "reason": "fewer than two non-overlapping windows"})
            continue
        if samples in seen:
            excluded.append({"scale_s": seconds, "reason": "rounds to a duplicate sample scale"})
            continue
        seen.add(samples)
        usable.append({"scale_s": float(seconds), "scale_samples": int(samples), "n_windows": int(windows)})
    return usable, excluded


def _dfa_channel(
    channel: np.ndarray,
    plan: list[dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    profile = np.cumsum(np.asarray(channel, dtype=np.float64) - float(np.mean(channel)))
    scales: list[int] = []
    fluctuations: list[float] = []
    windows: list[int] = []
    excluded: list[dict[str, Any]] = []
    for row in plan:
        samples = int(row["scale_samples"])
        n_windows = int(row["n_windows"])
        block = profile[: n_windows * samples].reshape(n_windows, samples)
        local = np.arange(samples, dtype=np.float64)
        local_centered = local - float(local.mean())
        denominator = float(np.sum(local_centered**2))
        centered = block - block.mean(axis=1, keepdims=True)
        slope = (centered * local_centered[None, :]).sum(axis=1) / denominator
        intercept = block.mean(axis=1) - slope * float(local.mean())
        residual = block - (slope[:, None] * local[None, :] + intercept[:, None])
        fluctuation = math.sqrt(float(np.sum(residual**2)) / float(n_windows * samples))
        if not math.isfinite(fluctuation) or fluctuation <= 0.0:
            excluded.append({"scale_s": float(row["scale_s"]), "reason": "zero/non-finite fluctuation"})
            continue
        scales.append(samples)
        fluctuations.append(fluctuation)
        windows.append(n_windows)
    if len(scales) < 2:
        return (
            {
                "status": "skipped",
                "reason": "fewer than two usable scales with positive fluctuation",
                "alpha": None,
                "r2": None,
                "r2_defined": False,
            "scales_s": [],
            "scale_samples": [],
            "fluctuations": [],
            "n_windows": [],
            "effective_window_counts": [],
            "excluded_scales": excluded,
            },
            False,
        )
    x = np.log(np.asarray(scales, dtype=np.float64))
    y = np.log(np.asarray(fluctuations, dtype=np.float64))
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    residual = y - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2_defined = ss_tot > 1e-15
    r2 = 1.0 - ss_res / ss_tot if r2_defined else 0.0
    if not math.isfinite(float(slope)) or not math.isfinite(float(r2)):
        return (
            {
                "status": "skipped",
                "reason": "non-finite log-log fit",
                "alpha": None,
                "r2": None,
                "r2_defined": False,
                "scales_s": [],
                "scale_samples": [],
                "fluctuations": [],
                "n_windows": [],
                "effective_window_counts": [],
                "excluded_scales": excluded,
            },
            False,
        )
    return (
        {
            "status": "ok",
            "reason": "",
            "alpha": float(slope),
            "r2": float(r2),
            "r2_defined": bool(r2_defined),
            "scales_s": [],
            "scale_samples": [int(item) for item in scales],
            "fluctuations": [float(item) for item in fluctuations],
            "n_windows": [int(item) for item in windows],
            "effective_window_counts": [int(item) for item in windows],
            "excluded_scales": excluded,
        },
        True,
    )


@register("feature.dfa")
class DFA1(BaseCapability):
    spec = CapabilitySpec(
        name="feature.dfa",
        version="1.0.0",
        title="DFA1（真实幅度包络）",
        description="对已由 bandpass+Hilbert 得到的幅度包络逐通道做一阶去趋势 DFA，报告 alpha/R²。",
        stage="feature",
        modalities=("EEG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "真实幅度包络")},
        output_ports={"report": PortSpec("report", "bundle", True, "DFA report dict")},
        params_schema={
            "type": "object",
            "properties": {
                "scales_s": {"type": "array"},
                "band_hz": {"type": "array"},
            },
            "required": ["scales_s", "band_hz"],
            "additionalProperties": False,
        },
        deterministic=True,
        cost="low",
        limitations=[
            "输入必须是真实幅度包络，不是原始 EEG；本能力不重复滤波/Hilbert。",
            "每个尺度从记录起点取非重叠完整窗，尾部余数丢弃；拟合只用至少两个窗的尺度。",
            "alpha/R² 是描述性标度指数，不提供 p 值或因果解释。",
        ],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        del ctx
        signal = inputs.get("signal")
        if not isinstance(signal, Signal):
            raise SkipStep("feature.dfa requires a Signal amplitude envelope")
        scales_s = _scales(params.get("scales_s"))
        band_hz = _band(params.get("band_hz"))
        data = np.asarray(signal.data, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
            raise SkipStep("signal has no channels or samples")
        if len(signal.ch_names) != data.shape[0]:
            raise SkipStep("signal.ch_names does not match signal channels")
        if not np.all(np.isfinite(data)):
            raise SkipStep("signal contains non-finite envelope values")
        if not math.isfinite(float(signal.sfreq)) or signal.sfreq <= 0:
            raise SkipStep("signal.sfreq must be positive and finite")
        plan, excluded = _dfa_scale_plan(scales_s, float(signal.sfreq), data.shape[1])
        if len(plan) < 2:
            raise SkipStep("fewer than two requested scales have at least two non-overlapping windows")
        channel_results: list[dict[str, Any]] = []
        ok_count = 0
        for index, name in enumerate(signal.ch_names):
            result, ok = _dfa_channel(data[index], plan)
            if ok:
                result["scales_s"] = [float(row["scale_samples"]) / float(signal.sfreq) for row in plan if int(row["scale_samples"]) in result["scale_samples"]]
                ok_count += 1
            result["attempted_scales_s"] = [float(row["scale_s"]) for row in plan]
            result["channel"] = str(name)
            result["channel_index"] = int(index)
            channel_results.append(result)
        if ok_count == 0:
            reasons = sorted({str(item.get("reason", "")) for item in channel_results if item.get("reason")})
            raise SkipStep("no channel yielded a valid DFA1 fit" + (f": {'; '.join(reasons)}" if reasons else ""))
        report = {
            "method": "dfa1",
            "band_hz": band_hz,
            "units": str(signal.units),
            "signal_id": str(signal.signal_id),
            "sfreq": float(signal.sfreq),
            "n_samples": int(data.shape[1]),
            "n_channels": int(data.shape[0]),
            "requested_scales_s": [float(item) for item in scales_s],
            "excluded_scales": excluded,
            "usable_scales_s": [float(row["scale_s"]) for row in plan],
            "scales_s": [float(row["scale_s"]) for row in plan],
            "n_scales": int(len(plan)),
            "min_scale_samples": 3,
            "min_windows_per_scale": 2,
            "fit": "ln(F) = alpha * ln(scale_samples) + intercept",
            "r2_definition": "1 - SS_res / SS_tot over used log-log points; 0 when SS_tot is zero",
            "channel_results": channel_results,
            "channels_ok": int(ok_count),
            "channels_skipped": int(len(channel_results) - ok_count),
            "limitations": [
                "DFA1 removes only a linear trend inside each window.",
                "Non-overlapping windows are taken from sample 0; the tail is not padded.",
                "No p value is produced; alpha/R² are descriptive.",
            ],
        }
        return ModuleResult(
            outputs={"report": report},
            metrics={
                "n_channels": int(data.shape[0]),
                "channels_ok": int(ok_count),
                "channels_skipped": int(len(channel_results) - ok_count),
                "median_alpha": float(np.median([item["alpha"] for item in channel_results if item["status"] == "ok"])),
            },
        )


def _contrast_labels(value: Any) -> tuple[list[str], list[str]]:
    if not _array_like(value) or len(value) != 2:
        raise SkipStep("contrast must be exactly [baseline, target]")
    raw = [str(item).strip() for item in value]
    if any(not item for item in raw):
        raise SkipStep("contrast labels must be non-empty")
    normalized = [item.lower() for item in raw]
    if normalized[0] == normalized[1]:
        raise SkipStep("contrast labels must be distinct")
    return raw, normalized


def _band_family(value: Any) -> list[str]:
    if not _array_like(value) or len(value) == 0:
        raise SkipStep("bands must be a non-empty list")
    bands = [str(item).strip() for item in value]
    if any(not item for item in bands):
        raise SkipStep("bands must contain non-empty names")
    if len(set(bands)) != len(bands):
        raise SkipStep("bands must not contain duplicates")
    return bands


def _record_meta(record: Any) -> dict[str, str]:
    metadata = record.metadata if isinstance(record.metadata, dict) else {}
    subject = "" if metadata.get("subject_id") is None else str(metadata["subject_id"]).strip()
    task = "" if metadata.get("task") is None else str(metadata["task"]).strip().lower()
    modality = str(record.modality_hint or metadata.get("modality") or "").strip().upper()
    raw_signal_id = metadata.get("signal_id")
    signal_id = "" if raw_signal_id is None else str(raw_signal_id).strip()
    if not signal_id:
        signal_id = str(record.signal_id).strip()
    return {"signal_id": signal_id, "subject_id": subject, "task": task, "modality": modality}


def _t_value(values: np.ndarray) -> tuple[float, float, float]:
    n = int(values.size)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    if n < 2 or not math.isfinite(sd) or sd <= 0.0:
        raise SkipStep("paired differences have zero/non-finite sample SD; t is undefined")
    t_value = mean / (sd / math.sqrt(n))
    if not math.isfinite(t_value):
        raise SkipStep("paired t statistic is non-finite")
    return mean, sd, float(t_value)


def _extended_abs_t(flipped: np.ndarray, n_pairs: int) -> np.ndarray:
    """Finite extended |t|; defined zero/zero and zero/nonzero cases."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        means = flipped.mean(axis=1)
        sds = flipped.std(axis=1, ddof=1)
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(sds)):
            raise SkipStep("non-finite sign-flip mean/SD; cannot keep the permutation denominator intact")
        if np.any(sds < 0.0):
            raise SkipStep("negative sign-flip SD; cannot keep the permutation denominator intact")
        out = np.empty_like(means, dtype=np.float64)
        positive = sds > 0.0
        if np.any(positive):
            out[positive] = np.abs(means[positive] / (sds[positive] / math.sqrt(n_pairs)))
            if not np.all(np.isfinite(out[positive])):
                raise SkipStep("non-finite overflow in sign-flip t; cannot keep the permutation denominator intact")
        zero = sds == 0.0
        if np.any(zero):
            out[zero] = np.where(means[zero] != 0.0, np.inf, 0.0)
        if not np.all(np.isfinite(out) | np.isinf(out)):
            raise SkipStep("non-finite sign-flip |t|; cannot keep the permutation denominator intact")
        return out


@register("stats.max_t")
class MaxTPaired(BaseCapability):
    spec = CapabilitySpec(
        name="stats.max_t",
        version="1.0.0",
        title="配对 max-T 置换检验",
        description="按受试者整行符号翻转，对显式频带族做双侧 max|t|，小样本精确枚举。",
        stage="stats",
        modalities=("EEG", "ANY"),
        input_ports={"bundle": PortSpec("bundle", "bundle", True, "含多条 SpectralResult 的 bundle")},
        output_ports={"stats": PortSpec("stats", "stats", True, "max-T 结果")},
        params_schema={
            "type": "object",
            "properties": {
                "contrast": {"type": "array"},
                "bands": {"type": "array"},
                "n_permutations": {"type": "integer", "minimum": 1},
            },
            "required": ["contrast", "bands"],
            "additionalProperties": False,
        },
        deterministic=True,
        cost="medium",
        limitations=[
            "仅支持每个受试者、每个任务各一条独立 EEG 记录；通道/窗不能充当受试者。",
            "配对差必须可计算样本 SD；常量差或零方差拒绝，不伪造 t。",
            "小样本精确枚举符号模式；其余使用固定种子 Monte Carlo + 加一 p 值。",
            "max-T 控制族错误率；per-feature p_corrected 是 max-T 调整值，不是 FDR。",
        ],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        bundle = inputs.get("bundle")
        if not isinstance(bundle, Mapping):
            raise SkipStep("stats.max_t requires a bundle mapping")
        raw_contrast, contrast = _contrast_labels(params.get("contrast"))
        bands = _band_family(params.get("bands"))
        n_permutations = int(params.get("n_permutations", 4096))
        if n_permutations < 1:
            raise SkipStep("n_permutations must be at least 1")
        seed = int(getattr(ctx, "seed", 42))

        spectra: dict[str, SpectralResult] = {}
        duplicate_spectra: list[str] = []
        for value in bundle.values():
            if not isinstance(value, SpectralResult):
                continue
            signal_id = str((value.metadata or {}).get("signal_id", "")).strip()
            if not signal_id:
                raise SkipStep("SpectralResult is missing metadata.signal_id")
            if signal_id in spectra:
                duplicate_spectra.append(signal_id)
                continue
            spectra[signal_id] = value
        if duplicate_spectra:
            raise SkipStep(f"duplicate SpectralResult signal_id(s): {sorted(set(duplicate_spectra))}")

        request_records = list(getattr(ctx.request, "signals", []) or [])
        record_ids: set[str] = set()
        eligible: dict[str, dict[str, Any]] = {}
        issues: list[str] = []
        for record in request_records:
            meta = _record_meta(record)
            signal_id = meta["signal_id"]
            if not signal_id:
                issues.append("request signal has an empty signal_id")
                continue
            if signal_id in record_ids:
                issues.append(f"duplicate request signal_id: {signal_id}")
                continue
            record_ids.add(signal_id)
            if meta["task"] not in contrast or meta["modality"] != "EEG":
                continue
            if not meta["subject_id"]:
                issues.append(f"missing subject_id for signal_id: {signal_id}")
                continue
            subject = meta["subject_id"]
            slot = eligible.setdefault(subject, {"subject_id": subject})
            for task in contrast:
                if meta["task"] != task:
                    continue
                if task in slot:
                    issues.append(f"duplicate subject/task record: {subject}/{task}")
                else:
                    slot[task] = {"signal_id": signal_id, "record": record}

        if not eligible:
            raise SkipStep("no EEG records match the requested contrast tasks")
        if issues:
            raise SkipStep("invalid pairing: " + "; ".join(sorted(set(issues))))

        expected_subjects = sorted(eligible)
        pair_records: list[dict[str, Any]] = []
        missing: list[str] = []
        for subject in expected_subjects:
            slot = eligible[subject]
            for task in contrast:
                if task not in slot:
                    missing.append(f"{subject}/{task}")
            if any(task not in slot for task in contrast):
                continue
            if any(slot[task]["signal_id"] not in spectra for task in contrast):
                missing.extend(
                    f"{subject}/{task}:no SpectralResult"
                    for task in contrast
                    if slot[task]["signal_id"] not in spectra
                )
                continue
            pair_records.append(
                {
                    "subject_id": subject,
                    "baseline_signal_id": slot[contrast[0]]["signal_id"],
                    "target_signal_id": slot[contrast[1]]["signal_id"],
                    "baseline_task": contrast[0],
                    "target_task": contrast[1],
                }
            )
        if missing:
            raise SkipStep("missing pairing record(s): " + ", ".join(sorted(missing)))
        if len(pair_records) < 2:
            raise SkipStep("fewer than two complete subject pairs; paired t cannot be computed")

        units = set()
        invalid: list[str] = []
        baseline_values: list[list[float]] = []
        target_values: list[list[float]] = []
        pair_meta: list[dict[str, Any]] = []
        for pair in pair_records:
            b = spectra[pair["baseline_signal_id"]]
            t = spectra[pair["target_signal_id"]]
            b_unit = str((b.metadata or {}).get("units", "")).strip()
            t_unit = str((t.metadata or {}).get("units", "")).strip()
            if not b_unit or not t_unit:
                invalid.append(f"{pair['subject_id']}: missing units")
                continue
            if b_unit != t_unit:
                invalid.append(f"{pair['subject_id']}: unit mismatch {b_unit!r} vs {t_unit!r}")
                continue
            units.add(b_unit)
            b_row: list[float] = []
            t_row: list[float] = []
            for band in bands:
                b_value, b_channels = _band_mean(b, band)
                t_value, t_channels = _band_mean(t, band)
                if not math.isfinite(b_value) or not math.isfinite(t_value) or not b_channels or not t_channels:
                    invalid.append(f"{pair['subject_id']}/{band}: missing or non-finite band mean")
                    continue
                b_row.append(float(b_value))
                t_row.append(float(t_value))
            if len(b_row) != len(bands):
                continue
            baseline_values.append(b_row)
            target_values.append(t_row)
            pair_meta.append(
                {
                    **pair,
                    "unit": f"{b_unit}^2",
                    "baseline_channels": len(b_channels),
                    "target_channels": len(t_channels),
                    "baseline_source": f"request.signals[{pair['baseline_signal_id']}].metadata",
                    "target_source": f"request.signals[{pair['target_signal_id']}].metadata",
                }
            )
        if invalid:
            raise SkipStep("invalid paired band values: " + "; ".join(sorted(set(invalid))))
        if len(units) != 1:
            raise SkipStep(f"unit comparison not possible across pairs: {sorted(units) or ['missing']}")
        if len(pair_meta) != len(pair_records):
            raise SkipStep("some pairs do not have finite values for every requested band")

        baseline = np.asarray(baseline_values, dtype=np.float64)
        target = np.asarray(target_values, dtype=np.float64)
        differences = target - baseline
        n_pairs = int(differences.shape[0])
        n_features = int(differences.shape[1])
        means: list[float] = []
        sds: list[float] = []
        observed_t: list[float] = []
        for index in range(n_features):
            mean, sd, t_value = _t_value(differences[:, index])
            means.append(mean)
            sds.append(sd)
            observed_t.append(t_value)
        observed_t_array = np.asarray(observed_t, dtype=np.float64)
        observed_max = float(np.max(np.abs(observed_t_array)))

        exact = (2**n_pairs) <= n_permutations and n_pairs <= 16
        total_patterns = int(2**n_pairs) if exact else int(n_permutations)
        method = "exact sign-flip enumeration" if exact else "Monte Carlo sign-flip (seeded, add-one p)"
        add_one = 0 if exact else 1
        p_denom = total_patterns + add_one
        observed_abs = np.abs(observed_t_array)
        raw_counts = np.zeros(n_features, dtype=np.int64)
        adjusted_counts = np.zeros(n_features, dtype=np.int64)
        max_count = 0
        n_extreme_inf = 0
        chunk_size = 1024
        rng = np.random.default_rng(seed) if not exact else None

        for start in range(0, total_patterns, chunk_size):
            stop = min(start + chunk_size, total_patterns)
            if exact:
                codes = np.arange(start, stop, dtype=np.int64)
                signs = (((codes[:, None] >> np.arange(n_pairs)) & 1) * 2 - 1).astype(np.float64)
            else:
                signs = (rng.integers(0, 2, size=(stop - start, n_pairs)) * 2 - 1).astype(np.float64)
            flipped = signs[:, :, None] * differences[None, :, :]
            extended_abs = _extended_abs_t(flipped, n_pairs)
            n_extreme_inf += int(np.sum(np.isinf(extended_abs)))
            raw_counts += np.sum(extended_abs >= observed_abs[None, :] - 1e-12, axis=0)
            max_abs = np.max(extended_abs, axis=1)
            max_count += int(np.sum(max_abs >= observed_max - 1e-12))
            adjusted_counts += np.sum(max_abs[:, None] >= observed_abs[None, :] - 1e-12, axis=0)

        def _p(count: int) -> float:
            return float((count + add_one) / p_denom)

        p_overall = _p(max_count)
        per_feature: list[dict[str, Any]] = []
        for index, band in enumerate(bands):
            p_raw = _p(int(raw_counts[index]))
            p_adjusted = _p(int(adjusted_counts[index]))
            per_feature.append(
                {
                    "feature": band,
                    "effect": float(means[index]),
                    "mean_difference": float(means[index]),
                    "effect_size": float(means[index] / sds[index]),
                    "t": float(observed_t_array[index]),
                    "p": float(p_raw),
                    "p_corrected": float(p_adjusted),
                    "n_pairs": n_pairs,
                    "unit": f"{next(iter(units))}^2",
                }
            )
        best_index = int(np.argmax(np.abs(observed_t_array)))
        result = StatsResult(
            test="max_t_paired",
            statistic=observed_max,
            pvalue=p_overall,
            corrected_pvalue=p_overall,
            effect_size=float(means[best_index]),
            per_feature=per_feature,
            metadata={
                "contrast": [contrast[0], contrast[1]],
                "contrast_input": raw_contrast,
                "bands": list(bands),
                "n_features": n_features,
                "n_pairs": n_pairs,
                "pairs": pair_meta,
                "pair_count": int(len(pair_meta)),
                "pair_sources": {
                    pair["subject_id"]: {
                        "baseline": pair["baseline_signal_id"],
                        "target": pair["target_signal_id"],
                    }
                    for pair in pair_meta
                },
                "seed": seed,
                "exact": bool(exact),
                "n_permutations_requested": int(n_permutations),
                "n_permutations": int(n_permutations),
                "n_sign_patterns": int(total_patterns),
                "n_sign_patterns_total": int(total_patterns),
                "n_invalid_sign_patterns": 0,
                "denominator_complete": True,
                "null_extended_rule": "SD=0 and mean!=0 => |t|=+inf; SD=0 and mean=0 => |t|=0; all sign patterns retained",
                "null_extreme_inf_count": int(n_extreme_inf),
                "chunk_size": int(chunk_size),
                "p_value_method": method,
                "exact_enumeration": bool(exact),
                "add_one_correction": bool(not exact),
                "paired": True,
                "correction": "max_t",
                "statistic": "two-sided max |paired t| across the requested band family",
                "effect": "target minus baseline band-power difference (channel mean)",
                "effect_size": "Cohen dz = mean difference / sample SD",
                "sign_flip_assumption": "one sign per subject applied to the entire feature row under the null",
                "unit": f"{next(iter(units))}^2",
                "unit_source": "SpectralResult.metadata['units']",
                "channel_aggregation": f"mean over EEG channels excluding {sorted(AUX_CHANNELS)}",
                "aux_channels_excluded": sorted(AUX_CHANNELS),
                "record_cardinality": "exactly one independent EEG record per subject and task",
                "max_feature": bands[best_index],
            },
        )
        return ModuleResult(
            outputs={"stats": result},
            metrics={
                "max_abs_t": observed_max,
                "pvalue": p_overall,
                "n_pairs": n_pairs,
                "n_features": n_features,
                "exact": bool(exact),
            },
        )
