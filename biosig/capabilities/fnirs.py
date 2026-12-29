"""Continuous-wave fNIRS quality, optical transforms and channel summaries.

All calculations are per recording and per source-detector pair. Invalid
samples remain masked through each transform. See docs/12-fnirs-methods.md.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy import signal as sps

from ..contracts import CapabilitySpec, ModuleResult, PortSpec, QualityReport, Signal
from ..registry import register
from .util import BaseCapability, as_signal

# Scott Prahl, https://omlc.org/spectra/hemoglobin/summary.html (Gratzer, Kollias).
# Convert the tabulated decadic extinction coefficients to cm^-1 mM^-1.
# Columns HbO, HbR. Rows 650, 652, ..., 950 nm. Never extrapolate.
_WAVELENGTHS = np.arange(650., 952., 2.)
_EXTINCTION = np.array([
    (0.36800, 3.75012), (0.35680, 3.64264), (0.34560, 3.53516), (0.33520, 3.42768), (0.32560, 3.32020),
    (0.31960, 3.22656), (0.31400, 3.14028), (0.30840, 3.05396), (0.30280, 2.96768), (0.29800, 2.88140),
    (0.29400, 2.79512), (0.29000, 2.70884), (0.28560, 2.62764), (0.28200, 2.55440), (0.27920, 2.48116),
    (0.27760, 2.40792), (0.27600, 2.33468), (0.27440, 2.26148), (0.27280, 2.18824), (0.27440, 2.11500),
    (0.27600, 2.05196), (0.27760, 2.00048), (0.27920, 1.94904), (0.28200, 1.89756), (0.28600, 1.84608),
    (0.29000, 1.79428), (0.29400, 1.74100), (0.29800, 1.68776), (0.30280, 1.63448), (0.30840, 1.58352),
    (0.31400, 1.54048), (0.31960, 1.49740), (0.32520, 1.45436), (0.33200, 1.41132), (0.34000, 1.36828),
    (0.34800, 1.32588), (0.35600, 1.28516), (0.36400, 1.24444), (0.37240, 1.20368), (0.38120, 1.15280),
    (0.39000, 1.10220), (0.39880, 1.10220), (0.40760, 1.10220), (0.41880, 1.10176), (0.43240, 1.10048),
    (0.44600, 1.11588), (0.45960, 1.16164), (0.47320, 1.20740), (0.48760, 1.26604), (0.50280, 1.33324),
    (0.51800, 1.40524), (0.53320, 1.51532), (0.54840, 1.54176), (0.56200, 1.56048), (0.57400, 1.56048),
    (0.58600, 1.54852), (0.59800, 1.50844), (0.61000, 1.45956), (0.62280, 1.41052), (0.63640, 1.36132),
    (0.65000, 1.31188), (0.66360, 1.26244), (0.67720, 1.21300), (0.68920, 1.16356), (0.69960, 1.11480),
    (0.71000, 1.07544), (0.72040, 1.03608), (0.73080, 0.99672), (0.74000, 0.95736), (0.74800, 0.92180),
    (0.75600, 0.89080), (0.76400, 0.85980), (0.77200, 0.82880), (0.78640, 0.80296), (0.80720, 0.78236),
    (0.81600, 0.76172), (0.82800, 0.74384), (0.83600, 0.73708), (0.84400, 0.73028), (0.85600, 0.72352),
    (0.86400, 0.71708), (0.87200, 0.71184), (0.88000, 0.70660), (0.88720, 0.70132), (0.90160, 0.69608),
    (0.91600, 0.69376), (0.93040, 0.69360), (0.94480, 0.69348), (0.95640, 0.69332), (0.96520, 0.69320),
    (0.97400, 0.69304), (0.98280, 0.69292), (0.99160, 0.69276), (1.00120, 0.69264), (1.01160, 0.69248),
    (1.02200, 0.69236), (1.03240, 0.69220), (1.04280, 0.69196), (1.05000, 0.69176), (1.05400, 0.69152),
    (1.05800, 0.69132), (1.06200, 0.69108), (1.06600, 0.69088), (1.07280, 0.69064), (1.08240, 0.69244),
    (1.09200, 0.69432), (1.10160, 0.69620), (1.11120, 0.69804), (1.11840, 0.69992), (1.12320, 0.70180),
    (1.12800, 0.70584), (1.13280, 0.70996), (1.13760, 0.71408), (1.14280, 0.71820), (1.14840, 0.72232),
    (1.15400, 0.72644), (1.15960, 0.72984), (1.16520, 0.73320), (1.17000, 0.73660), (1.17400, 0.73996),
    (1.17800, 0.74360), (1.18200, 0.74724), (1.18600, 0.75088), (1.19000, 0.75452), (1.19400, 0.75816),
    (1.19800, 0.76184), (1.20200, 0.76504), (1.20600, 0.76744), (1.20920, 0.76980), (1.21160, 0.77216),
    (1.21400, 0.77456), (1.21640, 0.77692), (1.21880, 0.77840), (1.22080, 0.77804), (1.22240, 0.77772),
    (1.22400, 0.77736), (1.22560, 0.77704), (1.22720, 0.77664), (1.22680, 0.77236), (1.22440, 0.76808),
    (1.22200, 0.76384), (1.21960, 0.75228), (1.21720, 0.73756), (1.21560, 0.72288), (1.21480, 0.70816),
    (1.21400, 0.69344), (1.21320, 0.67872), (1.21240, 0.66052), (1.21040, 0.64108), (1.20720, 0.62164),
    (1.20400, 0.60224),
])
_SCI_BAND = (0.7, 1.5)
_SCI_SECONDS = 10.0
_DEFAULT_BAND = (0.01, 0.2)
_DEFAULT_SECONDS = 200.0
_MOTION = "连续相邻样本差值偏离中位数超过 8 倍稳健标准差，屏蔽跳变两侧及前后 0.5 秒"
_MISSING = ("", "unknown", "none", "null", "uv", "μv", "µv")


def _positive(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        x = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return x if np.isfinite(x) and x > 0 else None


def _segments(mask):
    """Yield contiguous half-open sample ranges without bridging missing data."""
    starts = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return starts.reshape(-1, 2).tolist()


def _channels(sig):
    if len(set(sig.ch_names)) != sig.n_channels:
        raise ValueError("fNIRS 通道名称必须唯一")
    items = sig.metadata["fnirs"].get("channels", [])
    if items and len(items) != sig.n_channels:
        raise ValueError("fNIRS 通道表与数据行数不一致")
    return [dict(items[i] if items else {}, name=name) for i, name in enumerate(sig.ch_names)]


def _pairs(channels):
    groups = defaultdict(list)
    for i, ch in enumerate(channels):
        key = (ch.get("source"), ch.get("detector"))
        if all(k is not None and str(k).strip() for k in key):
            groups[key].append(i)
    return groups


def _mask_channel(x, fs, intensity, saturation):
    """Keep per-channel reasons independent of other wavelengths."""
    finite = np.isfinite(x)
    nonpositive = finite & (x <= 0) if intensity else np.zeros_like(finite)
    saturated = finite & (x >= saturation) if saturation is not None else np.zeros_like(finite)
    good = finite & ~nonpositive & ~saturated
    flat = np.zeros_like(finite)
    if good.any() and np.ptp(x[good]) == 0:
        flat[:] = good
    else:
        equal = good[1:] & good[:-1] & (x[1:] == x[:-1])
        for a, b in _segments(equal):
            if b - a + 1 >= max(12, 10 * fs):
                flat[a:b + 1] = True
    good &= ~flat
    # Use adjacent pairs only. A spike is usually two large first differences.
    edge = good[1:] & good[:-1]
    motion = np.zeros_like(finite)
    if edge.sum() >= 20:
        differences = x[1:][edge] - x[:-1][edge]
        deviations = np.abs(differences - np.median(differences))
        mad = 1.4826 * np.median(deviations)
        # Quantized recordings may have zero MAD. Use the upper decile to
        # avoid declaring ordinary one-count ADC changes to be motion.
        scale = max(mad, np.percentile(deviations, 90) / 1.645 if mad == 0 else 0,
                    np.finfo(float).eps * np.max(np.abs(x[good])))
        jumps = np.flatnonzero(edge)[deviations > 8 * scale]
        width = min(len(x), int(np.ceil(fs * 0.5)))
        for j in jumps:
            motion[max(0, j - width):j + 2 + width] = True
    counts = {
        "missing_samples": int((~finite).sum()),
        "nonpositive_samples": int(nonpositive.sum()),
        "saturated_samples": int(saturated.sum()),
        "flat_samples": int(flat.sum()),
        "motion_samples": int((motion & good).sum()),
    }
    labels = ("缺失或非有限值", "非正光强", "达到饱和阈值", "平线", "疑似运动或基线跳变")
    flags = [label for label, count in zip(labels, counts.values()) if count]
    valid = good & ~motion
    if not valid.any():
        flags.append("无可用样本")
    return valid, {
        **counts, "flags": flags, "invalid_samples": int((~valid).sum()),
        "valid_fraction": float(valid.mean()), "valid_seconds": float(valid.sum() / fs),
    }


def optical_quality(signal: Signal) -> ModuleResult:
    """Optical QC before any logarithm or electrophysiology-specific checks."""
    if not signal.n_channels or not signal.n_samples or not np.isfinite(signal.sfreq):
        raise ValueError("fNIRS 需要非空记录和有效采样率")
    meta = signal.metadata["fnirs"]
    intensity = meta["kind"] == "intensity"
    rows, bad, ranges, flags = [], [], {}, []
    for ch, x in zip(_channels(signal), signal.data):
        sat = _positive(ch.get("saturation", meta.get("saturation"))) if intensity else None
        good, info = _mask_channel(x, signal.sfreq, intensity, sat)
        if not good.any():
            bad.append(ch["name"])
        if intensity:
            info["saturation"] = sat
            info["intensity_cv"] = (float(np.std(x[good]) / np.mean(x[good]))
                                    if good.any() else None)
            if sat is None:
                info["flags"].append("无量程，未判定饱和")
        ranges[ch["name"]] = _segments(~good)
        rows.append({**ch, **info})
        flags.extend(info["flags"])
    metrics = {
        "bad_channels": len(bad),
        "valid_fraction": float(np.mean([q["valid_fraction"] for q in rows])),
        "invalid_samples": sum(q["invalid_samples"] for q in rows),
        "motion_samples": sum(q["motion_samples"] for q in rows),
    }
    report = QualityReport(
        signal.signal_id, "FNIRS", metrics, bad_channels=bad,
        flags=list(dict.fromkeys(flags)),
        segments={"invalid_ranges": ranges, "convention": "[start, stop) samples"},
        metadata={"sfreq": signal.sfreq, "n_channels": signal.n_channels,
                  "duration_s": signal.duration_s, "units": signal.units,
                  "n_events": len(signal.events), "channels": rows, "motion": _MOTION},
    )
    # Carry the mask without mutating the source or replacing its waveform.
    out = signal.copy()
    out.metadata["_fnirs_qc"] = {"rows": rows, "invalid_ranges": ranges}
    return ModuleResult(outputs={"signal": out, "report": report}, metrics=metrics)


def _density(x, qc):
    od = np.full_like(x, np.nan)
    for row, y, q in zip(x, od, qc):
        valid = np.isfinite(row) & (row > 0)
        if valid.any():
            ref = float(np.mean(row[valid]))
            if np.isfinite(ref) and ref > 0:
                q["reference_intensity"] = ref
                y[valid] = np.log10(ref) - np.log10(row[valid])
    return od


def _sci(od, channels, qc, fs):
    """Signed, zero-lag Pearson correlation before haemodynamic filtering."""
    for row in qc:
        row.update(sci=None, sci_reason="缺少同源探对的双波长", sci_seconds=0.0)
    if fs / 2 <= _SCI_BAND[1]:
        for row in qc:
            row["sci_reason"] = "采样率不足以覆盖心搏频带"
        return
    sos = sps.butter(2, _SCI_BAND, btype="bandpass", fs=fs, output="sos")
    for ids in _pairs(channels).values():
        correlations = defaultdict(list)
        used = {i: np.zeros(od.shape[1], dtype=bool) for i in ids}
        for i, j in combinations(ids, 2):
            waves = [_positive(channels[k].get("wavelength_nm")) for k in (i, j)]
            if None in waves or waves[0] == waves[1]:
                continue
            valid = np.isfinite(od[i]) & np.isfinite(od[j])
            scores = []
            for a, b in _segments(valid):
                if b - a < _SCI_SECONDS * fs:
                    continue
                x = od[[i, j], a:b]
                if not np.all(np.ptp(x, axis=1) > 0):
                    continue
                y = sps.sosfiltfilt(sos, x, axis=-1)
                if np.all(np.std(y, axis=1) > 0):
                    r = np.corrcoef(y)[0, 1]
                    if np.isfinite(r):
                        scores.append((float(r), b - a))
                        used[i][a:b] = True
                        used[j][a:b] = True
            for idx in (i, j):
                if not scores:
                    qc[idx]["sci_reason"] = "缺少至少 10 秒连续有效且可计算相关的双波长片段"
                else:
                    correlations[idx].extend(scores)
        for i, scores in correlations.items():
            r, weights = zip(*scores)
            qc[i].update(sci=float(np.average(r, weights=weights)), sci_reason="",
                         sci_seconds=int(used[i].sum()) / fs)


def _preprocess(x, fs, params, processing, warnings):
    """Apply the same policy to each valid segment without filling gaps."""
    spans = [(i, a, b) for i, row in enumerate(x) for a, b in _segments(np.isfinite(row))]
    auto = (not processing["history"] and bool(spans)
            and min(b - a for _, a, b in spans) >= _DEFAULT_SECONDS * fs)
    band = params.get("bandpass", _DEFAULT_BAND if auto else [])
    detrend = params.get("detrend", auto)
    if not band and not detrend:
        if "bandpass" not in params and "detrend" not in params:
            warnings.append("记录含处理历史或连续有效片段较短，保留原有时间尺度，未自动去趋势或滤波。")
        return x
    sos = None
    if band:
        if (len(band) != 2 or any(isinstance(f, str) or not _positive(f) for f in band)
                or band[0] >= band[1]):
            raise ValueError("fNIRS 频带需满足 0 < 下限 < 上限")
        if band[1] >= fs / 2:
            warnings.append("带通上限达到或超过奈奎斯特频率，未滤波。")
        else:
            sos = sps.butter(2, band, btype="bandpass", fs=fs, output="sos")
            processing.update(bandpass=list(band), filter="二阶 Butterworth 原型，双向零相位")
    processing["detrend"] = detrend
    out = x.copy()
    for i, a, b in spans:
        segment = out[i, a:b]
        skipped = False
        if detrend:
            if segment.size >= 3:
                segment[:] = sps.detrend(segment, type="linear")
                processing["detrended_segments"] += 1
            else:
                skipped = True
        if sos is not None:
            if segment.size >= max(16, 2 * fs / band[0]):
                segment[:] = sps.sosfiltfilt(sos, segment)
                processing["filtered_segments"] += 1
            else:
                skipped = True
        if skipped:
            processing["skipped_segments"] += 1
    if processing["skipped_segments"]:
        warnings.append("部分有效片段长度不足，跳过对应的去趋势或滤波步骤。")
    return out


def _derived(source, data, channels, kind, units, processing):
    meta = dict(source.metadata)
    meta.pop("_fnirs_qc", None)
    optical = dict(meta["fnirs"], kind=kind, channels=channels)
    if source.metadata["fnirs"]["kind"] == "intensity" and kind == "od":
        optical["reference"] = processing["reference"]
    if kind == "od":
        optical["log_base"] = processing["log_base"]
    optical["history"] = [*processing["history"], {
        "method": "fnirs_basic", "input_kind": source.metadata["fnirs"]["kind"],
        "output_kind": kind, "detrended_segments": processing["detrended_segments"],
        "filtered_segments": processing["filtered_segments"],
    }]
    meta["fnirs"] = optical
    return Signal(np.asarray(data), source.sfreq, [c["name"] for c in channels], units,
                  "FNIRS", source.signal_id, list(source.events), meta)


def _hb_channel(info, label):
    # These fields describe a pair, not a single wavelength.
    row = {k: info[k] for k in ("source", "detector", "short", "position_mm",
                                 "position_2d_mm", "distance_mm", "reference") if k in info}
    row.update(chromophore=label, name=f"{row['source']}-{row['detector']} {label}")
    return row


def _mbll(od, channels, meta, processing, override, warnings, total=True):
    base = str(processing["log_base"]).lower()
    if base not in {"10", "10.0", "e"}:
        warnings.append("ΔOD 对数底未知，保留光密度，未换算浓度。")
        return None
    if meta["kind"] == "od" and not meta.get("reference") and not all(
            row.get("reference") for row in channels):
        warnings.append("ΔOD 未声明参考，换算结果沿用输入零点，不能比较绝对基线。")
    processing.update(
        mbll="十进制吸光度，按波长与有效光程加权构造矩阵，最小二乘解算（μM）",
        extinction_source="Scott Prahl · https://omlc.org/spectra/hemoglobin/summary.html",
        dpf_source="用户参数" if override is not None else "通道或记录元数据",
    )
    groups = _pairs(channels)
    if sum(map(len, groups.values())) != len(channels):
        warnings.append("部分通道缺少源探映射，不能换算浓度。")
    data, table = [], []
    for (s, d), ids in groups.items():
        pair = f"{s}-{d}"
        spec = [channels[i] for i in ids]
        waves = [_positive(c.get("wavelength_nm")) for c in spec]
        if len(waves) < 2 or None in waves or len(set(waves)) != len(waves):
            warnings.append(f"{pair} 需要至少两个不同且无重复的已知波长，保留 ΔOD。")
            continue
        if min(waves) < _WAVELENGTHS[0] or max(waves) > _WAVELENGTHS[-1]:
            warnings.append(f"{pair} 波长超出消光系数表 650–950 nm，保留 ΔOD。")
            continue
        distances = [_positive(c.get("distance_mm")) for c in spec]
        dpf = [_positive(override if override is not None else c.get("dpf", meta.get("dpf")))
               for c in spec]
        paths = [_positive(c.get("pathlength_mm")) for c in spec]
        if None not in paths and override is None:
            path_cm = np.array(paths) / 10
            dpf = None
        elif None not in distances and None not in dpf:
            path_cm = np.array(distances) / 10 * dpf
        else:
            warnings.append(f"{pair} 缺少有效源探距离、DPF 或等效光程，保留 ΔOD。")
            continue
        if (None not in distances and not np.allclose(distances, distances[0], atol=0.01)
                or len({c.get("short") for c in spec}) > 1):
            warnings.append(f"{pair} 源探距离或长短通道标记不一致，保留 ΔOD。")
            continue
        refs = [c.get("reference", meta.get("reference")) for c in spec]
        if meta["kind"] == "od" and any(ref != refs[0] for ref in refs):
            warnings.append(f"{pair} 光密度参考不一致，保留 ΔOD。")
            continue
        eps = np.column_stack([np.interp(waves, _WAVELENGTHS, col) for col in _EXTINCTION.T])
        design = eps * path_cm[:, None]
        condition = float(np.linalg.cond(design)) if np.isfinite(design).all() else np.inf
        if not np.isfinite(condition) or condition > 100:
            warnings.append(f"{pair} 光谱矩阵病态，保留 ΔOD。")
            continue
        block = od.data[ids]
        good = np.all(np.isfinite(block), axis=0)
        if not good.any():
            warnings.append(f"{pair} 无同步有效波长样本，保留 ΔOD。")
            continue
        response = block[:, good] / np.log(10) if base == "e" else block[:, good]
        # epsilon in cm^-1 mM^-1, path in cm. Convert mM to uM.
        values = np.full((2, od.n_samples), np.nan)
        values[:, good] = 1000 * np.linalg.lstsq(design, response, rcond=None)[0]
        if not np.isfinite(values[:, good]).all():
            warnings.append(f"{pair} 浓度解算出现非有限值，保留 ΔOD。")
            continue
        data.extend(values)
        table.extend(_hb_channel(spec[0], k) for k in ("HbO", "HbR"))
        if total:
            data.append(values[0] + values[1])
            table.append(_hb_channel(spec[0], "HbT"))
        processing["paths"].append({
            "pair": pair, "wavelengths_nm": waves, "distance_mm": distances[0],
            "dpf": dpf, "pathlength_cm": path_cm.tolist(),
            "condition_number": condition,
        })
    if data:
        return _derived(od, data, table, "hb", "uM", processing)
    return None


def _with_total(values, channels, meta, units, warnings):
    """Never add channels across pairs, references or concentration scales."""
    data, table = list(values), list(channels)
    for (s, d), ids in _pairs(channels).items():
        labels = [channels[i].get("chromophore") for i in ids]
        if "HbT" in labels or labels.count("HbO") != 1 or labels.count("HbR") != 1:
            continue
        a, b = (ids[labels.index(k)] for k in ("HbO", "HbR"))
        rows = [channels[a], channels[b]]
        ref = [c.get("reference", meta.get("reference")) for c in rows]
        if not ref[0] or ref[0] != ref[1]:
            warnings.append(f"{s}-{d} 的 HbO、HbR 共同参考未经确认，未计算 ΔHbT。")
            continue
        if (any(c.get("units", units) != units for c in rows)
                or rows[0].get("short") != rows[1].get("short")):
            warnings.append(f"{s}-{d} 的单位或长短通道标记不一致，未计算 ΔHbT。")
            continue
        summed = values[a] + values[b]
        ch = _hb_channel(rows[0], "HbT")
        if not np.isfinite(summed).any() or ch["name"] in {c["name"] for c in table}:
            warnings.append(f"{s}-{d} 缺少同步有效样本或通道名冲突，未计算 ΔHbT。")
            continue
        data.append(summed)
        table.append(ch)
    return np.asarray(data), table


def _stats(signal, kind, channels, values, units):
    rows = []
    for ch, row in zip(channels, values):
        valid = row[np.isfinite(row)]
        result = dict(ch, kind=kind, units=units, valid_seconds=valid.size / signal.sfreq,
                      valid_fraction=valid.size / row.size)
        if valid.size:
            p25, med, p75 = np.percentile(valid, [25, 50, 75])
            result.update(mean=float(np.mean(valid)), std=float(np.std(valid)),
                          median=float(med), iqr=float(p75 - p25),
                          peak_to_peak=float(np.ptp(valid)))
        else:
            result.update(mean=None, std=None, median=None, iqr=None, peak_to_peak=None)
        rows.append(result)
    return rows


_LABELS = {"od": "ΔOD", "hb": "血红蛋白变化", "hbo": "ΔHbO", "hbr": "ΔHbR",
           "hbt": "ΔHbT", "stats": "全程统计", "sci": "头皮耦合指数 SCI"}


def _unmet(params, signal, od, qc, stats):
    requested = set(params.get("requested", []))
    if params.get("scope") in {"od", "hb", "stats"}:
        requested.add(params["scope"])
    available = set()
    if any(q["sci"] is not None for q in qc):
        available.add("sci")
    if od is not None and np.isfinite(od.data).any():
        available.add("od")
    if any(row["valid_seconds"] > 0 for row in stats):
        available.add("stats")
    optical = signal.metadata["fnirs"]
    if optical["kind"] == "hb" and signal.units.lower() not in _MISSING:
        for ch, row in zip(optical.get("channels", []), signal.data):
            if np.isfinite(row).any():
                available.add("hb")
                available.add(str(ch.get("chromophore")).lower())
    reasons = [f"{_LABELS.get(k, k)} 缺少必要信息或有效数据，未交付。"
               for k in sorted(requested - available)]
    if not any(q["valid_seconds"] for q in qc):
        reasons.append("所有输入通道均无有效样本。")
    return reasons


@register("feature.fnirs_basic")
class FnirsBasic(BaseCapability):
    spec = CapabilitySpec(
        name="feature.fnirs_basic",
        version="1.0.0",
        title="连续波 fNIRS 基础分析",
        description="光学质控、光密度、头皮耦合、分段预处理、条件换算与全程描述。",
        stage="feature",
        modalities=("FNIRS",),
        input_ports={"signal": PortSpec("signal", "signal", True, "带光学通道表的信号")},
        output_ports={
            "summary": PortSpec("summary", "any", True, "各层质量、统计与处理记录"),
            "signal": PortSpec("signal", "signal", True, "最后可用层级的信号"),
            "od": PortSpec("od", "any", True, "可用时的光密度信号，否则为空字典"),
        },
        params_schema={
            "type": "object",
            "properties": {
                "scope": {"type": "string", "enum": ["full", "quality", "od", "hb", "stats", "prepare"]},
                "exclude": {"type": "array", "items": {"type": "string", "enum": list(_LABELS)}},
                "requested": {"type": "array", "items": {"type": "string", "enum": list(_LABELS)}},
                "dpf": {"type": "number", "exclusiveMinimum": 0},
                "bandpass": {"type": "array", "items": {"type": "number"}},
                "detrend": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        limitations=["光程不足时仅给出光密度。浅层及全身生理干扰可能仍存在。"],
    )

    def run(self, ctx, inputs, params):
        signal = as_signal(inputs["signal"])
        if signal.modality != "FNIRS":
            raise ValueError("feature.fnirs_basic 仅处理 FNIRS 数据")
        if "dpf" in params and _positive(params["dpf"]) is None:
            raise ValueError("DPF 必须为有限正数")
        if any(not isinstance(k, str) or k not in _LABELS for k in params.get("requested", [])):
            raise ValueError("无效的 fNIRS 请求项目")
        scope = params.get("scope", "full")
        meta = signal.metadata["fnirs"]
        kind = meta["kind"]
        channels = _channels(signal)
        cached = signal.metadata.get("_fnirs_qc")
        if cached is None:
            cached = optical_quality(signal).outputs["signal"].metadata["_fnirs_qc"]
        qc = [dict(q, sci=None, sci_reason="当前输入无法计算 SCI", sci_seconds=0.0)
              for q in cached["rows"]]
        x = signal.data.copy()
        for ch, row in zip(channels, x):
            for a, b in cached["invalid_ranges"][ch["name"]]:
                row[a:b] = np.nan
        processing = {
            "reference": ("逐波长全部有效样本的平均光强" if kind == "intensity"
                          else meta.get("reference") or "未提供"),
            "log_base": "10" if kind == "intensity" else meta.get("log_base"),
            "history": meta.get("history") or [], "motion": _MOTION,
            "detrend": False, "bandpass": None, "filtered_segments": 0,
            "detrended_segments": 0, "skipped_segments": 0, "paths": [],
        }
        warnings, stats = [], []
        if any(c.get("short") for c in channels):
            warnings.append("短距离通道在基础分析中单独报告。")
        if scope != "quality":
            warnings.append("浅层血流和全身生理干扰可能仍存在，不能据此推断脑区激活。")
        known = kind in {"intensity", "od", "hb"} and signal.units.lower() not in _MISSING
        excluded = set(params.get("exclude", []))
        summarize = "stats" not in excluded and (scope in {"full", "stats"} or "stats" in params.get("requested", []))
        input_only = scope in {"quality", "stats"}
        od = None
        final = _derived(signal, x, channels, kind, signal.units, processing)
        if not known:
            warnings.append("信号层级或单位不明确，仅保留波形与质量信息，暂停定量分析。")
        elif kind in {"intensity", "od"}:
            if summarize and (kind == "intensity" or input_only or "od" in excluded):
                stats.extend(_stats(signal, kind, channels, x, signal.units))
            if "od" not in excluded and (not input_only or "sci" not in excluded):
                density = _density(x, qc) if kind == "intensity" else x
                if "sci" not in excluded:
                    processing.update(sci_band_hz=list(_SCI_BAND), sci_min_seconds=_SCI_SECONDS,
                                      sci_method="同源探对不同波长零延迟相关，按有效片段长度加权")
                    _sci(density, channels, qc, signal.sfreq)
                if not input_only:
                    density = _preprocess(density, signal.sfreq, params, processing, warnings)
                    od = _derived(signal, density, channels, "od", "OD", processing)
                    final = od
                    if summarize:
                        stats.extend(_stats(od, "od", channels, density, od.units))
            if od is not None and scope != "od" and "hb" not in excluded:
                hb = _mbll(od, channels, meta, processing, params.get("dpf"), warnings,
                           total="hbt" not in excluded)
                if hb is not None:
                    final = hb
                    if summarize:
                        stats.extend(_stats(hb, "hb", _channels(hb), hb.data, hb.units))
        elif kind == "hb" and scope not in {"quality", "od"}:
            values, table = x, channels
            if not input_only:
                values = _preprocess(x, signal.sfreq, params, processing, warnings)
                if not excluded & {"hb", "hbt"}:
                    values, table = _with_total(values, channels, meta, signal.units, warnings)
            final = _derived(signal, values, table, "hb", signal.units, processing)
            if summarize:
                stats.extend(_stats(final, "hb", table, values, final.units))
        unmet = _unmet(params, final, od, qc, stats)
        summary = {
            "signal_id": signal.signal_id, "method": "fnirs_basic", "scope": scope,
            "input_kind": kind, "input_units": signal.units,
            "kind": final.metadata["fnirs"]["kind"], "units": final.units,
            "channels": _channels(final), "qc": qc, "stats": stats,
            "warnings": warnings, "processing": processing, "unmet": unmet,
        }
        return ModuleResult(
            outputs={"signal": final, "summary": summary, "od": od if od is not None else {}},
            metrics={"kind": summary["kind"], "output_channels": final.n_channels,
                     "sci_channels": sum(q["sci"] is not None for q in qc),
                     "mbll_pairs": len(processing["paths"])},
            warnings=warnings + unmet,
        )
