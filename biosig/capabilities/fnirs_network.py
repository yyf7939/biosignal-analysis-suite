"""Explicitly requested per-record optical denoising, spectra and networks.

All operations consume the last valid optical layer, preserve gaps, and never
turn a short channel or a file annotation into a request for another method.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
from scipy import interpolate, signal as dsp

from .fnirs import _channels, _segments


_CLEAN = {"short", "physio", "tddr", "wavelet", "spline"}
_REST = {"psd", "alff", "connectivity", "coherence", "dynamic", "graph"}
_OPTIONS = {
    "short": {"mapping"}, "physio": {"regressors"}, "wavelet": {"levels", "iqr"},
    "spline": {"threshold"}, "dynamic": {"window_s", "step_s"}, "graph": {"threshold"},
}
_TITLES = {"short": "短通道回归", "physio": "生理回归", "tddr": "TDDR",
           "wavelet": "Haar 小波校正", "spline": "三次样条校正"}


def _number(x):
    return type(x) in (int, float) and abs(x) <= np.finfo(float).max


def _names(x):
    return (isinstance(x, list) and bool(x) and all(isinstance(k, str) and k.strip() for k in x)
            and len(set(x)) == len(x))


def validate(method, config):
    """Check only explicit settings. Unusable data are reported at execution."""
    if method not in _CLEAN | _REST:
        raise ValueError(f"未知 fNIRS 方法 {method}")
    allowed = {"channels"} | _OPTIONS.get(method, set())
    if method in _REST:
        allowed |= {"band", "interval"}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError(f"fNIRS {method} 参数仅支持 {sorted(allowed)}")
    if "channels" in config and not _names(config["channels"]):
        raise ValueError("channels 应为非空、不重复的通道名列表")
    for k in ("band", "interval"):
        pair = config.get(k)
        if k in config and not (isinstance(pair, list) and len(pair) == 2 and all(map(_number, pair))
                                and 0 <= pair[0] < pair[1] and (k != "band" or pair[0] > 0 or method == "psd")):
            raise ValueError(f"{k} 应为递增非负二元数组，带通下限须大于零")
    for k in ("iqr", "threshold", "window_s", "step_s"):
        if k in config and (not _number(config[k]) or config[k] <= 0):
            raise ValueError(f"fNIRS {k} 必须为正数")
    if method == "graph" and config.get("threshold", 0.5) >= 1:
        raise ValueError("图阈值须满足 0 < threshold < 1")
    if "levels" in config and not (type(config["levels"]) is int and 1 <= config["levels"] <= 10):
        raise ValueError("Haar 分解 levels 应为 1–10 的整数")
    if "mapping" in config:
        mapping = config["mapping"]
        if not (isinstance(mapping, dict) and mapping and
                all(isinstance(v, str) and v.strip() for pair in mapping.items() for v in pair)):
            raise ValueError("mapping 应为目标名称到短通道名称的映射")
        if "channels" in config and set(mapping) != set(config["channels"]):
            raise ValueError("短通道 mapping 必须覆盖且仅覆盖指定的 channels")
    if "regressors" in config:
        names = config["regressors"]
        if not _names(names) or set(names) - {"heart_rate", "respiration"}:
            raise ValueError("regressors 应显式指定 heart_rate、respiration 或两者")


def _layer(ch):
    return ch.get("chromophore") or (f'{ch["wavelength_nm"]:g} nm' if ch.get("wavelength_nm") else None)


def _short_reference(signal, i, channels, mapping):
    ch = channels[i]
    if ch.get("short") or not _layer(ch):
        raise ValueError("目标为短通道或未标明测量组分")
    choices = [j for j, c in enumerate(channels)
               if c.get("short") and _layer(c) == _layer(ch)
               and (not mapping or mapping[ch["name"]] == c["name"])]
    if len(choices) != 1:
        raise ValueError("缺少唯一且同组分的有效短通道，请检查 short 与 mapping")
    j = choices[0]
    ref = channels[j]
    if ref.get("distance_mm") and ch.get("distance_mm") and ref["distance_mm"] >= ch["distance_mm"]:
        raise ValueError("短通道距离未小于目标通道")
    if ref.get("source") and ref.get("detector") and all(ref[k] == ch.get(k) for k in ("source", "detector")):
        raise ValueError("短通道与目标源探对重复")
    return signal.data[[j]], [ref["name"]]


def _physiology(signal, names):
    aux = signal.metadata.get("request_metadata", {}).get("physio")
    if not names:
        raise ValueError("需指定生理回归项 regressors")
    if not isinstance(aux, dict):
        raise ValueError("缺少记录级 metadata.physio 生理参照")
    for k, target in (("sfreq", signal.sfreq),
                      ("time_origin_s", signal.metadata["fnirs"].get("time_origin_s", 0.))):
        if not _number(aux.get(k)) or not math.isclose(aux[k], target, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"physio.{k} 缺失或与光学时间轴不一致")
    arrays = []
    for name in names:
        x = aux.get(name)
        if not (isinstance(x, list) and len(x) == signal.n_samples and
                all(v is None or _number(v) for v in x)):
            raise ValueError(f"physio.{name} 应为与光学记录等长的同步数值数组")
        arrays.append(np.asarray(x, dtype=float))
    return np.stack(arrays), names


def _regress(y, regressors):
    good = np.isfinite(y) & np.all(np.isfinite(regressors), axis=0)
    n = int(good.sum())
    if n < max(12, 4 * (1 + len(regressors))) or n < 0.8 * np.isfinite(y).sum():
        raise ValueError("同步有效样本不足，未执行回归")
    X = regressors[:, good].T
    X = X - np.mean(X, axis=0)
    scale = X.std(axis=0)
    if not np.all(scale > 0) or np.linalg.cond(X / scale) > 1e6:
        raise ValueError("参照为常数或设计矩阵病态，未执行回归")
    target = y[good]
    beta = np.linalg.lstsq(X / scale, target - target.mean(), rcond=None)[0] / scale
    corrected = np.full_like(y, np.nan)
    corrected[good] = target - X @ beta
    return corrected, {"coefficients": beta.tolist(), "usable_samples": n}


def _tddr(x, fs):
    """Tukey bisquare reweighting of low-frequency temporal differences."""
    low = x - np.mean(x)
    if fs > 1:
        low = dsp.sosfiltfilt(dsp.butter(3, 0.5, fs=fs, output="sos"), low)
    d = np.diff(low)
    w = np.ones_like(d)
    center = 0.
    for _ in range(50):
        old = center
        center = np.average(d, weights=w)
        residuals = abs(d - center)
        scale = 1.4826 * np.median(residuals)
        if scale == 0:
            w = (residuals == 0).astype(float)
            break
        z = residuals / (4.685 * scale)
        w = np.maximum(0., 1 - z * z) ** 2
        if abs(center - old) <= 1e-8 * max(abs(center), abs(old), np.finfo(float).tiny):
            break
    else:
        raise ValueError("TDDR 在 50 次迭代内未收敛")
    repaired = np.cumsum(np.r_[0., w * (d - center)])
    out = x - low + repaired
    return out + x.mean() - out.mean(), int((w < 0.5).sum())


def _haar(x, levels, iqr):
    """Orthogonal Haar decomposition, detail rejection and reconstruction."""
    m = 2 ** levels
    y = np.pad(x, (0, -len(x) % m), mode="reflect")
    details = []
    removed = 0
    for _ in range(levels):
        left, right = y[::2], y[1::2]
        d = (left - right) / np.sqrt(2.)
        q1, q3 = np.percentile(d, [25., 75.])
        width = iqr * (q3 - q1)
        mask = (d < q1 - width) | (d > q3 + width)
        removed += int(mask.sum())
        d[mask] = 0.
        details.append(d)
        y = (left + right) / np.sqrt(2.)
    for d in reversed(details):
        y = np.column_stack([y + d, y - d]).ravel() / np.sqrt(2.)
    return y[:len(x)], removed


def _spline(x, threshold):
    d = np.diff(x)
    deviation = abs(d - np.median(d))
    scale = max(1.4826 * np.median(deviation), np.finfo(float).eps * np.max(abs(x)))
    jumps = np.flatnonzero(deviation > threshold * scale)
    out = x.copy()
    # Repair only bounded, isolated excursions; never extrapolate across edges.
    bad = np.zeros(len(x), dtype=bool)
    bad[jumps] = bad[jumps + 1] = True
    changed = 0
    for a, b in _segments(bad):
        if a < 2 or b + 2 > len(x) or bad[a - 2] or bad[b + 1]:
            continue
        idx = [a - 2, a - 1, b, b + 1]
        out[a:b] = interpolate.CubicSpline(idx, x[idx], bc_type="natural")(np.arange(a, b))
        changed += b - a
    return out, changed


def _motion(x, fs, method, cfg):
    out = x.copy()
    count = changed = skipped = 0
    minimum = max(16, 4 * 2 ** cfg.get("levels", 3)) if method == "wavelet" else 16
    for a, b in _segments(np.isfinite(x)):
        if b - a < minimum:
            skipped += 1
            continue
        segment = x[a:b]
        if method == "tddr":
            out[a:b], n = _tddr(segment, fs)
        elif method == "wavelet":
            out[a:b], n = _haar(segment, cfg.get("levels", 3), cfg.get("iqr", 1.5))
        else:
            out[a:b], n = _spline(segment, cfg.get("threshold", 6))
        changed += n
        count += 1
    if not count:
        raise ValueError(f"无至少 {minimum} 点的连续有效片段")
    return out, {"segments": count, "skipped_segments": skipped, "flagged": changed}


def _totals(signal, channels):
    """Identify demonstrably additive totals; do not assume a common baseline."""
    pairs = defaultdict(dict)
    for i, c in enumerate(channels):
        if c.get("source") and c.get("detector") and c.get("chromophore"):
            pairs[c["source"], c["detector"]][c["chromophore"]] = i
    for pair in pairs.values():
        if set(pair) >= {"HbO", "HbR", "HbT"}:
            a, b, t = (pair[k] for k in ("HbO", "HbR", "HbT"))
            summed = signal.data[a] + signal.data[b]
            if np.isfinite(summed).any() and np.allclose(signal.data[t], summed, equal_nan=True):
                yield a, b, t


def _values(arr):
    return [float(v) if np.isfinite(v) else None for v in arr]


def _clean(signal, method, cfg, indices, channels, result):
    corrected = signal.copy()
    totals = [(a, b, t) for a, b, t in _totals(signal, channels) if a in indices or b in indices]
    derived = {t for _, _, t in totals}
    details = result["corrections"] = {}
    rows = []
    title = _TITLES[method]
    if method == "physio":
        auxiliary = _physiology(signal, cfg.get("regressors"))
    for i in indices:
        if i in derived:
            continue
        name, x = signal.ch_names[i], signal.data[i]
        try:
            if not _varying(x[np.isfinite(x)]):
                raise ValueError("缺少有效波动")
            if method in ("short", "physio"):
                reg, refs = (_short_reference(signal, i, channels, cfg.get("mapping"))
                             if method == "short" else auxiliary)
                y, info = _regress(x, reg)
                info["references"] = refs
            else:
                y, info = _motion(x, signal.sfreq, method, cfg)
                if info["skipped_segments"]:
                    result["warnings"].append(f"{name} 有 {info['skipped_segments']} 段过短，保持原样")
            if not np.isfinite(y).any() or np.isinf(y).any():
                raise ValueError("校正结果无效")
        except (ValueError, np.linalg.LinAlgError) as exc:
            result["unmet"].append(f"{name} {title}未交付，{exc}")
            continue
        corrected.data[i] = y
        details[name] = info
        if channels[i].get("chromophore") == "HbT":
            result["warnings"].append(f"{name} 单独处理，不能与未经同样处理的分量直接比较")
    for a, b, t in totals:
        done = [signal.ch_names[k] in details for k in (a, b)]
        if not any(done):
            continue
        corrected.data[t] = np.where(np.isfinite(signal.data[t]), corrected.data[a] + corrected.data[b], np.nan)
        details[signal.ch_names[t]] = {"sum": [signal.ch_names[a], signal.ch_names[b]]}
        result["warnings"].append(f"{signal.ch_names[t]} 已按输出 HbO 与 HbR 重新求和"
                                  + ("" if all(done) else "，仅一个分量完成校正"))
    if not details:
        return
    for name, info in details.items():
        i = signal.ch_names.index(name)
        x, y = signal.data[i], corrected.data[i]
        mask = np.isfinite(y)
        if not mask.any():
            result["unmet"].append(f"{name} 缺少同步有效样本")
            continue
        note = "、".join(info.get("references", []))
        if "sum" in info:
            note = "按输出分量求和"
        if "segments" in info:
            note = f"处理 {info['segments']} 段，标记 {info['flagged']} 项"
        rows.append([name, note, int(mask.sum()), float(np.std(x[mask])), float(np.std(y[mask]))])
        if not result["plots"]:
            start = int(np.flatnonzero(mask)[0])
            sl = slice(start, start + 1200)
            result["plots"].append({"title": f"{name} · {title}（首个有效点起最多 1200 点）",
                                    "x": (np.arange(start, min(start + 1200, len(x))) / signal.sfreq).tolist(),
                                    "series": {"处理前": _values(x[sl]), "处理后": _values(y[sl])},
                                    "xlabel": "时间 (s)", "ylabel": signal.units})
    result["tables"].append({"title": f"{title}对照 ({signal.units})",
                             "columns": ["通道", "参照或处理", "共同样本", "处理前标准差", "处理后标准差"],
                             "rows": rows})
    meta = signal.metadata["fnirs"]
    history = [*meta.get("history", []), {"method": method, "channels": list(details), "config": cfg}]
    corrected.metadata["fnirs"] = dict(meta, history=history)
    corrected.metadata.pop("_fnirs_qc", None)
    result["signal"] = corrected


def _varying(x):
    return x.size >= 2 and np.ptp(x) > 16 * np.finfo(float).eps * np.max(abs(x))


def _span(data, start, stop, minimum):
    valid = np.all(np.isfinite(data[:, start:stop]), axis=0)
    a, b = max(_segments(valid), key=lambda p: p[1] - p[0], default=(0, 0))
    if b - a < minimum:
        raise ValueError(f"连续共同有效片段过短，至少需要 {minimum} 个样本")
    rows = data[:, a + start:b + start]
    if not all(_varying(row) for row in rows):
        raise ValueError("存在无有效波动的通道")
    return rows, a + start, b + start


def _spectrum(signal, indices, method, start, stop, lo, hi, result):
    fs = signal.sfreq
    rows = []
    spectra = result["spectra"] = {}
    for i in indices:
        name = signal.ch_names[i]
        try:
            if lo and (stop - start) * lo < 2 * fs:
                raise ValueError("记录不足两个低频周期")
            data, a, b = _span(signal.data[[i]], start, stop,
                               max(32, math.ceil(2 * fs / lo)) if lo else 32)
            if method == "psd":
                # Welch mean density, with a sufficiently long window for the low edge.
                width = min(b - a, max(256, math.ceil(fs / lo) if lo else 256))
                f, power = dsp.welch(data[0], fs=fs, nperseg=width)
                unit = f"{signal.units}²/Hz"
            else:
                width = b - a
                f, power = dsp.periodogram(data[0], fs=fs, window="hann", scaling="spectrum")
                power = np.sqrt(2. * power)
                unit = signal.units
            use = (f >= lo) & (f <= hi)
            if not np.any(use):
                raise ValueError("该频带无可用频点")
            freq, values = f[use], power[use]
            peak = int(np.argmax(values))
            spectra[name] = {"frequency_hz": freq.tolist(), "values": values.tolist(),
                             "unit": unit, "interval": [a / fs, b / fs], "nperseg": width}
            rows.append([name, a / fs, b / fs, float(freq[peak]), float(values[peak]), float(values.mean())])
            if len(result["plots"]) < 4:
                result["plots"].append({"title": f"{name} · {method.upper()}", "x": freq.tolist(),
                                        "series": {method.upper(): values.tolist()},
                                        "xlabel": "频率 (Hz)", "ylabel": unit})
        except ValueError as exc:
            result["unmet"].append(f"{name} {method.upper()} 未交付，{exc}")
    if rows:
        result["tables"].append({"title": f"{method.upper()} · {lo:g}–{hi:g} Hz ({unit})",
                                 "columns": ["通道", "起点 (s)", "终点 (s)", "峰频 (Hz)", "峰值",
                                             "ALFF" if method == "alff" else "频带平均功率密度"], "rows": rows})


def _coherence(data, fs, lo, hi):
    # Require >= 3 half-overlapped Welch windows to avoid single-segment Cxy = 1.
    width = data.shape[1] // 2
    width -= width % 2
    matrix = np.eye(len(data))
    for i in range(len(data)):
        for j in range(i):
            with np.errstate(divide="ignore", invalid="ignore"):
                f, c = dsp.coherence(data[i], data[j], fs=fs, nperseg=width)
            values = c[(f >= lo) & (f <= hi) & np.isfinite(c)]
            if not len(values):
                raise ValueError("频带内无可用相干估计")
            matrix[i, j] = matrix[j, i] = np.clip(np.mean(values), 0., 1.)
    return matrix


def _correlations(data):
    if not all(_varying(row) for row in data):
        raise ValueError("窗内通道无有效波动")
    corr = np.corrcoef(data)
    if not np.all(np.isfinite(corr)):
        raise ValueError("无法估计完整相关矩阵")
    return corr


def _network_metrics(corr, threshold):
    adjacency = (np.abs(corr) >= threshold).astype(int)
    np.fill_diagonal(adjacency, 0)
    degree = adjacency.sum(axis=1)
    den = degree * (degree - 1)
    triangles_twice = np.diag(adjacency @ adjacency @ adjacency)
    clustering = np.divide(triangles_twice, den, out=np.zeros(len(corr)), where=den > 0)
    return {"density": float(degree.mean() / (len(corr) - 1)), "degree": degree.tolist(),
            "clustering": clustering.tolist(), "threshold": threshold, "adjacency": adjacency.tolist()}


def _network(signal, indices, channels, method, cfg, start, stop, lo, hi, result):
    fs = signal.sfreq
    groups = defaultdict(list)
    for i in indices:
        groups[_layer(channels[i])].append(i)
    networks = result["networks"] = []
    for layer, ids in groups.items():
        names = [signal.ch_names[i] for i in ids]
        try:
            if not layer or len(ids) < 2:
                raise ValueError("需要至少两个同组分或同波长通道")
            if (stop - start) * lo < 2 * fs:
                raise ValueError("记录不足两个低频周期")
            data, a, b = _span(signal.data[ids], start, stop, max(32, math.ceil(2 * fs / lo)))
            record = {"layer": layer, "channels": names, "interval": [a / fs, b / fs], "band": [lo, hi]}
            title = f"{layer} · {lo:g}–{hi:g} Hz · {a/fs:g}–{b/fs:g} s"
            if method == "coherence":
                corr = _coherence(data, fs, lo, hi)
            else:
                sos = dsp.butter(2, [lo, hi], btype="bandpass", output="sos", fs=fs)
                data = dsp.sosfiltfilt(sos, data)
                if method == "dynamic":
                    win_s, step_s = cfg.get("window_s", max(100, 1 / lo)), cfg.get("step_s", 10)
                    if max(win_s, step_s) > (b - a) / fs:
                        raise ValueError("动态连接窗长或步长超过共同有效时长")
                    width, stride = round(fs * win_s), round(fs * step_s)
                    if width < max(16, math.ceil(fs / lo)) or stride < 1 or width + stride > b - a:
                        raise ValueError("动态连接至少需要两个完整窗口，每窗至少一个低频周期及 16 点，步长至少 1 点")
                    if (1 + (b - a - width) // stride) * len(ids) ** 2 > 2_000_000:
                        raise ValueError("动态矩阵超过 200 万个元素，请缩小通道集合、区间或增大步长")
                    matrices, times = [], []
                    for offset in range(0, b - a - width + 1, stride):
                        matrix = _correlations(data[:, offset:offset + width])
                        matrices.append(matrix.tolist())
                        times.append((a + offset + width / 2) / fs)
                    record.update(matrices=matrices, center_s=times, window_s=width / fs, step_s=stride / fs)
                    edges = [(i, j) for i in range(len(ids)) for j in range(i)]
                    series = {f"{names[i]} / {names[j]}": [m[i][j] for m in matrices] for i, j in edges[:4]}
                    result["plots"].append({"title": f"动态 Pearson 相关（前四条边） · {title}",
                                            "x": times, "series": series, "xlabel": "窗口中心 (s)", "ylabel": "r"})
                    result["tables"].append({"title": f"动态相关 · {title}",
                                             "columns": ["通道 A", "通道 B", "窗口数", "窗口均值", "标准差"],
                                             "rows": [[names[i], names[j], len(times),
                                                       float(np.mean([m[i][j] for m in matrices])),
                                                       float(np.std([m[i][j] for m in matrices]))]
                                                      for i, j in edges]})
                    networks.append(record)
                    continue
                corr = _correlations(data)
            if method == "graph":
                stats = _network_metrics(corr, cfg.get("threshold", 0.5))
                record.update(stats)
                result["tables"].append({"title": f"无向图 |r| ≥ {stats['threshold']:g} · {title}",
                                         "columns": ["节点", "度", "聚类系数", "全图密度"],
                                         "rows": [[n, k, c, stats["density"]] for n, k, c in
                                                  zip(names, stats["degree"], stats["clustering"])]})
            else:
                label = "平均幅值平方相干" if method == "coherence" else "Pearson 相关"
                record["matrix"] = corr.tolist()
                result["tables"].append({"title": f"{label}矩阵 · {title}", "columns": ["通道", *names],
                                         "rows": [[n, *row] for n, row in zip(names, record["matrix"])]})
            networks.append(record)
        except ValueError as exc:
            result["unmet"].append(f"{layer or '组分未明'} · {method} 未交付，{exc}")


def analyze(signal, method, config):
    validate(method, config)
    result = {"tables": [], "warnings": [], "unmet": [], "plots": []}
    try:
        meta = signal.metadata.get("fnirs", {})
        if (signal.modality != "FNIRS" or meta.get("kind") not in {"od", "hb"}
                or signal.units.lower() in {"unknown", "", "uv", "μv", "µv"}):
            raise ValueError("需要单位已知的光密度变化或血红蛋白信号")
        channels = _channels(signal)
        names = (config.get("channels") or list(config.get("mapping", {}))
                 or [ch["name"] for ch in channels if not ch.get("short")])
        if not names or set(names) - set(signal.ch_names):
            raise ValueError("缺少目标通道，请核对输入层级和通道名")
        indices = signal.channel_indices(names)
        if method in _CLEAN:
            _clean(signal, method, config, indices, channels, result)
        else:
            if len({bool(channels[i].get("short")) for i in indices}) > 1:
                raise ValueError("长短通道须分开分析")
            fs = signal.sfreq
            begin, end = config.get("interval", [0, signal.duration_s])
            if end > signal.duration_s + 1e-8:
                raise ValueError("分析区间超过记录时长")
            start, stop = (int(math.ceil(t * fs - 1e-9)) for t in (begin, end))
            lo, hi = config.get("band", [0, fs / 2] if method == "psd" else [0.01, 0.1])
            if hi > fs / 2 or (method != "psd" and hi >= fs / 2):
                raise ValueError("频带超出允许范围，请核对奈奎斯特频率")
            if method in {"psd", "alff"}:
                _spectrum(signal, indices, method, start, stop, lo, hi, result)
            else:
                _network(signal, indices, channels, method, config, start, stop, lo, hi, result)
                if result.get("networks"):
                    result["warnings"].append("按同组分最长共同有效段计算。浅层及系统性干扰可能残留，连接不代表因果或神经耦合。")
    except ValueError as exc:
        result["unmet"].append(f"fNIRS {method} 未交付，{exc}")
    return result
