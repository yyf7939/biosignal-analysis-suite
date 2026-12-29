"""Opt-in fNIRS event-locked descriptions and single-recording GLMs."""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate, special, stats

from ..contracts import Signal

_WINDOWS = {"baseline": [-2, 0], "response": [0, 15]}
_GLM = {"hrf_duration", "contrasts", "inference", "hac_lags"}


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def validate(method: str, config: dict) -> None:
    """Validate a request independently of whether an event stream exists."""
    if method not in ("block", "glm") or not isinstance(config, dict):
        raise ValueError("任务方法应为 block 或 glm，配置应为对象")
    allowed = {"channels", "conditions"} | (set(_WINDOWS) if method == "block" else _GLM)
    if unknown := set(config) - allowed:
        raise ValueError(f"{method} 不接受参数 {sorted(unknown)}")
    for key in ("conditions", "channels"):
        if key in config:
            names = config[key]
            if (not isinstance(names, list) or not names or not all(map(_name, names))
                    or len(set(names)) != len(names)):
                raise ValueError(f"{key} 需要不重复的非空名称列表")
    if method == "block":
        for key, default in _WINDOWS.items():
            win = config.get(key, default)
            if not (isinstance(win, list) and len(win) == 2 and all(map(_number, win))
                    and win[0] < win[1] and (win[1] <= 0 if key == "baseline" else win[0] >= 0)):
                raise ValueError("需要刺激前基线窗与刺激后响应窗，单位为秒")
        return
    duration = config.get("hrf_duration", 32)
    if not _number(duration) or not 16 <= duration <= 120:
        raise ValueError("hrf_duration 应在 16–120 秒之间")
    infer = config.get("inference", False)
    if type(infer) is not bool:
        raise ValueError("inference 应为布尔值")
    if "hac_lags" in config and (
            not infer or type(config["hac_lags"]) is not int or config["hac_lags"] < 1):
        raise ValueError("hac_lags 需要明确开启推断并提供正整数")
    contrasts = config.get("contrasts", {})
    if not isinstance(contrasts, dict):
        raise ValueError("contrasts 应为对比名称到条件权重表的映射")
    for label, weights in contrasts.items():
        if (not _name(label) or not isinstance(weights, dict) or not all(map(_name, weights))
                or not all(map(_number, weights.values())) or not any(weights.values())
                or ("conditions" in config and set(weights) - set(config["conditions"]))):
            raise ValueError(f"对比 {label} 需要已选择条件的有限权重，且不能全为零")


def _table(out, title, columns, rows):
    if rows:
        out["tables"].append({"title": title, "columns": columns, "rows": rows})


def event_window(sig, events, cfg, out):
    """Use the same sample grid and overlap warning for curves and channel maps."""
    baseline, response = [cfg.get(k, v) for k, v in _WINDOWS.items()]
    a, b, c, d = (math.ceil(t * sig.sfreq - 1e-9) for t in [*baseline, *response])
    if b <= a or d - c < 2 or d - a > sig.n_samples:
        out["unmet"].append("基线或响应窗超出记录范围，或基线不足一点、响应不足两点。")
        return
    windows = [(e.onset + baseline[0], e.onset + max(response[1], e.duration)) for e in events]
    if any(x[1] > y[0] for x, y in zip(windows, windows[1:])):
        out["warnings"].append("相邻事件的分析窗或刺激时间重叠，基线或响应可能混叠。")
    return a, b, c, d


def trial_starts(events, label, fs):
    return [int(math.floor(e.onset * fs + .5)) for e in events if e.label == label]


def _block(sig, events, labels, channels, cfg, out):
    window = event_window(sig, events, cfg, out)
    if window is None:
        return
    a, b, c, d = window
    baseline, response = [cfg.get(k, v) for k, v in _WINDOWS.items()]
    time = np.arange(c, d) / sig.sfreq
    rows = []
    for label in labels:
        starts = trial_starts(events, label, sig.sfreq)
        if not starts:
            continue
        series = {}
        for i in channels:
            name = sig.ch_names[i]
            total = np.zeros(d - c)
            n = 0
            for start in starts:
                if start + a < 0 or start + d > sig.n_samples:
                    continue
                base = sig.data[i, start+a:start+b]
                trial = sig.data[i, start+c:start+d]
                if np.isfinite(base).all() and np.isfinite(trial).all():
                    total += trial - base.mean()
                    n += 1
            if not n:
                out["unmet"].append(f"{label} / {name} 无完整有效的基线和响应窗。")
                continue
            curve = total / n
            peak = int(np.argmax(abs(curve)))
            series[name] = curve.tolist()
            rows.append([label, name, len(starts), n, len(starts) - n,
                         "单次描述" if n == 1 else "分块平均",
                         float(curve.mean()), float(curve[peak]), float(time[peak]),
                         float(integrate.trapezoid(curve, time))])
        if series:
            out["plots"].append({"title": f"{label} · 基线校正后响应", "x": time.tolist(),
                                 "series": series, "xlabel": "相对事件时间 (s)", "ylabel": sig.units})
    title = f"任务响应 · 基线 {baseline} s，响应 {response} s（右端不含），单位 {sig.units}"
    _table(out, title, ["条件", "通道", "事件数", "有效", "剔除", "类型", "均值", "绝对值最大处的有符号峰值",
                        "达峰时间 (s)", f"有符号面积 ({sig.units}·s)"], rows)


def _design(sig, events, labels, duration):
    """Evaluate the convolution analytically, retaining fractional onsets."""
    t = np.arange(sig.n_samples) / sig.sfreq
    x = np.zeros((t.size, len(labels) + 2))
    x[:, -2] = 1
    x[:, -1] = np.linspace(-1, 1, t.size)
    columns = {name: i for i, name in enumerate(labels)}

    def integral(u):
        u = np.clip(u, 0, duration)
        return special.gammainc(6, u) - special.gammainc(16, u) / 6

    area = integral(duration)
    for e in events:
        lo, hi = np.searchsorted(t, [e.onset, e.onset + e.duration + duration])
        u = t[lo:hi] - e.onset
        if e.duration > 0:
            effect = integral(u) - integral(u - e.duration)
        else:
            effect = stats.gamma.pdf(u, 6) - stats.gamma.pdf(u, 16) / 6
        x[lo:hi, columns[e.label]] += effect / area
    return x


def _hac(x, residuals, valid, lags):
    # Preserve lags on the acquisition clock. Masked samples contribute zero
    # to the estimating equations and never shorten a distance across a gap.
    n, p = x.shape
    scores = np.zeros((valid.size, p))
    scores[valid] = np.linalg.pinv(x).T * residuals[:, None]
    cov = scores.T @ scores
    for k in range(1, lags + 1):
        cross = scores[k:].T @ scores[:-k]
        cov += (1 - k / (lags + 1)) * (cross + cross.T)
    return cov * (n / (n - p))


def _glm(sig, events, labels, channels, cfg, out):
    # Other known conditions are nuisance regressors, never reported as targets.
    modeled = list(dict.fromkeys(e.label for e in events))
    n_params = len(modeled) + 2
    if n_params >= sig.n_samples:
        out["unmet"].append("GLM 样本不足，无法估计全部条件与截距、漂移。")
        return
    duration = cfg.get("hrf_duration", 32)
    design = _design(sig, events, modeled, duration)
    targets = [("条件", label, {label: 1.}) for label in labels if label in modeled]
    for name, weights in cfg.get("contrasts", {}).items():
        if set(weights) - set(modeled):
            out["unmet"].append(f"对比 {name} 缺少条件 {sorted(set(weights) - set(modeled))}。")
        else:
            targets.append(("对比", name, weights))
    if not targets:
        return
    if any(not e.duration for e in events):
        out["warnings"].append("零持续时间的刺激按单位面积的瞬时事件建模。")
    if any(e.onset + e.duration + duration > sig.duration_s for e in events):
        out["warnings"].append("部分事件的 HRF 尾部超出记录，拟合仅使用观测时段。")
    infer = cfg.get("inference", False)
    effects, diagnostics, tests = [], [], []
    strong_serial = False
    if infer:
        out["warnings"].append("推断仅针对本条记录，使用 Newey–West 稳健标准误与双侧正态近似。"
                               "同一记录内所有可检验条件和对比共同做 BH 校正。")
    for i in channels:
        name = sig.ch_names[i]
        valid = np.isfinite(sig.data[i])
        x, y = design[valid], sig.data[i, valid]
        if len(y) <= n_params or np.ptp(y) == 0:
            out["unmet"].append(f"{name} 有效样本或信号变异不足，未拟合 GLM。")
            continue
        beta, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
        if rank < n_params or singular[0] / singular[-1] > 1e8:
            out["unmet"].append(f"{name} 设计矩阵秩不足或病态，未报告不可辨识的 GLM 系数。")
            continue
        residuals = y - x @ beta
        sse = float(residuals @ residuals)
        sst = float(np.sum((y - y.mean())**2))
        exact = sse <= np.finfo(float).eps * sst
        adj = np.diff(np.flatnonzero(valid)) == 1
        ar1 = None
        if not exact and adj.sum() >= 3:
            u, v = residuals[1:][adj], residuals[:-1][adj]
            if np.ptp(u) and np.ptp(v):
                ar1 = float(np.corrcoef(u, v)[0, 1])
                strong_serial |= abs(ar1) >= .5
        cov = None
        lag = None
        if infer:
            lags = cfg.get("hac_lags", max(1, int(4 * (len(y) / 100)**(2/9))))
            if exact or lags >= len(y) - n_params or not adj.any():
                out["unmet"].append(f"{name} 残差变异或连续有效样本不足以估计 HAC 标准误。")
            else:
                lag = lags
                cov = _hac(x, residuals, valid, lag)
        diagnostics.append([name, len(y), int(rank), float(singular[0] / singular[-1]),
                            1 - sse / sst, math.sqrt(sse / len(y)), ar1] + ([lag] if infer else []))
        for kind, label, weights in targets:
            vector = np.array([weights.get(col, 0.) for col in modeled] + [0., 0.])
            effect = float(vector @ beta)
            effects.append([name, kind, label, effect])
            if cov is None:
                continue
            variance = float(vector @ cov @ vector)
            if not np.isfinite(variance) or variance <= 0:
                out["unmet"].append(f"{name} / {label} 无可用的稳健方差。")
                continue
            se = math.sqrt(variance)
            z = effect / se
            tests.append([name, kind, label, se, z, float(2 * stats.norm.sf(abs(z)))])
    if strong_serial:
        caution = "部分通道残差相邻相关绝对值 ≥0.5，需检查未建模的慢漂移和系统性干扰。"
        if infer:
            caution += "短滞后 HAC 仍可能低估标准误，请核对滞后选择和效应稳定性。"
        out["warnings"].append(caution)
    if tests:
        adjusted = stats.false_discovery_control([r[-1] for r in tests], method="bh")
        for row, p in zip(tests, adjusted):
            row.append(float(p))
    _table(out, f"GLM · 双伽马 HRF {duration} s，含截距与线性漂移",
           ["通道", "类型", "目标", f"β 或线性对比 ({sig.units})"], effects)
    _table(out, "GLM 拟合与残差", ["通道", "有效点数", "秩", "条件数", "R²", "残差均方根",
                                      "残差相邻相关"] + (["HAC 滞后点数"] if infer else []), diagnostics)
    _table(out, "GLM 稳健推断", ["通道", "类型", "目标", "HAC 标准误", "z", "双侧 p", "BH 校正 p"], tests)


def analyze(signal: Signal, method: str, config: dict) -> dict:
    validate(method, config)
    out = {"tables": [], "plots": [], "warnings": [], "unmet": []}
    if (signal.modality != "FNIRS" or signal.metadata.get("fnirs", {}).get("kind") not in {"hb", "od"}
            or signal.units in {"", "unknown", "uV"}):
        out["unmet"].append("任务分析需要已确认单位的血红蛋白变化或 ΔOD。")
        return out
    events = sorted((e for e in signal.events if _name(e.label) and 0 <= e.onset < signal.duration_s
                     and 0 <= e.duration and e.onset + e.duration <= signal.duration_s + 1e-9),
                    key=lambda e: e.onset)
    if not events:
        out["unmet"].append("缺少记录范围内带条件标签的有效事件。")
        return out
    if len(events) != len(signal.events):
        out["warnings"].append(f"忽略 {len(signal.events) - len(events)} 个无标签或时间无效的事件。")
    labels = config.get("conditions", list(dict.fromkeys(e.label for e in events)))
    names = config.get("channels", signal.ch_names)
    channels = signal.channel_indices(names)
    for key, missing in (("条件", set(labels) - {e.label for e in events}),
                         ("通道", set(names) - set(signal.ch_names))):
        if missing:
            out["unmet"].append(f"缺少指定{key} {sorted(missing)}。")
    if channels:
        run = _block if method == "block" else _glm
        run(signal, events, labels, channels, config, out)
    return out
