"""Explicit network and causal analysis routes. Importing the catalog builds no plan."""

import math
from collections import Counter

from ...contracts import validate_params


def _route(capability, description, *aliases):
    return {
        "aliases": list(aliases), "modalities": ["EEG", "EMG", "ECG"],
        "capability": capability, "description": description,
    }


_DIRECTED = "feature.directed_connectivity"
_DISCOVERY = "causal.discovery"
ROUTES = {
    "trial_correlation": _route("stats.correlation", "逐记录估计独立试次间的特征关联，不作跨被试推断。",
                                "试次特征相关", "trial feature correlation", "stats.correlation"),
    "psi": _route(_DIRECTED, "至少两通道，互谱相位斜率近似，未归一化。",
                  "相位斜率指数", "phase slope index", "PSI"),
    "pdc": _route(_DIRECTED, "至少两通道，VAR 频域系数模近似，未归一化。",
                  "偏定向相干", "部分定向相干", "partial directed coherence", "PDC"),
    "dtf": _route(_DIRECTED, "至少两通道，VAR 传递矩阵模近似，未归一化。",
                  "定向传递函数", "有向传递函数", "directed transfer function", "DTF"),
    "spectral_granger": _route(_DIRECTED, "至少两通道，VAR 传递矩阵模平方代理量，未计算谱对数比。",
                               "谱格兰杰", "频域格兰杰", "频域Granger", "spectral granger"),
    "transfer_entropy": _route("causal.transfer_entropy", "至少两通道，分箱估计依赖样本量与历史长度。",
                               "转移熵", "传递熵", "transfer entropy"),
    "pcmci": _route(_DISCOVERY, "至少两通道，滞后偏相关简化版，筛选后的 p 值仅供探索。",
                    "PCMCI", "偏相关因果发现"),
    "dynotears": _route(_DISCOVERY, "至少两通道，滞后岭回归近似，未进行无环优化，p 值仅供探索。",
                        "DYNOTEARS", "滞后岭回归因果发现"),
    "imag_coherence": _route("feature.connectivity", "至少两通道，带通后解析信号交叉项虚部的时域代理量。",
                             "虚部相干", "虚相干", "imaginary coherence", "imaginary coherency"),
    "graph_metrics": _route("feature.graph_metrics", "至少三通道，逐窗平均连接后计算二值图指标。",
                            "图论指标", "图论网络指标", "图指标", "graph metrics"),
    "connectivity_test": _route("stats.connectivity_test", "至少两通道，跨窗汇总，相位随机化逐边 p 值未校正。",
                                "连接显著性检验", "连接矩阵显著性", "连接置换检验", "connectivity test"),
    "cluster_permutation": _route("stats.cluster_permutation", "两组可交换事件试次，每组至少两个。默认邻接为一维链。",
                                  "簇置换检验", "簇置换", "聚类置换检验", "聚类置换", "cluster permutation test", "cluster permutation",
                                  "cluster-based permutation"),
}


def register(registry):
    from .inputs import EventChannelSummary, SurrogateObserved

    for adapter in (EventChannelSummary, SurrogateObserved):
        if not registry.has(adapter.spec.name):
            registry.register(adapter)


def _number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"需要有限实数，收到 {x!r}")
    return x


def _interval(pair):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2 or _number(pair[0]) >= _number(pair[1]):
        raise ValueError(f"区间需要两个严格递增的有限实数，收到 {pair!r}")
    return list(pair)


def _check(b, cap, params):
    if not b.registry.has(cap):
        raise ValueError(f"尚未注册所需能力 {cap}")
    errors = validate_params(b.registry.spec(cap).params_schema, params)
    if errors:
        raise ValueError(f"{cap} — " + "，".join(errors))
    for key, value in params.items():
        if isinstance(value, float):
            _number(value)
        if key == "seed" and value < 0:
            raise ValueError("seed 必须非负")


def _add(b, cap, inputs, params, reason):
    # A rule changing the estimator on only one branch would invalidate the comparison.
    overrides = b.current_effects.params.get(cap, {})
    if any(key not in params or params[key] != value for key, value in overrides.items()):
        raise ValueError(f"{cap} 规则覆盖与显式分析参数冲突，请核对参数和规则")
    _check(b, cap, params)
    step = b.add(cap, inputs, params, reason=reason)
    if not step:
        raise ValueError(f"所需能力 {cap} 被规则禁用")
    return step


def _band(b, signal, last, requested, *, psi=False):
    lo, hi = 0, signal.sfreq * 0.49
    by_id = {step.step_id: step for step in b.steps}
    while last in by_id:
        step = by_id[last]
        if step.capability == "filter.bandpass":
            lo = max(lo, step.params["l_freq"])
            hi = min(hi, step.params["h_freq"])
        last = step.inputs.get("signal", "").split(".", 1)[0]
    if requested is None:
        if psi:
            requested = [max(1, lo), min(45, hi)]
        else:
            requested = [20, min(45, hi)] if signal.modality == "EMG" else [8, 13]
    pair = _interval(requested)
    if not (0 < pair[0] and lo <= pair[0] < pair[1] <= hi):
        raise ValueError(f"目标频段必须为正且位于预处理通带 {lo:g}–{hi:g} Hz 内")
    return pair


def _bins(band, sfreq, length):
    return math.floor(band[1] * length / sfreq) - math.ceil(band[0] * length / sfreq) + 1


def _cluster(b, signal, last, p):
    if not signal.events:
        raise ValueError("簇置换需要带标签的事件")
    ep = {k: p.pop(k) for k in ("label_map", "baseline", "reject_uv") if k in p}
    ep["tmin"], ep["tmax"] = _interval([p.pop("tmin", 0.0), p.pop("tmax", 0.5)])
    _check(b, "epoch.events", ep)
    start, stop = (round(ep[k] * signal.sfreq) for k in ("tmin", "tmax"))
    if start >= stop:
        raise ValueError("事件窗不足一个采样点")
    if ep.get("reject_uv") and signal.units != "uV":
        raise ValueError("reject_uv 要求以 uV 存储的信号")
    mapping = {str(k): str(v) for k, v in ep.get("label_map", {}).items()}
    labels = Counter()
    for event in signal.events:
        center = round(event.onset * signal.sfreq)
        if center + start >= 0 and center + stop <= signal.n_samples:
            labels[mapping.get(str(event.label), str(event.label))] += 1
    if len(labels) != 2 or min(labels.values()) < 2 or any(not label.strip() for label in labels):
        raise ValueError("簇置换需要两组非空标签，每组至少两个完整事件窗")
    if "baseline" in ep:
        start, end = _interval(ep["baseline"])
        if start < ep["tmin"] or end > ep["tmax"]:
            raise ValueError("基线区间必须包含在事件窗中")
    metric = p.pop("metric", "rms")
    _check(b, "stats.cluster_permutation", p)
    for pair in p.get("adjacency", []):
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] == pair[1]
                or any(type(i) is not int or not 0 <= i < len(signal.ch_names) for i in pair)):
            raise ValueError("邻接表必须由有效且不同的零基通道索引对组成")
    if "threshold" not in p:
        b.warnings.append("簇置换默认以观察组差的标准差为阈值，结果仅供探索。正式推断请预先指定 threshold。")
    if not p.get("adjacency"):
        b.warnings.append("簇置换按通道排列顺序构成一维邻接链，请核对通道布置。")
    segments = _add(b, "epoch.events", {"signal": b.ref(last, "signal")}, ep, "提取带标签事件试次")
    features = _add(b, "feature.event_channel_summary", {"epochs": b.ref(segments, "epochs")},
                    {"metric": metric}, "按通道提取同一指标，保留事件标签")
    return _add(b, "stats.cluster_permutation", {"features": b.ref(features, "features")},
                p, ROUTES["cluster_permutation"]["description"])


def _causal(b, signal, name, p, last, n):
    cap = ROUTES[name]["capability"]
    if cap in (_DIRECTED, _DISCOVERY):
        if "method" in p:
            raise ValueError(f"{name} 已指定方法，请移除重复的 method 参数")
        p["method"] = name
    channels = p.setdefault("channels", list(signal.ch_names))
    _check(b, cap, p)
    if (len(channels) < 2 or any(not isinstance(c, str) or c not in signal.ch_names for c in channels)
            or len(channels) != len(set(channels))):
        raise ValueError("channels 至少需要两个不同且存在的通道名")
    if name == "psi":
        if "maxlag" in p:
            raise ValueError("PSI 不接受 maxlag")
        band = p["freq_band"] = _band(b, signal, last, p.get("freq_band"), psi=True)
        if _bins(band, signal.sfreq, min(n, 256)) < 3:
            raise ValueError("PSI 目标频段须覆盖至少三个 Welch 频点，请拓宽频段或延长窗口")
    elif cap == _DIRECTED:
        lag = p.get("maxlag", 5)
        if "freq_band" in p:
            raise ValueError(f"{name} 使用固定频率网格，不接受 freq_band")
        if n < 4 * lag or n - lag <= len(channels) * lag:
            raise ValueError("VAR 窗长不足，请增大 window_s 或减少通道数或 maxlag")
    elif cap == _DISCOVERY:
        if name == "dynotears" and "alpha" in p:
            raise ValueError("DYNOTEARS 近似不接受 alpha")
        if signal.n_samples // n * n < 5 * p.get("maxlag", 3):
            raise ValueError("完整窗总长度不足，请降低 maxlag")
    elif n < p.get("history", 1) + 3:
        raise ValueError("转移熵窗长不足，请增加 window_s")


def _trial_correlation(b, signal, last, params):
    from ...planner import _epoch_events

    if params.pop("independent_trials", None) is not True:
        raise ValueError("试次相关须核对独立性并声明 independent_trials=true。跨被试分析请使用 biosig stats")
    if "method" not in params:
        raise ValueError("试次相关须指定 method 为 pearson 或 spearman")
    _check(b, "stats.correlation", params)
    suffixes = ("mean", "std", "rms", "skew", "kurtosis", "peak_to_peak",
                "zero_crossing_rate", "line_length")
    choices = {f"{ch}_{suffix}" for ch in signal.ch_names for suffix in suffixes}
    if params["x"] == params["y"] or not {params["x"], params["y"]} <= choices:
        raise ValueError("请指定两列不同的事件时域特征，如 C3_rms 和 C4_rms")
    if len(signal.events) < 3:
        raise ValueError("试次相关至少需要三个有效事件")
    epoch = _epoch_events(b, signal, last)
    if not epoch:
        raise ValueError("无法构建试次相关所需的事件分段")
    spec = b._by_id[epoch].params
    width = round(spec["tmax"] * signal.sfreq) - round(spec["tmin"] * signal.sfreq)
    starts = sorted(round(e.onset * signal.sfreq) + round(spec["tmin"] * signal.sfreq)
                    for e in signal.events)
    valid = [i for i in starts if i >= 0 and i + width <= signal.n_samples]
    if width < 3 or len(valid) < 3 or any(y - x < width for x, y in zip(valid, valid[1:])):
        raise ValueError("至少需要三个互不重叠、位于信号范围内的完整事件窗")
    features = _add(b, "feature.time_domain", {"epochs": b.ref(epoch, "epochs")},
                    {"include_hjorth": False, "include_entropy": False}, "提取事件时域特征")
    return _add(b, "stats.correlation", {"features": b.ref(features, "features")}, params,
                "仅对当前记录内指定的两个试次特征计算相关")


def build(b, signal, last, name, params):
    """Append only the prerequisites and terminal requested for one signal."""
    if name not in ROUTES or signal.modality not in ROUTES[name]["modalities"]:
        raise ValueError(f"{signal.modality} 不支持方法 {name}")
    if not isinstance(params, dict) or not last:
        raise ValueError("需要参数字典和有效预处理步骤")
    if len(set(signal.ch_names)) != len(signal.ch_names):
        raise ValueError("分析前需消除重复通道名")
    p = dict(params)
    cap = ROUTES[name]["capability"]
    reason = ROUTES[name]["description"]
    key = f"{signal.signal_id}.{name}"
    if name == "trial_correlation":
        b.output(key, _trial_correlation(b, signal, last, p), "stats")
        return
    if name == "cluster_permutation":
        b.output(key, _cluster(b, signal, last, p), "stats")
        return

    window = _number(p.pop("window_s", 2.0))
    n = round(window * signal.sfreq)
    if n < 2 or n > signal.n_samples:
        raise ValueError("window_s 必须能生成至少一个完整窗，每窗至少两个采样点")
    connection = name in {"imag_coherence", "graph_metrics", "connectivity_test"}
    if connection:
        if len(signal.ch_names) < (3 if name == "graph_metrics" else 2):
            raise ValueError(reason)
        method = "imag_coherence" if name == "imag_coherence" else p.pop("method", "wpli")
        band = _band(b, signal, last, p.pop("band", None))
        observed = "feature.surrogate_observed" if name == "connectivity_test" else "feature.connectivity"
        config = {"method": method, "band": band}
        _check(b, observed, config)
        if name == "imag_coherence" and p:
            raise ValueError("imag_coherence 仅支持 band 和 window_s 参数")
        if name == "graph_metrics" and "threshold" in p and "density" in p:
            raise ValueError("图指标的 threshold 和 density 互斥")
        if method == "coherence":
            pooled = name == "connectivity_test"
            length = signal.n_samples // n * n if pooled else n
            segment = 256 if pooled else 512
            if length < segment * 1.5 or _bins(band, signal.sfreq, segment) < 1:
                raise ValueError("相干估计须有至少两个 Welch 段且频带内有频点，请核对采样率、窗长和频段")
        else:
            last = _add(b, "filter.bandpass", {"signal": b.ref(last, "signal")},
                        {"l_freq": band[0], "h_freq": band[1], "order": 4}, "相位连接前按目标频段滤波")
    else:
        _causal(b, signal, name, p, last, n)
        b.warnings.append(f"{name} — {reason} 有向依赖不能证明因果关系。")

    segments = _add(b, "epoch.fixed", {"signal": b.ref(last, "signal")},
                    {"window_s": window, "overlap": 0.0}, "固定连续无重叠窗")
    epochs = {"epochs": b.ref(segments, "epochs")}
    if not connection:
        b.output(key, _add(b, cap, epochs, p, reason), "causal")
        return
    matrix = _add(b, observed, epochs, config, "按指定方法计算观察连接")
    if name == "imag_coherence":
        b.warnings.append(reason)
        b.output(key, matrix, "connectivity")
        return
    inputs = {"connectivity": b.ref(matrix, "connectivity")}
    if name == "connectivity_test":
        inputs.update(epochs)
        p.update(config)
        b.warnings.append(reason)
    elif method == "imag_coherence":
        b.warnings.append(ROUTES["imag_coherence"]["description"])
    final = _add(b, cap, inputs, p, reason)
    b.output(key, final, "features" if name == "graph_metrics" else "connectivity")
