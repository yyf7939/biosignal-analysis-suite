"""Explicit shared preprocessing, exploratory LDA and checklist routes."""

from collections import Counter
from math import isfinite

from ...contracts import validate_params


def _route(capability, aliases, description, phase="pre"):
    return {
        "capability": capability, "aliases": [capability, *aliases],
        "description": description, "phase": phase, "modalities": ["EEG", "EMG", "ECG"],
    }


ROUTES = {
    "detrend": _route("preprocess.detrend", ["去趋势", "detrending"], "逐通道去除线性或常数趋势。"),
    "bandstop": _route("filter.bandstop", ["带阻滤波", "带阻", "band stop", "band-stop"],
                       "指定 l_freq、h_freq 执行 Butterworth 带阻。"),
    "scale": _route("preprocess.scale", ["单位换算", "电压单位转换", "unit conversion"],
                    "指定 to_unit 换算 uV、mV 或 V，仅限 only 单独输出。"),
    "resample": _route("preprocess.resample", ["重采样", "resampling"],
                       "指定 target_sfreq 执行整赫兹多相重采样，仅限 only 单独输出。"),
    "lda": _route("reduce.lda", ["线性判别分析", "LDA降维", "linear discriminant analysis"],
                  "有标签事件的全样本探索性降维，需 exploratory=true，不得用于预测评估。", "normal"),
    "compliance": _route("report.compliance", ["报告合规检查", "合规清单", "合规检查", "report checklist"],
                         "汇总本次结果，按 COBIDAS、TRIPOD+AI 或两者列出报告缺项。", "global"),
}


def _params(b, cap, params):
    rules = b.current_effects.params.get(cap, {})
    if any(key in params and params[key] != value for key, value in rules.items()):
        raise ValueError(f"{cap} 规则与指定参数冲突")
    cfg = {**params, **rules}
    errors = validate_params(b.registry.spec(cap).params_schema, cfg)
    if errors or any(isinstance(v, float) and not isfinite(v) for v in cfg.values()):
        raise ValueError(f"{cap} 参数错误 " + ("，".join(errors) or "含非有限数值"))
    return cfg


def _step(b, cap, inputs, params, reason):
    step = b.add(cap, inputs, _params(b, cap, params), reason=reason)
    if not step:
        raise ValueError(f"{cap} 被规则禁止")
    return step


def _pre(b, signal, last, name, params):
    route = ROUTES[name]
    cap = route["capability"]
    cfg = _params(b, cap, params)
    if name in {"scale", "resample"}:
        # Later planners inspect the original Signal's units, rate and sample count.
        scope = b.selection or {}
        if not scope.get("only") or scope.get("extras") or set(b.signal_methods) != {name}:
            raise ValueError(f"{name} 需要 analysis_mode=only 且单独调用，避免后续步骤沿用原始单位或采样率")
    if name == "scale" and signal.units not in {"uV", "mV", "V"}:
        raise ValueError(f"无法换算信号单位 {signal.units!r}")
    if name == "resample":
        target = cfg["target_sfreq"]
        if not float(signal.sfreq).is_integer() or not float(target).is_integer():
            raise ValueError("当前重采样实现按整赫兹计算比例，原始和目标采样率均须为整数")
        if target >= 2 * signal.sfreq:
            raise ValueError("目标采样率必须低于原始采样率的两倍")
    if name == "bandstop" and not 0 < cfg["l_freq"] < cfg["h_freq"] <= 0.49 * signal.sfreq:
        raise ValueError("带阻频率须满足 0 < l_freq < h_freq ≤ 0.49 × 采样率")
    step = _step(b, cap, {"signal": b.ref(last, "signal")}, cfg, route["description"])
    b.output(f"{signal.signal_id}.{name}", step, "signal")
    return step


def _lda(b, signal, last, params):
    from ...planner import _epoch_events

    if params.pop("exploratory", None) is not True:
        raise ValueError("LDA 对全量带标签样本拟合，需显式指定 exploratory=true，仅供探索性降维")
    if not signal.events:
        raise ValueError("LDA 需要带标签的事件")
    cfg = _params(b, "reduce.lda", params)
    epochs = _epoch_events(b, signal, last)
    if not epochs:
        raise ValueError("LDA 需要事件分段")
    ep = b._by_id[epochs].params
    mapping = {str(k): str(v) for k, v in ep.get("label_map", {}).items()}
    start, stop = (round(ep[k] * signal.sfreq) for k in ("tmin", "tmax"))
    if stop - start < 3:
        raise ValueError("LDA 事件窗长度不足")
    counts = Counter(mapping.get(str(e.label), str(e.label)).strip() for e in signal.events
                     if 0 <= round(e.onset * signal.sfreq) + start
                     and round(e.onset * signal.sfreq) + stop <= signal.n_samples)
    if "" in counts or len(counts) < 2 or min(counts.values()) < 2:
        raise ValueError("LDA 至少需要两组非空事件标签，每组至少两个完整试次")
    if cfg.get("n_components", 1) > len(counts) - 1:
        raise ValueError("LDA 的 n_components 不得超过事件类别数减一")
    features = _step(b, "feature.time_domain", {"epochs": b.ref(epochs, "epochs")},
                     {"include_hjorth": False, "include_entropy": False}, "提取保留事件标签的时域特征")
    reason = ROUTES["lda"]["description"]
    step = _step(b, "reduce.lda", {"features": b.ref(features, "features")}, cfg, reason)
    b.output(f"{signal.signal_id}.lda", step, "features")
    b.warnings.append(reason)


def _compliance(b, params):
    # Include actual evidence ports only. Do not schedule extra analyses for missing evidence.
    kinds = {"quality", "stats", "model", "source", "aami", "attribution", "sleep", "seizure"}
    refs = {
        f"{step.step_id}_{port}": b.ref(step.step_id, port)
        for step in b.steps
        if step.capability != "ml.external_input"
        for port, spec in b.registry.spec(step.capability).output_ports.items()
        if spec.kind in kinds
    }
    if not refs:
        raise ValueError("未找到可供合规清单检查的结果端口")
    bundle = _step(b, "bundle.collect", refs, {"label": "compliance"}, "收集本次运行的报告证据")
    result = _step(b, "report.compliance", {"bundle": b.ref(bundle, "bundle")},
                   params, ROUTES["compliance"]["description"])
    b.output("compliance", result, "compliance")


def build(b, signal, last, name, params):
    if name not in ROUTES or not isinstance(params, dict):
        raise ValueError("未知公共方法或参数格式错误")
    if name == "compliance":
        return _compliance(b, params)
    if not last or signal.modality not in ROUTES[name]["modalities"]:
        raise ValueError(f"{name} 缺少有效的上游电生理信号")
    if name == "lda":
        return _lda(b, signal, last, dict(params))
    return _pre(b, signal, last, name, params)
