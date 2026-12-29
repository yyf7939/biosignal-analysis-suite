"""Explicit learning routes. No fitting or model loading during planning."""

from math import isfinite

from ...contracts import validate_params

_ELECTRICAL = ("EEG", "EMG", "ECG")


def _route(capability, aliases, description, *, phase="normal", modalities=_ELECTRICAL):
    return {"aliases": aliases, "modalities": list(modalities), "capability": capability,
            "description": description, "phase": phase}


ROUTES = {
    "fbcsp": _route("ml.spatial_eval", ["FBCSP", "滤波器组共空间模式", "filter bank csp"],
                    "多通道 EEG 二分类事件，折内拟合分频带 CSP，须授权训练", modalities=["EEG"]),
    "riemannian": _route("ml.spatial_eval", ["Riemann", "黎曼分类", "黎曼几何", "黎曼切空间"],
                         "多通道 EEG 分类事件，折内拟合协方差切空间，须授权训练", modalities=["EEG"]),
    "augment": _route("dl.augment", ["数据增强", "data augmentation", "dl.augment"],
                      "输出独立的增强分段，不自动参与训练"),
    "self_supervised": _route("dl.self_supervised", ["自监督表征", "自监督学习", "self-supervised", "dl.self_supervised"],
                              "至少三个分段，显式授权拟合掩码 PCA 表征"),
    "domain_adapt": _route("dl.domain_adapt", ["域适应", "CORAL", "domain adaptation", "dl.domain_adapt"],
                            "指定同模态 source、target 信号并授权拟合 CORAL", phase="global"),
    "multimodal": _route("fusion.multimodal", ["多模态融合", "multimodal fusion", "fusion.multimodal"],
                          "指定已同步的多模态信号，特征拼接或授权训练后概率融合", phase="global"),
    "external_validate": _route("ml.external_validate", ["外部验证", "external validation", "ml.external_validate"],
                                "独立有标签事件、特征列、类别及 --trust-model 授权的分类模型"),
}


def register(registry):
    from .external import ExternalInput

    if not registry.has(ExternalInput.spec.name):
        registry.register(ExternalInput)


def _step(b, capability, inputs, params, reason):
    effective = {**params, **b.current_effects.params.get(capability, {})}
    errors = validate_params(b.registry.spec(capability).params_schema, effective)
    if errors:
        raise ValueError(f"{capability} 参数错误 " + ", ".join(errors))
    if any(isinstance(x, float) and not isfinite(x) for x in effective.values()):
        raise ValueError(f"{capability} 参数含非有限值")
    if any(effective.get(key) != params[key] for key in ("mode", "method", "task", "synchronized",
                                                        "signal_ids", "classes", "feature_names")
           if key in params):
        raise ValueError(f"{capability} 规则与显式选择冲突")
    if capability == "ml.train_eval" and effective.get("cohort"):
        raise ValueError("决策融合要求各模态按事件独立训练，不可切换为队列聚合")
    step = b.add(capability, inputs, params, reason=reason)
    if not step:
        raise ValueError(f"{capability} 被规则禁止")
    return step


def _epochs(b, signal, last, epoch, window=None, *, classified=False, binary=False):
    from ...planner import _epoch_events, _epoch_fixed

    if not last or signal.modality not in _ELECTRICAL:
        raise ValueError("缺少有效的预处理信号")
    if epoch == "events":
        if window is not None:
            raise ValueError("事件分段请用 metadata.epoch 配置时间区间")
        if not signal.events:
            raise ValueError(f"{signal.signal_id} 缺少事件")
        config = b.request.metadata.get("epoch", {})
        if not isinstance(config, dict) or not isinstance(config.get("label_map", {}), dict):
            raise ValueError("metadata.epoch 和 label_map 必须是参数对象")
        label_map = config.get("label_map", {})
        labels = {str(label_map.get(str(e.label), e.label)).strip() for e in signal.events}
        if classified and ("" in labels or len(labels) < 2 or binary and len(labels) != 2):
            raise ValueError("分类需至少两类有效事件标签，FBCSP 仅支持两类")
        step = _epoch_events(b, signal, last)
    elif epoch == "fixed":
        window = 2.0 if window is None else window
        if type(window) not in (int, float) or not isfinite(window) or window < 0.05:
            raise ValueError("window_s 须为至少 0.05 的有限数值")
        if not 2 <= round(window * signal.sfreq) <= signal.n_samples:
            raise ValueError(f"{signal.signal_id} 不足一个有效窗")
        step = _epoch_fixed(b, signal, last, window_s=window)
    else:
        raise ValueError("epoch 只支持 events 或 fixed")
    if not step:
        raise ValueError(f"{signal.signal_id} 分段被规则禁止")
    return step


def _features(b, epochs):
    return _step(b, "feature.time_domain", {"epochs": b.ref(epochs, "epochs")},
                 {"include_hjorth": True, "include_entropy": True}, "按分段提取时域和复杂度特征")


def _global(b, signals, last, name, params):
    route = ROUTES[name]
    domain = name == "domain_adapt"
    if domain:
        ids = [params.pop("source", None), params.pop("target", None)]
    else:
        ids = params.pop("signal_ids", None)
        if params.get("synchronized") is not True:
            raise ValueError("多模态融合必须先完成时间同步并设置 synchronized=true")
        params.setdefault("mode", "features")
        if params["mode"] not in ("features", "late"):
            raise ValueError("融合模式只支持 features 或 late")
    if (not isinstance(ids, list) or len(ids) < 2
            or any(not isinstance(i, str) or i not in signals or not last.get(i) for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError(f"{name} 要求至少两个不同且已预处理的有效信号 ID")
    modalities = {signals[i].modality for i in ids}
    if domain:
        first, second = (signals[i] for i in ids)
        if len(modalities) != 1 or first.ch_names != second.ch_names or first.units != second.units:
            raise ValueError("CORAL 要求同模态、同单位、相同通道及顺序")
    elif len(modalities) < 2:
        raise ValueError("多模态融合至少需要两种不同模态")
    else:
        params["signal_ids"] = ids
    late = not domain and params["mode"] == "late"
    if late:
        reference = [(e.onset, e.label) for e in signals[ids[0]].events]
        if any([(e.onset, e.label) for e in signals[i].events] != reference for i in ids[1:]):
            raise ValueError("决策融合要求各模态事件时间、顺序和标签已对齐")
    cv = params.pop("cv", 5) if late else None
    window = params.pop("window_s", None)
    inputs = {}
    for index, key in enumerate(ids):
        epochs = _epochs(b, signals[key], last[key], "events" if late else "fixed", window,
                         classified=late)
        features = _features(b, epochs)
        ref = b.ref(features, "features")
        inputs[("source", "target")[index] if domain else f"features_{index}"] = ref
        if late:
            model = _step(b, "ml.train_eval", {"features": ref},
                          {"mode": "single", "task": "classification", "model": "logreg",
                           "cv": cv, "scale": True, "random_state": b.request.seed},
                          "各模态独立训练并计算折外概率，供决策融合")
            inputs[f"model_{index}"] = b.ref(model, "model")
    step = _step(b, route["capability"], inputs, params, route["description"])
    b.output(name, step, "features" if domain else "fused")


def build(b, signal, last, name, params):
    if name not in ROUTES:
        raise ValueError(f"未注册的学习方法 {name}")
    route = ROUTES[name]
    params = dict(params)
    if name in {"fbcsp", "riemannian", "self_supervised", "domain_adapt"} or (
            name == "multimodal" and params.get("mode") == "late"):
        if params.pop("allow_training", None) is not True:
            raise ValueError(f"{name} 会拟合数据，须在方法参数中明确设置 allow_training=true")
    if route["phase"] == "global":
        return _global(b, signal, last, name, params)
    if signal.modality not in route["modalities"]:
        raise ValueError(f"{name} 不支持当前模态")
    if name in {"fbcsp", "riemannian"}:
        if signal.n_channels < 2 or (name == "fbcsp" and signal.sfreq <= 16):
            raise ValueError("空间分类需至少 2 通道，FBCSP 采样率须高于 16 Hz")
        if "method" in params or (name == "riemannian" and "n_components" in params):
            raise ValueError("空间分类由方法名确定，n_components 仅适用于 FBCSP")
        params["method"] = name
        epochs = _epochs(b, signal, last, "events", classified=True, binary=name == "fbcsp")
        cfg = b._by_id[epochs].params
        n_times = round(cfg["tmax"] * signal.sfreq) - round(cfg["tmin"] * signal.sfreq)
        if n_times < (28 if name == "fbcsp" else 2):
            raise ValueError("事件窗过短，FBCSP 双向滤波至少需要 28 点，黎曼协方差至少需要 2 点")
        inputs, port = {"epochs": b.ref(epochs, "epochs")}, "model"
    elif name == "external_validate":
        from .external import validate_declaration

        validate_declaration(b.request, params)
        features = _features(b, _epochs(b, signal, last, "events"))
        adapted = _step(b, "ml.external_input", {"features": b.ref(features, "features")},
                        params, "检查特征顺序和独立模型授权")
        inputs = {key: b.ref(adapted, key) for key in ("features", "model")}
        params, port = {}, "model"
    else:
        epoch = params.pop("epoch", "fixed")
        window = params.pop("window_s", None)
        if name == "augment" and not any(k in params for k in ("shift", "noise", "scale", "channel_dropout")):
            params["shift"] = 1
        epochs = _epochs(b, signal, last, epoch, window)
        inputs = {"epochs": b.ref(epochs, "epochs")}
        port = "epochs" if name == "augment" else "features"
    step = _step(b, route["capability"], inputs, params, route["description"])
    b.output(f"{signal.signal_id}.{name}", step, port)
