"""Opt-in continuous transforms and scalp EEG preprocessing."""

from math import isfinite

from ...contracts import validate_params


def _route(capability, aliases, description, phase="pre"):
    return {
        "aliases": aliases,
        "modalities": ["EEG"] if phase == "pre" else ["EEG", "EMG", "ECG"],
        "capability": capability, "description": description, "phase": phase,
    }


ROUTES = {
    "bad_channels": _route("preprocess.bad_channels", ["坏道插值", "坏道修复", "bad channel interpolation"],
                           "头皮电极坏道检测和插值，至少 3 个定位好道"),
    "rest_reference": _route("preprocess.rest", ["REST参考", "REST 参考", "rest reference", "参考电极标准化"],
                             "至少 4 个已定位 EEG 通道，模板导联场近似"),
    "asr": _route("artifact.asr", ["ASR", "伪迹子空间重建", "artifact subspace reconstruction"],
                  "多通道 EEG，用开头连续片段校准去伪迹"),
    "iclabel": _route("artifact.iclabel", ["ICLabel", "ICA成分分类", "独立成分分类"],
                      "至少 3 个 EEG 通道，FastICA 成分启发式标记及剔除，需复核"),
    "csd": _route("preprocess.csd", ["CSD", "表面拉普拉斯", "surface laplacian", "电流源密度"],
                  "至少 4 个已定位 EEG 通道，邻域拉普拉斯近似"),
    "stft": _route("tf.stft", ["STFT", "短时傅里叶变换", "短时傅里叶", "short time fourier transform"],
                   "连续信号逐通道短时傅里叶功率", "normal"),
    "cwt": _route("tf.cwt", ["CWT", "连续小波变换", "连续小波", "continuous wavelet transform"],
                  "连续信号 Morlet 功率，需指定正频率列表 freqs", "normal"),
}


def _check_positions(signal, name, cfg):
    from ...capabilities.spatial_advanced import POSITIONS

    channels = signal.ch_names
    keys = [ch.upper().replace(" ", "") for ch in channels]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{name} 的电极名重复")
    known = {ch for ch, key in zip(channels, keys) if key in POSITIONS}
    if len(known) < 4:
        raise ValueError(f"{name} 至少需要 4 个有标准位置的电极")
    if name != "bad_channels":
        if len(known) != len(channels):
            raise ValueError(f"{name} 需要每个通道均有标准电极位置")
        return
    bad = cfg.get("bad_channels", [])
    if any(not isinstance(ch, str) or ch not in known for ch in bad):
        raise ValueError("坏道须与信号中的标准电极名称完全一致")
    if len(set(bad)) != len(bad) or len(known.difference(bad)) < 3:
        raise ValueError("手动坏道不可重复，必须保留至少 3 个有标准位置的好道")


def _check_signal(signal, name, cfg):
    if signal.modality not in ROUTES[name]["modalities"] or not isfinite(signal.sfreq):
        raise ValueError(f"{name} 不支持当前信号或采样率")
    if name in {"bad_channels", "rest_reference", "csd"}:
        _check_positions(signal, name, cfg)
    elif name == "asr":
        sf = signal.sfreq
        calibration = max(int(cfg.get("calibration_s", min(10, signal.duration_s)) * sf), int(2 * sf))
        if signal.n_channels < 2 or min(calibration, signal.n_samples // 2) < 8:
            raise ValueError("ASR 至少需要 2 通道和 8 个校准点")
        if int(cfg.get("window_s", 0.5) * sf) > signal.n_samples:
            raise ValueError("ASR 窗长超过信号长度")
    elif name == "iclabel":
        if signal.n_channels < 3 or signal.n_samples < 3:
            raise ValueError("ICLabel 至少需要 3 通道和 3 个采样点")
        if cfg.get("n_components", 2) > signal.n_channels:
            raise ValueError("ICLabel 成分数不能超过通道数")
    elif name == "stft":
        window = min(cfg.get("nperseg", 256), signal.n_samples)
        if window < 8 or cfg.get("noverlap", 0) >= window:
            raise ValueError("STFT 至少需要 8 个采样点，重叠点数须小于实际窗长")
    elif name == "cwt":
        freqs = cfg["freqs"]
        if not freqs or any(type(f) not in (int, float) or not 0 < f < signal.sfreq / 2 for f in freqs):
            raise ValueError("CWT freqs 须为非空正频率列表，且低于采样率一半")
        if any(left >= right for left, right in zip(freqs, freqs[1:])):
            raise ValueError("CWT freqs 须严格递增")


def build(b, signal, last, name, params):
    if name not in ROUTES or not last:
        raise ValueError(f"{name} 未注册或缺少上游信号")
    route = ROUTES[name]
    cap = route["capability"]
    cfg = {**params, **b.current_effects.params.get(cap, {})}
    errors = validate_params(b.registry.spec(cap).params_schema, cfg)
    if errors or any(isinstance(x, float) and not isfinite(x) for x in cfg.values()):
        raise ValueError(f"{name} 参数有误 " + (", ".join(errors) or "存在非有限值"))
    _check_signal(signal, name, cfg)
    step = b.add(cap, {"signal": b.ref(last, "signal")}, cfg, reason=route["description"])
    if not step:
        raise ValueError(f"{name} 被规则禁止")
    key = f"{signal.signal_id}.{name}"
    if route["phase"] == "pre":
        b.output(key, step, "signal")
        extra = {"bad_channels": "report", "iclabel": "labels"}.get(name)
        if extra:
            b.output(f"{key}.{extra}", step, extra)
        return step
    b.output(key, step, "tfr")
    return None
