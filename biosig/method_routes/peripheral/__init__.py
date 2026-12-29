"""Explicit EMG and ECG endpoints. No signal processing at catalogue time."""
from __future__ import annotations

import math

from ...contracts import validate_params


ROUTES = {
    "mvc": {
        "aliases": ["MVC 归一化", "MVC归一化", "最大随意收缩归一化", "最大自主收缩归一化",
                    "MVC normalization", "feature.emg_mvc"],
        "modalities": ["EMG"], "capability": "feature.emg_mvc",
        "description": "显式提供同一微伏参考值 mvc_uv，输出各通道有符号 %MVC 波形",
    },
    "hd_emg": {
        "aliases": ["高密度肌电分解", "高密度表面肌电分解", "运动单位分解",
                    "HD-EMG", "HD EMG", "HDEMG", "feature.hd_emg"],
        "modalities": ["EMG"], "capability": "feature.hd_emg",
        "description": "至少三通道，FastICA 加尖峰检测，估计运动单位数量和放电率",
    },
    "nonlinear_hrv": {
        "aliases": ["非线性心率变异性", "非线性HRV", "非线性 HRV", "HRV非线性",
                    "HRV 非线性", "nonlinear HRV", "non-linear HRV", "HRV Poincare",
                    "HRV Poincaré", "庞加莱指标", "SD1/SD2"],
        "modalities": ["ECG"], "capability": "feature.hrv",
        "description": "在时频 HRV 基础上输出 Poincaré SD1、SD2 和比值，至少五个有效 RR 间期",
    },
    "aami": {
        "aliases": ["逐搏分类评估", "逐搏分类评价", "AAMI 评价", "AAMI评估", "AAMI 评估",
                    "AAMI EC57", "EC57", "ecg.aami_eval"],
        "modalities": ["ECG"], "capability": "ecg.aami_eval",
        "description": "要求每条 ECG 的 metadata.aami 提供已对齐的 R 峰、参考与预测标签",
    },
}


def register(registry):
    from .beats import AAMIInput

    if not registry.has(AAMIInput.spec.name):
        registry.register(AAMIInput)


def _validate(b, capability, params):
    errors = validate_params(b.registry.spec(capability).params_schema, params)
    if errors:
        raise ValueError(f"{capability} " + "，".join(errors))
    if any(isinstance(v, float) and not math.isfinite(v) for v in params.values()):
        raise ValueError(f"{capability} 参数需要有限数值")


def _add(b, capability, inputs, params, reason):
    _validate(b, capability, params)
    step = b.add(capability, inputs, params, reason=reason)
    if not step or b._by_id[step].params != params:
        raise ValueError(f"规则禁止或改变了已选专项步骤 {capability}")
    return step


def _hrv_params(params):
    if params.get("basic") or params.get("heart_only"):
        raise ValueError("非线性 HRV 与 basic 或 heart_only 模式冲突")
    config = {"basic": False, "heart_only": False, "r_detector": "adaptive_qrs",
              "fs_interp": 4.0, "lf": [0.04, 0.15], "hf": [0.15, 0.4],
              "remove_ectopic": True, **params}
    for band in ("lf", "hf"):
        freqs = config[band]
        if (len(freqs) != 2 or any(type(v) not in (float, int) or not math.isfinite(v) for v in freqs)
                or not 0 < freqs[0] < freqs[1] <= config["fs_interp"] / 2):
            raise ValueError(f"{band} 需要两个递增正频率，上限不得超过插值采样率一半")
    if config["lf"][1] > config["hf"][0]:
        raise ValueError("lf 和 hf 需从低到高排列，不能重叠")
    if params.get("rr_min_ms", 300) >= params.get("rr_max_ms", 2000):
        raise ValueError("rr_min_ms 必须小于 rr_max_ms")
    if not config["remove_ectopic"] and params.get("correction", "none") != "none":
        raise ValueError("关闭异位搏处理后无法指定校正算法")
    if ({"rr_min_ms", "rr_max_ms"} & params.keys()
            and (not config["remove_ectopic"] or params.get("correction", "kubios") != "kubios")):
        raise ValueError("仅 kubios 校正使用 RR 上下限")
    return config


def build(b, signal, last, name, params):
    route = ROUTES[name]
    if signal.modality not in route["modalities"] or not last:
        raise ValueError(f"{name} 缺少预处理后的 {route['modalities']} 信号")
    cap = route["capability"]
    _validate(b, cap, params)
    inputs = {"signal": b.ref(last, "signal")}
    port = "features"
    if name == "mvc":
        port = "signal"
        if signal.units in ("V", "mV"):
            step = _add(b, "preprocess.scale", inputs, {"to_unit": "uV"}, "MVC 参考值使用微伏")
            inputs = {"signal": b.ref(step, "signal")}
        elif signal.units not in ("uV", "µV", "μV"):
            raise ValueError("MVC 需要明确的 uV、mV 或 V 输入单位")
    elif name == "hd_emg":
        if signal.n_channels < 3:
            raise ValueError("HD-EMG 至少需要三个通道")
        if params.get("n_components", min(signal.n_channels, 8)) > min(signal.n_channels, signal.n_samples - 1):
            raise ValueError("HD-EMG 成分数超过可用通道或样本维度")
    elif name == "nonlinear_hrv":
        params = _hrv_params(params)
    elif name == "aami":
        from .beats import annotations

        if params.keys() - {"match_window_ms"}:
            raise ValueError("aami 只接受 match_window_ms，标注放入每条 ECG 的 metadata.aami")
        if annotations(b.request, signal, params) is None:
            if ("aami" in b.request.metadata.get("signal_methods", {})
                    or any(isinstance(r.metadata, dict) and "aami" in r.metadata for r in b.request.signals)):
                raise ValueError("缺少所选 ECG 的 metadata.aami，不能使用其他记录的标签")
            # Preserve the existing incomplete report for unannotated free-text requests.
            b.warnings.append(f"{signal.signal_id} 缺少 metadata.aami，无法评价逐搏分类")
            return
        step = _add(b, "feature.aami_input", inputs, params, "核对该条 ECG 的逐搏标注与配对时间")
        inputs = {"features": b.ref(step, "features")}
        port = "aami"
    key = _add(b, cap, inputs, params, route["description"])
    b.output(f"{signal.signal_id}.{name}", key, port)
