"""Map a run's real, successful plan steps to the compact flow-figure model.

This module deliberately contains no drawing code.  ``build_flow_spec`` returns
``(header, lanes)`` for ``biosig.flow_figure.draw_flow``; only steps that are in
the plan and reported as executed are included.
"""

from __future__ import annotations

from typing import Any

SHORT_NAMES = {
    "qc.signal_quality": "质量检查",
    "filter.bandpass": "带通滤波",
    "filter.notch": "工频陷波",
    "preprocess.reference": "重参考",
    "artifact.ica": "ICA去伪迹",
    "epoch.events": "事件分段",
    "epoch.fixed": "固定分段",
    "tf.welch": "Welch谱",
    "feature.spectral": "频域特征",
    "feature.time_domain": "时域特征",
    "feature.hrv": "HRV指标",
    "feature.emg_fatigue": "疲劳特征",
    "feature.emg_mvc": "MVC归一",
    "feature.emg_onset": "起始检测",
    "feature.ecg_delineation": "ECG分割",
    "feature.ecg_morphology": "形态特征",
    "feature.connectivity": "连接特征",
    "feature.directed_connectivity": "有向连接",
    "feature.graph_metrics": "图论指标",
    "feature.microstates": "微状态",
    "feature.fooof": "FOOOF",
    "feature.erp": "ERP成分",
    "feature.erp_components": "ERP成分",
    "feature.merge": "特征合并",
    "artifact.asr": "ASR去伪迹",
    "artifact.iclabel": "ICA标签",
    "artifact.regression": "回归去伪",
    "epoch.baseline": "基线校正",
    "epoch.reject": "试次拒绝",
    "preprocess.bad_channels": "坏道处理",
    "preprocess.csd": "CSD",
    "preprocess.detrend": "去趋势",
    "preprocess.resample": "重采样",
    "preprocess.rest": "静息段",
    "preprocess.scale": "缩放",
    "reduce.pca": "PCA降维",
    "reduce.lda": "LDA降维",
    "causal.granger": "因果分析",
    "causal.discovery": "因果发现",
    "causal.transfer_entropy": "传递熵",
    "source.locate": "源定位",
    "sleep.stage": "睡眠分期",
    "seizure.detect": "癫痫检测",
    "fusion.multimodal": "多模态融合",
    "explain.attribution": "模型归因",
    "ml.spatial_eval": "空间评估",
    "ml.external_validate": "外部验证",
    "ecg.delineate": "R峰检测",
    "ecg.rpeak": "R峰检测",
    "stats.describe": "描述统计",
    "stats.correlation": "相关分析",
    "stats.trend": "趋势检验",
    "stats.permutation_test": "置换检验",
    "stats.connectivity_test": "连接检验",
    "stats.cluster_permutation": "聚类检验",
    "stats.inference": "统计检验",
    "stats.permutation": "置换检验",
    "ml.train_eval": "模型评估",
    "ml.external_validate": "外部验证",
    "dl.train_eval": "模型评估",
    "dl.augment": "数据增强",
    "dl.domain_adapt": "域适应",
    "dl.self_supervised": "自监督",
    "dl.cnn": "CNN",
    "tf.cwt": "CWT时频",
    "tf.ersp": "ERSP",
    "tf.hilbert": "包络分析",
    "tf.stft": "STFT",
    "ecg.aami_eval": "AAMI评价",
}

def _short(capability: str) -> str:
    name = SHORT_NAMES.get(capability)
    if name:
        return name
    tail = capability.rsplit(".", 1)[-1].replace("_", "")
    return (tail or capability)[:6]


def _is_auxiliary(capability: str) -> bool:
    return capability.startswith(("viz.", "report.", "bundle."))


def _fmt_number(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def _params(capability: str, params: dict[str, Any]) -> str:
    p = params if isinstance(params, dict) else {}
    if capability in {"filter.bandpass", "filter.bandstop"}:
        lo, hi = _fmt_number(p.get("l_freq")), _fmt_number(p.get("h_freq"))
        return f"{lo}–{hi} Hz" if lo and hi else ""
    if capability == "filter.notch":
        return f"{_fmt_number(p.get('freq'))} Hz" if p.get("freq") is not None else ""
    if capability == "preprocess.reference":
        method = str(p.get("method", ""))
        return {"average": "平均参考", "median": "中位参考"}.get(method, method)
    if capability == "artifact.ica":
        threshold = p.get("remove_kurtosis")
        return f"峰度阈值 {_fmt_number(threshold)}" if threshold is not None else ""
    if capability in {"epoch.events", "epoch.fixed"}:
        lo, hi = _fmt_number(p.get("tmin")), _fmt_number(p.get("tmax"))
        if lo and hi:
            return f"{lo}–{hi} s"
        return f"{_fmt_number(p.get('duration'))} s" if p.get("duration") is not None else ""
    if capability == "tf.welch" and p.get("nperseg") is not None:
        return f"窗长 {_fmt_number(p['nperseg'])} 点"
    if capability in {"ml.train_eval", "dl.train_eval"}:
        bits = []
        if p.get("model"):
            bits.append(str(p["model"]))
        if p.get("cv"):
            bits.append(f"{_fmt_number(p['cv'])}折")
        return " · ".join(bits)
    return ""


def _step_records(rc, ctx=None) -> list[dict[str, Any]]:
    plan = rc.plan if isinstance(rc.plan, dict) else {}
    plan_steps = [step for step in (plan.get("steps") or []) if isinstance(step, dict)]
    executed = set(getattr(rc, "executed", set()) or set())

    # New runs record exact successful step IDs.  Old RunContexts have no such
    # key and retain the capability-level fallback for compatibility.
    explicit_ids = None
    if ctx is not None and "executed_step_ids" in (ctx.metadata or {}):
        explicit_ids = {str(x) for x in ((ctx.metadata or {}).get("executed_step_ids") or [])}

    if explicit_ids is not None:
        selected = [
            step for step in plan_steps
            if str(step.get("step_id", "")) in explicit_ids
            and not _is_auxiliary(str(step.get("capability", "")))
        ]
    else:
        selected = [
            step for step in plan_steps
            if str(step.get("capability", "")) in executed
            and not _is_auxiliary(str(step.get("capability", "")))
        ]
    return selected


def _source_roots(rc, steps: list[dict[str, Any]]) -> dict[str, set[str]]:
    roots: dict[str, set[str]] = {}
    for step in steps:
        found: set[str] = set()
        for value in (step.get("inputs") or {}).values():
            text = str(value)
            if text.startswith("source:"):
                found.add(text.split(":", 1)[1])
            else:
                parent = text.split(".", 1)[0]
                found.update(roots.get(parent, set()))
        roots[str(step.get("step_id", ""))] = found
    return roots


def _modality_map(ctx) -> dict[str, str]:
    return {
        str(item.get("signal_id")): str(item.get("modality", "")).upper()
        for item in (ctx.metadata.get("signals") or [])
        if isinstance(item, dict) and item.get("signal_id")
    }


def _header(rc) -> str:
    modality = rc.modality if rc.modality != "UNKNOWN" else "信号"
    units = f"  ·  {rc.units}" if getattr(rc, "units", "") else ""
    return f"{modality}  ·  {rc.channels} 通道  ·  {rc.sfreq:g} Hz  ·  {rc.events} 事件{units}"


def _input_node(rc, modality: str | None = None) -> tuple[str, str]:
    modality = modality or (rc.modality if rc.modality != "UNKNOWN" else "输入")
    return (modality, "")


def _dedupe(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep plan order; merge repeated multi-signal steps into one node."""
    result: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for step in records:
        capability = str(step.get("capability", ""))
        if capability not in seen:
            seen[capability] = len(result)
            result.append(dict(step))
            continue
        index = seen[capability]
        previous = _params(capability, result[index].get("params") or {})
        current = _params(capability, step.get("params") or {})
        if current and current != previous:
            result[index]["params"] = dict(result[index].get("params") or {})
            result[index]["_merged_params"] = f"{current} / 多组" if not previous else f"{previous} / 多组"
    return result


def _node(step: dict[str, Any]) -> tuple[str, str]:
    capability = str(step.get("capability", ""))
    params = step.get("_merged_params") or _params(capability, step.get("params") or {})
    return (_short(capability), params)


def build_flow_spec(ctx, rc):
    """Return ``(header, lanes)`` for draw_flow from actual executed steps."""
    raw_records = _step_records(rc, ctx)
    header = _header(rc)
    if not raw_records:
        return header, [("", [_input_node(rc)])]

    roots = _source_roots(rc, raw_records)
    module_of = _modality_map(ctx)
    step_modality: list[str] = []
    for step in raw_records:
        source_ids = roots.get(str(step.get("step_id", "")), set())
        modalities = {module_of.get(sid, "") for sid in source_ids}
        modalities.discard("")
        step_modality.append(next(iter(modalities)) if len(modalities) == 1 else "")

    split = (
        not rc.paired
        and bool(step_modality)
        and all(step_modality)
        and len(set(step_modality)) > 1
    )
    if not split:
        records = _dedupe(raw_records)
        nodes = [_input_node(rc)] + [_node(step) for step in records]
        if rc.paired:
            nodes.append(("配对汇总" if rc.paired_status == "complete" else "配对检查",
                          {"complete": "完整", "partial": "部分", "incomplete": "未完成"}.get(rc.paired_status, rc.paired_status or "未完成")))
        return header, [("", nodes)]

    lanes: list[tuple[str, list[tuple[str, str]]]] = []
    ordered_modalities: list[str] = []
    for modality in step_modality:
        if modality not in ordered_modalities:
            ordered_modalities.append(modality)
    for modality in ordered_modalities:
        lane_steps = _dedupe(
            [step for step, mod in zip(raw_records, step_modality) if mod == modality]
        )
        nodes = [_input_node(rc, modality)] + [_node(step) for step in lane_steps]
        lanes.append((modality, nodes))
    return header, lanes


def method_steps(rc, ctx=None) -> list[str]:
    """Short successful step names, in the same order used by the flow figure."""
    names = [_short(str(step.get("capability", ""))) for step in _dedupe(_step_records(rc, ctx))]
    if rc.paired:
        names.append("配对汇总" if rc.paired_status == "complete" else "配对检查")
    return names
