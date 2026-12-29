"""CW-fNIRS request boundaries and portable acquisition fingerprints."""
from __future__ import annotations

import math

from .contracts import checksum
from .selection import goal_parts, mentions

_TARGETS = {
    "sci": ("sci", "耦合指数", "探头接触", "头皮耦合"),
    "od": ("光密度", "od", "dod", "optical density"),
    "hb": ("血红蛋白", "hb", "mbll", "hemoglobin", "haemoglobin"),
    "hbo": ("hbo", "hbo2", "氧合血红蛋白"),
    "hbr": ("hbr", "hhb", "脱氧血红蛋白", "去氧血红蛋白"),
    "hbt": ("hbt", "总血红蛋白"),
    "stats": ("描述", "统计", "均值", "中位数", "statistics", "stats", "summary"),
}


def specialist_scope(advanced, requested):
    """Determine the necessary signal layer, including when a recipe changes."""
    from .fnirs_options import CLEAN
    if not advanced or set(requested) & {"hb", "hbo", "hbr", "hbt", "od"}:
        return None
    if set(advanced) == {"registration"} and not requested:
        return "quality"
    if "reconstruction" in advanced and set(advanced) <= {"registration", "reconstruction", *CLEAN}:
        return "od"
    return "prepare"


def optical_selection(request, only, exclusive, advanced=None):
    from .fnirs_options import METHODS
    positive, negative = goal_parts(request.goal)
    for hint in request.intent_hints:
        key = str(hint).lower()
        if key.startswith("fnirs.") and key != "fnirs.basic":
            key = key.split(".", 1)[1]
            if key in METHODS:
                continue
            if key not in _TARGETS and key not in {"quality", "qc"}:
                raise ValueError(f"未知 fNIRS 分析意图 {hint}")
        if exclusive or str(hint).lower().startswith("fnirs."):
            positive += " " + key
    if exclusive and (request.metadata.get("paired_analysis") or request.metadata.get("eeg_optional")):
        raise ValueError("fNIRS 条件比较请使用 fnirs.compare，不能套用 EEG 配对设置")
    def targets(text):
        return {k for k, terms in _TARGETS.items() if any(mentions(text, t) for t in terms)}

    excluded = targets(negative)
    requested = targets(positive) - excluded
    if advanced and "统计检验" in positive and "描述统计" not in positive:
        requested.discard("stats")
    if excluded & {"hb", "hbo", "hbr"}:
        excluded.update(("hb", "hbt"))
        requested -= {"hb", "hbo", "hbr", "hbt"}
    # A component-only goal requires the two-component inversion, not an extra HbT.
    if only and requested & {"hbo", "hbr"} and "hbt" not in requested:
        excluded.add("hbt")
    scope = "full"
    if only or "只到" in positive or "仅到" in positive:
        necessary = specialist_scope(advanced, requested)
        if necessary:
            scope = necessary
        elif requested & {"hb", "hbo", "hbr", "hbt"}:
            scope = "hb"
        elif "od" in requested:
            scope = "od"
        elif "stats" in requested:
            scope = "stats"
        elif "sci" in requested or any(mentions(positive, t) for t in
                                      ("质量", "质控", "坏道", "qc", "quality", "波形")):
            scope = "quality"
        elif not exclusive:
            scope = "quality"
        elif not any(mentions(positive, t) for t in ("基础", "basic", "常规")):
            raise ValueError("请明确 fNIRS 仅执行的目标，例如质控、SCI、ΔOD、Hb 或描述统计")
    if advanced and only and "sci" not in requested:
        excluded.add("sci")
    result = {"scope": scope, "requested": sorted(requested)}
    if excluded:
        result["exclude"] = sorted(excluded)
    if "滤波" in negative or "filter" in negative:
        result["bandpass"] = []
    if "去趋势" in negative or "detrend" in negative:
        result["detrend"] = False
    return result


def parameters(request, selection, signals):
    options = request.metadata.get("fnirs", {})
    if not isinstance(options, dict) or set(options) - {"bandpass", "detrend", "dpf"}:
        raise ValueError("metadata.fnirs 仅支持 bandpass、detrend、dpf")
    options = dict(options)
    band = request.metadata.get("bandpass", {}).get("FNIRS")
    if band is not None:
        if "bandpass" in options and options["bandpass"] != band:
            raise ValueError("fNIRS 带通参数冲突")
        options["bandpass"] = band

    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    if "dpf" in options and not positive(options["dpf"]):
        raise ValueError("fNIRS DPF 应为有限正数")
    if "detrend" in options and type(options["detrend"]) is not bool:
        raise ValueError("fNIRS detrend 应为布尔值")
    band = options.get("bandpass", [])
    if not isinstance(band, list) or (band and (
            len(band) != 2 or not all(map(positive, band))
            or not band[0] < band[1] < min(s.sfreq for s in signals) / 2)):
        raise ValueError("fNIRS bandpass 应为 [] 或满足 0 < 下限 < 上限 < 采样率/2 的数组")
    return {**options, **selection}


def preview_steps(signal, params):
    meta = signal.metadata["fnirs"]
    kind, scope = meta["kind"], params["scope"]
    excluded = set(params.get("exclude", []))
    layers = {"intensity": "光强", "od": "ΔOD", "hb": "血红蛋白", "unknown": "层级待核实"}
    rows = meta["channels"]
    steps = [f"{layers[kind]} ({signal.units}) · {signal.sfreq:g} Hz · {signal.n_channels} 通道",
             f"核验 {len(signal.events)} 个事件，屏蔽污染段，输出质量表与波形"]
    if kind == "unknown" or signal.units == "unknown":
        steps.append("请补充层级和单位，暂停定量计算")
    else:
        optical = kind in {"intensity", "od"} and "od" not in excluded
        derive = scope not in {"quality", "stats"}
        if optical and kind == "intensity" and (derive or "sci" not in excluded):
            steps.append("按每通道有效均值取 −log10 得到 ΔOD" + ("" if derive else "（仅供质控）"))
        if optical and "sci" not in excluded:
            steps.append("滤波前按双波长检查 SCI（0.7–1.5 Hz，连续 ≥10 秒）")
        if derive and (optical or (kind == "hb" and scope != "od")):
            auto = "自动（无处理史且有效段均 ≥200 秒）"
            band = params.get("bandpass", "0.01–0.2 Hz " + auto)
            trend = ("开启" if params["detrend"] else "关闭") if "detrend" in params else auto
            steps.append(f"分段去趋势 {trend}，带通 {band or '关闭'}")
            if optical and scope != "od" and "hb" not in excluded:
                dpf = params.get("dpf", meta.get("dpf"))
                missing = any(not (r.get("pathlength_mm") or
                                  (r.get("distance_mm") and (dpf or r.get("dpf")))) for r in rows)
                steps.append(f"同对多波长且光程有效时 MBLL 换算 HbO/HbR，DPF {dpf or '按通道元数据'}")
                if missing:
                    steps.append("存在缺光程参数的通道，仅保留至 ΔOD")
                if kind == "od" and not meta.get("log_base"):
                    steps.append("缺失对数底，暂停浓度换算")
            if scope != "od" and not excluded & {"hbt", "hb"} and (kind == "hb" or optical):
                steps.append("同对同参考且同步时计算 HbT")
        if "stats" not in excluded and (scope in {"full", "stats"} or "stats" in params.get("requested", [])):
            steps.append("逐通道全程描述统计")
    if params.get("requested"):
        steps.append("必需交付 " + "、".join(params["requested"]))
    return {"signal_id": signal.signal_id, "steps": steps}


def optical_profile(signal):
    meta = signal.metadata["fnirs"]
    # Hash free text, history, and geometry. Never export raw annotations as a recipe.
    return {"kind": meta["kind"], "acquisition_sha256": checksum(
        {k: v for k, v in meta.items() if k != "time_origin_s"})}
