"""Pre-execution notices. A plan confirmation never grants label or model trust."""
from __future__ import annotations

from .contracts import checksum
from .registry import get_registry

# Parameters which select an algorithm, unlike its numeric tuning parameters.
_SELECTORS = ("method", "model", "correction", "algorithm", "estimator", "r_detector")
_LABELS = {
    "qc.signal_quality": "信号质量检查",
    "filter.bandpass": "带通滤波", "filter.notch": "工频陷波",
    "preprocess.reference": "重参考", "artifact.ica": "ICA 伪迹处理",
    "artifact.regression": "参考回归或保守去伪迹",
    "feature.eeg_basic": "脑电时域特征", "tf.welch": "Welch 功率谱与频带功率",
    "tf.hilbert": "Hilbert 包络", "feature.emg_basic": "肌电 RMS、MAV、iEMG、MDF 和 MNF",
    "feature.hrv": "R 峰、RR 间期、心率、时域与频域 HRV",
    "feature.emg_fatigue": "肌肉疲劳趋势", "tf.multitaper": "DPSS 多窗功率谱",
    "tf.itpc": "跨试次相位一致性 ITPC", "stats.max_t": "配对 max-T 检验",
    "stats.trend": "趋势检验", "feature.dfa": "去趋势波动分析 DFA",
    "analysis.paired": "配对条件比较",
}


def title(name):
    if name in _LABELS:
        return _LABELS[name]
    registry = get_registry()
    return registry.spec(name).title if registry.has(name) else name


def _methods(protocol):
    """Compare methods once per modality/task, irrespective of the number of records."""
    result = {}
    def add(scope, item):
        name = item["method"]
        if name.startswith(("viz.", "report.", "bundle.")):
            return
        settings = item.get("settings", {})
        qualifiers = {k: settings[k] for k in _SELECTORS if k in settings}
        metrics = settings.get("metrics", []) if name == "feature.emg_basic" else []
        label = title(name)
        if name.startswith("fnirs."):
            qualifiers.update({k: settings[k] for k in ("field", "paired", "metric", "regressors", "inference")
                               if k in settings})
        if name == "feature.fnirs_basic":
            qualifiers.update({k: settings[k] for k in ("scope", "requested", "exclude") if settings.get(k)})
            for key in ("bandpass", "detrend"):
                qualifiers[key] = bool(settings[key]) if key in settings else "auto"
        if name == "feature.hrv" and settings.get("heart_only"):
            label = "R 峰、RR 间期与平均心率"
            qualifiers["范围"] = "仅心率"
        if metrics:
            label = "肌电 " + "、".join("iEMG" if k == "iemg" else k.upper() for k in metrics)
        suffix = ", ".join(f"{k}={v}" for k, v in qualifiers.items())
        key = f"{scope} / {name}" + (f" ({suffix})" if suffix else "")
        if metrics:
            key += " [" + ", ".join(metrics) + "]"
        result[key] = {"scope": scope, "method": name, "title": label, "algorithm": qualifiers}
    for profile in protocol["profiles"]:
        info = profile["input"]
        scope = info["modality"] + (f" · {info['task']}" if info["task"] else "")
        for item in profile["methods"]:
            add(scope, item)
    for item in protocol["group"]:
        add("汇总", item)
    if protocol["config"].get("paired_analysis"):
        add("汇总", {"method": "analysis.paired"})
    return result


def _changes(previous, current, path=""):
    if previous == current:
        return
    if isinstance(previous, dict) and isinstance(current, dict):
        for key in sorted(set(previous) | set(current)):
            yield from _changes(previous.get(key), current.get(key), (path + "." + key).strip("."))
    else:
        yield {"field": path, "before": previous, "after": current}


def preview(seed, request, provenance, plan, *, parent=None, inherited=False):
    spec = seed["protocol"]
    methods = _methods(spec)
    old = _methods(parent["protocol"]) if parent else {}
    added = sorted(methods.keys() - old.keys()) if parent else []
    removed = sorted(old.keys() - methods.keys())
    changes = list(_changes(parent["protocol"]["config"], spec["config"])) if parent else []
    specialized_change = any(d["field"].startswith("signal_methods") for d in changes)
    training = any(opts.get("allow_training") for opts in plan.metadata.get("signal_methods", {}).values())
    required = training or (not inherited and (parent is None or bool(added or removed) or specialized_change))
    data = {
        "requires_confirmation": required, "seed": seed["code"], "version": seed["version"],
        "parent_seed": parent["code"] if parent else None,
        "records": len(request.signals), "methods": list(methods.values()),
        "added": added, "removed": removed, "parameter_changes": changes,
        "outputs": list(dict.fromkeys(s.capability for s in plan.steps
                                      if s.capability.startswith(("viz.", "report.")))),
        "warnings": list(dict.fromkeys(plan.warnings)),
        "mode": "only" if spec["config"].get("selection", {}).get("only") else "full",
        "intents": [item["intent_id"] for item in spec["intents"]],
    }
    if plan.metadata.get("fnirs_preview"):
        data["fnirs"] = plan.metadata["fnirs_preview"]
    if plan.metadata.get("signal_methods"):
        from .method_routes import catalog
        routes = catalog()
        data["signal_methods"] = [
            {"method": key, "params": cfg, "description": routes[key]["description"]}
            for key, cfg in plan.metadata["signal_methods"].items()]
    from .exporting.graph import export_blocker
    data["export_limits"] = {s.capability: why for s in plan.steps
                             if not s.capability.startswith(("viz.", "report."))
                             and (why := export_blocker(s.capability))}
    if plan.metadata.get("fnirs_advanced"):
        from .fnirs_options import preview_options
        data["fnirs_advanced"] = preview_options(plan.metadata["fnirs_advanced"])
    if required:
        data["confirmation_token"] = checksum([
            "biosig.plan/1", seed["sha256"], parent["sha256"] if parent else None,
            request.to_dict(), provenance["inputs_sha256"], data["outputs"],
            plan.metadata.get("label_alignment"),
        ])
    return data


def render(data):
    yield f"分析前清单 · {data['records']} 条记录 · {data['seed']} v{data['version']}"
    if data.get("parent_seed"):
        yield "复用方案 " + data["parent_seed"]
    groups = {}
    for row in data["methods"]:
        algo = "、".join("自适应 QRS 检测" if v == "adaptive_qrs" else str(v) for v in row["algorithm"].values())
        if row["method"] == "feature.fnirs_basic":
            algo = ""
        groups.setdefault(row["scope"], []).append(row["title"] + (f"（{algo}）" if algo else ""))
    for scope, names in groups.items():
        yield f"  {scope}　" + "、".join(dict.fromkeys(names))
    for record in data.get("fnirs", []):
        yield f"  {record['signal_id']}　" + "，".join(record["steps"])
    for line in data.get("fnirs_advanced", []):
        yield "指定专项　" + line
    for item in data.get("signal_methods", []):
        yield f"指定专项　{item['method']} {item['params']}　{item['description']}"
    for cap, reason in data.get("export_limits", {}).items():
        yield f"固定导出限制　{cap}　{reason}"
    if data["outputs"]:
        yield "计划输出　" + "、".join(title(name) for name in data["outputs"])
    for key, heading in (("added", "新增方法"), ("removed", "移除方法")):
        if data[key]:
            yield heading + "　" + "，".join(data[key])
    for diff in data["parameter_changes"]:
        yield f"变更 {diff['field']}　{diff['before']} → {diff['after']}"
    for warning in data["warnings"]:
        yield "提示　" + warning


class ConfirmationRequired(ValueError):
    """The CLI stops here before allocating a run directory."""
