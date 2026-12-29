"""Select delivered result ports, preserving their historical input graph."""
from __future__ import annotations

from copy import deepcopy


_EMG = "feature.emg_basic"
_EEG = "feature.eeg_basic"
_HRV = "feature.hrv"
_METRICS = {"rms": "rms", "mav": "mav", "iemg": "iemg",
            "mdf": "median_frequency_hz", "mnf": "mean_frequency_hz"}
_BLOCKED = {"fnirs.classify", "fnirs.regress", "reduce.lda", "explain.attribution"}


def _display(capability):
    return capability.startswith(("viz.", "report."))


def export_blocker(cap):
    """Shared by the capability directory, preflight review and history export."""
    if cap in {"feature.aami_input", "feature.surrogate_observed", "feature.event_channel_summary"}:
        return "需要专用输入适配器，当前固定包未包含对应实现"
    if cap.startswith(("ml.", "dl.")) or cap in _BLOCKED:
        return "涉及模型训练、外部模型或标签文件，缺少可分发的独立推理适配"
    if _display(cap):
        return "展示步骤不能作为算法依赖"
    return None


def _reason(step, record):
    cap = step["capability"]
    if record["status"] != "success":
        return "历史步骤未成功执行"
    if record.get("metrics", {}).get("fallback") == "passthrough":
        return "历史步骤回退为原样传递"
    if record.get("metrics", {}).get("unmet"):
        return "历史步骤未完整交付"
    if cap == "fusion.multimodal" and step["params"].get("mode") != "features":
        return "决策融合依赖训练模型，不能导出为固定特征融合"
    if {"labels_path", "model_path", "external_model_path"} & step["params"].keys():
        return "涉及模型训练、外部模型或标签文件，缺少可分发的独立推理适配"
    return export_blocker(cap)


def _index(state):
    """Trace sources and propagate blockers, without executing a single step."""
    manifest = state["manifest"]
    records = {r["step_id"]: r for r in manifest["steps"]}
    nodes, origins, blocked = {}, {}, {}
    for step in state["plan"]["steps"]:
        key = step["step_id"]
        if key in nodes or key not in records:
            raise ValueError(f"历史步骤编号重复或缺失 {key}")
        record = records[key]
        reason = _reason(step, record)
        inputs = []
        for ref in step["inputs"].values():
            if not isinstance(ref, str) or not ref:
                raise ValueError(f"{key} 的输入引用格式无效")
            if ref.startswith("source:"):
                inputs.append(ref[len("source:"):])
                continue
            parent, _, port = ref.partition(".")
            if parent not in nodes:
                raise ValueError(f"引用的上游步骤缺失或顺序异常 {ref}")
            inputs.extend(origins[parent])
            if parent in blocked:
                reason = reason or blocked[parent]
            elif port not in records[parent]["outputs"] or ref not in manifest["artifacts"]:
                reason = reason or f"缺少历史输入 {ref}"
        if reason:
            blocked[key] = f"{key} ({step['capability']}) {reason}"
        origins[key] = list(dict.fromkeys(inputs))
        nodes[key] = step
    return nodes, origins, blocked, records


def _available(artifact):
    if artifact.get("kind") in {"Figure", "NoneType"}:
        return False
    summary = artifact.get("summary")
    if summary is None or summary in ({}, [], ""):
        return False
    if isinstance(summary, dict):
        if any(summary.get(k) == 0 for k in ("n_samples", "n_features", "finite_ratio")):
            return False
        if summary.get("unmet"):
            return False
    return True


def _ports(state, nodes, origins, blocked, records):
    entries = []
    for key, step in nodes.items():
        cap = step["capability"]
        if _display(cap) or cap == "bundle.collect":
            continue
        for port in records[key]["outputs"]:
            ref = f"{key}.{port}"
            artifact = state["manifest"]["artifacts"][ref]
            if not _available(artifact):
                continue
            metrics = [None]
            if cap == _EMG and port == "features":
                names = artifact["summary"].get("metadata", {}).get("metrics", [])
                metrics = [name for name, label in _METRICS.items() if label in names] or [None]
            elif cap == _EMG and port == "spectral":
                metrics = ["psd"]
            elif cap == _EEG and port == "features":
                names = artifact["summary"].get("metadata", {}).get("metrics", [])
                metrics = [m for m in ("mean", "std", "rms", "peak_to_peak") if m in names] or [None]
            elif cap == _HRV and port == "features":
                # Retain the original peak detector, correction and spectral settings.
                metrics += [m for m in artifact["summary"].get("feature_names", [])
                            if isinstance(m, str) and m.isidentifier()]
            for metric in metrics:
                entry = {
                    "id": ref if metric is None else f"{ref}.{metric}",
                    "step": key, "port": port, "metric": metric, "capability": cap,
                    "sources": origins[key],
                }
                if key in blocked:
                    entry["blocked"] = blocked[key]
                entries.append(entry)
    return entries


def catalog(state: dict) -> list[dict]:
    """Include explicit reasons for historical ports that cannot be exported."""
    return _ports(state, *_index(state))


def _match(entries, selector):
    # Exact identifiers win. Selecting a capability selects all its occurrences.
    for field in ("id", "step", "capability"):
        found = [item for item in entries if item[field] == selector]
        if found:
            return found
    found = [item for item in entries if f"{item['step']}.{item['port']}" == selector]
    if found:
        return found
    candidates = [item for item in entries if item["metric"] and (
        selector == item["metric"] or
        (len(item["sources"]) == 1 and selector == f"{item['sources'][0]}.{item['metric']}"))]
    if len(candidates) > 1:
        raise ValueError(f"{selector} 对应多个输出，请按 inspect 中的唯一编号选择")
    if not candidates:
        raise ValueError(f"{selector} 未在本次运行交付有效数值，请按 inspect 中的编号选择")
    return candidates


def _narrow_emg(steps, outputs, warnings):
    """Keep all original feature columns if a downstream algorithm consumes them."""
    consumed = {ref for step in steps for ref in step["inputs"].values()}
    for step in steps:
        if step["capability"] != _EMG:
            continue
        key = step["step_id"]
        metrics = {row["metric"] for row in outputs if row["step"] == key}
        if None in metrics or f"{key}.features" in consumed:
            warnings.append(f"{key} 保留原指标集合，避免改变依赖它的特征列")
            continue
        if f"{key}.spectral" in consumed:
            metrics.add("psd")
        if metrics:
            step["params"]["metrics"] = [m for m in (*_METRICS, "psd") if m in metrics]
            step["dedupe_key"] = None
            if metrics.intersection({"mdf", "mnf"}) and "psd" not in metrics:
                warnings.append(f"{key} 频率指标依赖功率谱计算，保留该计算")


def select(state: dict, selectors: list[str], *, all_steps: bool) -> dict:
    """Produce a new ordered subgraph. Never mutate the verified historical plan."""
    if bool(selectors) == bool(all_steps):
        raise ValueError("请在 --all 与一个或多个 --select 之间选择一种方式")
    nodes, origins, blocked, records = _index(state)
    entries = _ports(state, nodes, origins, blocked, records)
    if all_steps:
        outputs = entries
        required = {k for k, s in nodes.items() if not _display(s["capability"])
                    and s["capability"] != "bundle.collect"}
    else:
        wanted = {row["id"] for name in selectors for row in _match(entries, name)}
        outputs = [row for row in entries if row["id"] in wanted]
        required = {row["step"] for row in outputs}
    if not outputs:
        raise ValueError("没有可导出的数值输出")
    # HRV exposes both the complete feature matrix and its individual columns.
    matrices = {(row["step"], row["port"]) for row in outputs if row["metric"] is None}
    outputs = [row for row in outputs if row["metric"] is None
               or (row["step"], row["port"]) not in matrices]
    # A reverse topological pass includes every branch feeding a cohort step
    # and retains a collect node only when an actual computation consumes it.
    for key in reversed(nodes):
        if key not in required:
            continue
        if key in blocked:
            raise ValueError(blocked[key])
        for ref in nodes[key]["inputs"].values():
            if not ref.startswith("source:"):
                required.add(ref.split(".", 1)[0])
    steps = [deepcopy(s) for key, s in nodes.items() if key in required]
    used = {sid for key in required for sid in origins[key]}
    original = [r["signal_id"] for r in state["request"]["signals"]]
    sources = [sid for sid in original if sid in used]
    if not sources or len(sources) != len(used) or set(sources) != used:
        raise ValueError("导出需要原始记录与信号编号一一对应，请核对多流输入")
    warnings = []
    if not all_steps:
        _narrow_emg(steps, outputs, warnings)
        selected = {(row["step"], row["port"]) for row in outputs}
        for key in dict.fromkeys(row["step"] for row in outputs):
            if nodes[key]["capability"] == _EMG:
                continue
            if any((key, p) not in selected for p in records[key]["outputs"]):
                warnings.append(f"{key} 按原步骤计算多个端口，只交付选中结果")
        consumed = {ref for step in steps for ref in step["inputs"].values()}
        for step in steps:
            key = step["step_id"]
            metrics = {row["metric"] for row in outputs if row["step"] == key}
            if step["capability"] == _HRV and metrics and None not in metrics:
                warnings.append(f"{key} 保留原心搏检测及 HRV 计算，只交付选定指标")
            if step["capability"] == _EEG and metrics and f"{key}.features" in consumed:
                warnings.append(f"{key} 下游需要原脑电特征列，保留整步计算")
            if (step["capability"] == "feature.fnirs_basic" and (key, "od") in selected
                    and (key, "signal") not in selected and (key, "summary") not in selected
                    and not {f"{key}.signal", f"{key}.summary"} & consumed):
                params = step["params"]
                params.update(scope="od", requested=["od"],
                              exclude=sorted(set(params.get("exclude", [])) | {"sci", "stats"}))
                warnings.append(f"{key} 仅保留至 ΔOD，省略额外统计和浓度换算")
    return {"steps": steps, "outputs": outputs, "sources": sources, "warnings": warnings}
