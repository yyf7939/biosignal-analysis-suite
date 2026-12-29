"""Map a run's real, successful plan steps to the compact flow-figure model.

This module deliberately contains no drawing code.  ``build_flow_spec`` returns
``(header, lanes)`` for ``biosig.flow_figure.draw_flow``; only steps that are in
the plan and reported as executed are included.
"""

from __future__ import annotations

from typing import Any

from .fnirs_options import METHODS as OPTICAL_METHODS

SHORT_NAMES = {
    **{"fnirs." + k: labels[0] for k, labels in OPTICAL_METHODS.items()},
    "qc.signal_quality": "质量检查",
    "filter.bandpass": "带通滤波",
    "filter.notch": "工频陷波",
    "preprocess.reference": "重参考",
    "artifact.ica": "ICA去伪迹",
    "epoch.events": "事件分段",
    "epoch.fixed": "固定分段",
    "tf.welch": "Welch谱",
    "tf.multitaper": "DPSS谱",
    "tf.itpc": "ITPC",
    "feature.dfa": "DFA",
    "stats.max_t": "max-T",
    "feature.spectral": "频域特征",
    "feature.time_domain": "时域特征",
    "feature.hrv": "HRV指标",
    "feature.eeg_basic": "脑电时域",
    "feature.fnirs_basic": "近红外分析",
    "feature.emg_basic": "肌电幅频",
    "feature.emg_fatigue": "疲劳特征",
    "feature.emg_mvc": "MVC归一",
    "feature.emg_onset": "起始检测",
    "feature.ecg_delineation": "ECG分割",
    "feature.ecg_morphology": "形态特征",
    "feature.connectivity": "连接特征",
    "feature.aami_input": "搏次配对",
    "feature.surrogate_observed": "连接观测值",
    "feature.event_channel_summary": "试次通道汇总",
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
    "preprocess.rest": "REST参考",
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
    "ml.external_input": "外部模型声明",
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
    if capability == "feature.fnirs_basic":
        return {"prepare": "专项前处理", "quality": "接触与质量", "od": "目标 ΔOD", "hb": "目标浓度变化",
                "stats": "全程描述", "full": "逐记录基础分析"}.get(p.get("scope", "full"), "")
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
    if capability == "tf.multitaper":
        bits = []
        if p.get("nw") is not None:
            bits.append(f"NW {_fmt_number(p['nw'])}")
        if p.get("k") is not None:
            bits.append(f"K {_fmt_number(p['k'])}")
        if p.get("nperseg") is not None:
            bits.append(f"窗长 {_fmt_number(p['nperseg'])} 点")
        return " · ".join(bits)
    if capability == "tf.itpc":
        freqs = p.get("freqs_hz") or []
        if freqs:
            return "f=" + ",".join(_fmt_number(item) for item in freqs) + " Hz"
        return ""
    if capability == "feature.dfa" and p.get("band_hz"):
        band = p.get("band_hz") or []
        if len(band) == 2:
            return f"{_fmt_number(band[0])}–{_fmt_number(band[1])} Hz"
        return ""
    if capability == "stats.max_t" and p.get("bands"):
        return "频带族 " + ",".join(str(item) for item in p["bands"])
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
    fallbacks = (ctx.metadata or {}).get("passthrough_warnings", {}) if ctx is not None else {}
    if fallbacks:
        ica_ids = {s.get("step_id") for s in selected if s.get("capability") == "artifact.ica"}
        # Paired diagrams use one representative branch for all records.
        mixed = rc.paired and bool(ica_ids.intersection(fallbacks)) and bool(ica_ids.difference(fallbacks))
        selected = [
            dict(step, _ica_fallback="mixed" if mixed else step.get("step_id") in fallbacks)
            if step.get("capability") == "artifact.ica" else step
            for step in selected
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
    steps = (getattr(rc, "plan", {}) or {}).get("steps", [])
    if (any(s.get("capability") == "feature.fnirs_basic" for s in steps)
            and sum(s.get("capability") == "qc.signal_quality" for s in steps) > 1):
        return f"{modality}  ·  按记录处理  ·  共 {rc.events} 事件"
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
        if step.get("_ica_fallback") != result[index].get("_ica_fallback"):
            result[index]["_ica_fallback"] = "mixed"
        previous = _params(capability, result[index].get("params") or {})
        current = _params(capability, step.get("params") or {})
        if current and current != previous:
            result[index]["params"] = dict(result[index].get("params") or {})
            result[index]["_merged_params"] = f"{current} / 多组" if not previous else f"{previous} / 多组"
    return result


def _node(step: dict[str, Any]) -> tuple[str, str]:
    capability = str(step.get("capability", ""))
    if step.get("_ica_fallback") == "mixed":
        return ("ICA部分未收敛", "按记录处理")
    if step.get("_ica_fallback"):
        return ("ICA未收敛", "保留输入信号")
    if capability == "feature.hrv" and (step.get("params") or {}).get("heart_only"):
        return ("心率与RR", "")
    if capability == "feature.emg_basic" and (step.get("params") or {}).get("metrics"):
        labels = ["iEMG" if item == "iemg" else item.upper() for item in step["params"]["metrics"]]
        return (labels[0], "") if len(labels) == 1 else ("肌电指标", " · ".join(labels))
    params = step.get("_merged_params") or _params(capability, step.get("params") or {})
    return (_short(capability), params)


def _parent_ids(step: dict[str, Any], known: set[str]) -> set[str]:
    parents: set[str] = set()
    for value in (step.get("inputs") or {}).values():
        text = str(value)
        if text.startswith("source:"):
            continue
        parent = text.split(".", 1)[0]
        if parent in known:
            parents.add(parent)
    return parents


def _dag_branch_paths(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]] | None:
    """Return one terminal-to-root path per genuine DAG branch, if any."""
    if len(records) < 3:
        return None
    by_id = {
        str(step.get("step_id")): step
        for step in records
        if step.get("step_id")
    }
    if len(by_id) != len(records):
        return None
    parents = {
        step_id: _parent_ids(step, set(by_id))
        for step_id, step in by_id.items()
    }
    children: dict[str, set[str]] = {step_id: set() for step_id in by_id}
    for step_id, parent_ids in parents.items():
        for parent_id in parent_ids:
            children[parent_id].add(step_id)
    branch_ids = {step_id for step_id, kids in children.items() if len(kids) > 1}
    if not branch_ids:
        return None
    sinks = [step_id for step_id in by_id if not children[step_id]]
    if len(sinks) < 2:
        return None

    paths: list[list[str]] = []
    roots: set[str] = set()
    for sink in sinks:
        path: list[str] = []
        seen: set[str] = set()
        current = sink
        while current is not None:
            if current in seen:
                return None
            seen.add(current)
            path.append(current)
            parent_ids = parents.get(current, set())
            if not parent_ids:
                break
            if len(parent_ids) != 1:
                return None
            current = next(iter(parent_ids))
        if not path or not (set(path) & branch_ids):
            continue
        path.reverse()
        roots.add(path[0])
        paths.append(path)
    if len(paths) < 2 or len(roots) != 1:
        return None
    return [[by_id[step_id] for step_id in path] for path in paths]


def _branch_paths(rc, records: list[dict[str, Any]]) -> list[list[dict[str, Any]]] | None:
    if rc.paired:
        return None
    return _dag_branch_paths(records)


def _paired_branch_paths(
    rc, records: list[dict[str, Any]], ctx
) -> list[list[dict[str, Any]]] | None:
    """Use one actual record as the common branch shape for a paired run."""
    if not rc.paired:
        return None
    roots = _source_roots(rc, records)
    signal_ids = [
        str(item.get("signal_id"))
        for item in ((getattr(ctx, "metadata", {}) or {}).get("signals") or [])
        if isinstance(item, dict) and item.get("signal_id")
    ]
    if not signal_ids:
        return None
    representative = signal_ids[0]
    representative_records = [
        step
        for step in records
        if representative in roots.get(str(step.get("step_id")), set())
    ]
    return _dag_branch_paths(representative_records)


def flow_source_steps(rc, ctx=None) -> list[str]:
    """Actual displayed plan-step IDs, in figure drawing order."""
    records = _step_records(rc, ctx)
    if rc.paired and _paired_branch_paths(rc, records, ctx):
        result: list[str] = []
        for step in records:
            step_id = str(step.get("step_id", ""))
            if step_id and step_id not in result:
                result.append(step_id)
        return result
    paths = _branch_paths(rc, records)
    if paths:
        result: list[str] = []
        for path in paths:
            for step in path:
                step_id = str(step.get("step_id", ""))
                if step_id and step_id not in result:
                    result.append(step_id)
        return result
    return [
        str(step.get("step_id", ""))
        for step in records
        if step.get("step_id")
    ]


def build_flow_graph(ctx, rc) -> dict[str, Any] | None:
    """Build a shared-trunk DAG for the branch layout.

    The graph deliberately keeps the complete dependency paths, but merges
    identical step IDs into one node.  The drawing layer can therefore place
    the common prefix once and fork from the real parent node.
    """
    records = _step_records(rc, ctx)
    if not records:
        return None
    paths = _branch_paths(rc, records)
    paired_graph = False
    if paths is None and rc.paired:
        paths = _paired_branch_paths(rc, records, ctx)
        paired_graph = bool(paths)
    if not paths:
        return None

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[tuple[str, str]] = []
    terminals: list[dict[str, Any]] = []
    max_t_steps = [
        step for step in records if str(step.get("capability")) == "stats.max_t"
    ]

    def ensure(step: dict[str, Any]) -> str:
        step_id = str(step.get("step_id"))
        if step_id not in nodes:
            name, detail = _node(step)
            if paired_graph and str(step.get("capability")) in {
                "tf.welch",
                "tf.multitaper",
            }:
                detail = "每记录 · " + detail
            nodes[step_id] = {
                "id": step_id,
                "name": name,
                "detail": detail,
                "step": step_id,
                "capability": str(step.get("capability", "")),
            }
        return step_id

    def link(parent: str, child: str) -> None:
        if (parent, child) not in edges:
            edges.append((parent, child))

    for path in paths:
        parent = None
        for step in path:
            node_id = ensure(step)
            if parent is not None:
                link(parent, node_id)
            parent = node_id
        terminal = path[-1]
        terminal_id = str(terminal.get("step_id"))
        if paired_graph and str(terminal.get("capability")) in {
            "tf.welch",
            "tf.multitaper",
        }:
            if max_t_steps:
                child_id = ensure(max_t_steps[0])
                link(terminal_id, child_id)
                terminals.append({"id": child_id, "label": ""})
            summary_id = "synthetic:paired_summary"
            nodes[summary_id] = {
                "id": summary_id,
                "name": "配对描述汇总",
                "detail": "报告阶段派生；不消费 max-T",
                "step": None,
                "capability": "",
            }
            link(terminal_id, summary_id)
            terminals.append({"id": summary_id, "label": ""})
        else:
            terminals.append({"id": terminal_id, "label": ""})

    roots = [
        node_id
        for node_id in nodes
        if not any(child == node_id for _, child in edges)
    ]
    if len(roots) != 1:
        return None
    root = roots[0]
    input_id = "synthetic:input"
    input_name, input_detail = _input_node(rc)
    nodes[input_id] = {
        "id": input_id,
        "name": input_name,
        "detail": input_detail,
        "step": None,
        "capability": "",
    }
    link(input_id, root)
    root = input_id

    children: dict[str, list[str]] = {node_id: [] for node_id in nodes}
    for parent, child in edges:
        children[parent].append(child)
    parents: dict[str, str] = {child: parent for parent, child in edges}
    special_labels = {
        "synthetic:paired_summary": "配对描述汇总（报告阶段派生）"
    }
    if max_t_steps:
        special_labels[str(max_t_steps[0].get("step_id"))] = (
            "max-T（每记录 DPSS）"
        )
    for item in terminals:
        branch_start = item["id"]
        current = item["id"]
        while parents.get(current):
            parent = parents[current]
            if len(children.get(parent, [])) > 1:
                item["branch_parent"] = parent
                break
            current = parent
            branch_start = current
        item["branch_start"] = branch_start
        if item["id"] in special_labels:
            item["label"] = special_labels[item["id"]]
            continue
        parent_id = parents.get(item["id"])
        branch_parent = parent_id
        while branch_parent and len(children.get(branch_parent, [])) <= 1:
            branch_parent = parents.get(branch_parent)
        branch_name = nodes[branch_parent]["name"] if branch_parent else _short("")
        item["label"] = (
            nodes[item["id"]]["name"]
            + "（"
            + ("每记录；" if paired_graph else "")
            + f"自 {branch_name} 后）"
        )
    depth: dict[str, int] = {root: 0}
    queue = [root]
    while queue:
        parent = queue.pop(0)
        for child in children[parent]:
            depth[child] = max(depth.get(child, 0), depth[parent] + 1)
            queue.append(child)

    terminal_index = {item["id"]: index for index, item in enumerate(terminals)}
    descendants: dict[str, set[int]] = {}

    def terminal_set(node_id: str, seen: set[str]) -> set[int]:
        if node_id in descendants:
            return descendants[node_id]
        if node_id in terminal_index:
            result = {terminal_index[node_id]}
        else:
            result = set()
            for child in children[node_id]:
                if child in seen:
                    continue
                result.update(terminal_set(child, seen | {child}))
        descendants[node_id] = result
        return result

    for node_id in nodes:
        terminal_set(node_id, {node_id})

    order: list[str] = []
    stack = [root]
    while stack:
        node_id = stack.pop()
        if node_id in order:
            continue
        order.append(node_id)
        for child in reversed(children[node_id]):
            stack.append(child)
    numbering = {node_id: index + 1 for index, node_id in enumerate(order)}

    return {
        "header": _header(rc),
        "nodes": nodes,
        "edges": edges,
        "root": root,
        "terminals": terminals,
        "depth": depth,
        "descendants": descendants,
        "numbering": numbering,
        "paired": paired_graph,
    }


def build_flow_spec(ctx, rc):
    """Return ``(header, lanes)`` for draw_flow from actual executed steps."""
    raw_records = _step_records(rc, ctx)
    header = _header(rc)
    if not raw_records:
        return header, [("", [_input_node(rc)])]

    paired_branch = False
    branch_paths = _branch_paths(rc, raw_records)
    if branch_paths is None and rc.paired:
        branch_paths = _paired_branch_paths(rc, raw_records, ctx)
        paired_branch = bool(branch_paths)
    if branch_paths:
        lanes: list[tuple[str, list[tuple[str, str]]]] = []
        max_t_steps = [
            step
            for step in raw_records
            if str(step.get("capability")) == "stats.max_t"
        ]
        for path in branch_paths:
            terminal = path[-1]
            branch_parent = path[0]
            for step in path:
                children = [
                    other
                    for other in raw_records
                    if step.get("step_id")
                    in {
                        str(value).split(".", 1)[0]
                        for value in (other.get("inputs") or {}).values()
                    }
                ]
                if len(children) > 1:
                    branch_parent = step
                    break
            label = (
                f"{_short(str(terminal.get('capability')))} · 自 "
                f"{_node(branch_parent)[0]} 后"
            )
            nodes = [_input_node(rc)] + [_node(step) for step in path]
            if paired_branch and str(terminal.get("capability")) in {
                "tf.welch",
                "tf.multitaper",
            }:
                # max-T and the descriptive paired summary both consume the
                # same DPSS spectra.  The summary is derived during report
                # assembly and never consumes max-T output, so they are
                # parallel lanes after DPSS.
                spectrum_name = "Welch" if terminal["capability"] == "tf.welch" else "DPSS"
                if max_t_steps:
                    lanes.append(
                        (
                            "max-T · 自 "
                            f"{_node(branch_parent)[0]} 后"
                            "（每记录 DPSS）",
                            nodes + [_node(step) for step in max_t_steps],
                        )
                    )
                lanes.append(
                    (
                        "配对描述汇总 · 自 "
                        f"{_node(branch_parent)[0]} 后"
                        f"（每记录 {spectrum_name}）",
                        nodes + [("配对描述汇总", "报告阶段派生；不消费 max-T")],
                    )
                )
            else:
                if paired_branch:
                    label += "（每记录）"
                lanes.append((label, nodes))
        return header, lanes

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
    names = [_node(step)[0] for step in _dedupe(_step_records(rc, ctx))]
    if rc.paired:
        names.append("配对汇总" if rc.paired_status == "complete" else "配对检查")
    return names
