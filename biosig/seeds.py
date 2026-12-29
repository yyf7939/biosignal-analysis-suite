"""Portable analysis protocols. A seed is a constraint on a fresh plan, never executable code."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import warnings

from . import __version__
from .contracts import AnalysisRequest, IntentMatch, IntentResolution, checksum, jsonable, utc_now
from .extension import _routes, _task, _validate_pairs, append_request
from .intents import INTENT_MAP
from .label_alignment import align, build_contract
from .paired import is_paired_request
from .persistence import PersistenceError, RunLock, atomic_write_json, file_sha256
from .provenance import _dependency_versions
from .rules.store import user_rules_dir

SCHEMA = "biosig.analysis-seed/1"
CODE = re.compile(r"BS-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}")
SPECTRA = {"tf.welch", "tf.multitaper"}


def _code(digest):
    value = digest.removeprefix("sha256:").upper()
    return "BS-" + "-".join(value[i:i+4] for i in (0, 4, 8))


def summary(seed):
    return {k: seed[k] for k in ("code", "version", "parent", "sha256")}


def validate(seed):
    if not isinstance(seed, dict) or seed.get("schema") != SCHEMA:
        raise ValueError("不支持的分析种子格式")
    payload = {k: v for k, v in seed.items() if k not in ("sha256", "code")}
    digest = checksum(payload)
    if seed.get("sha256") != digest or seed.get("code") != _code(digest):
        raise ValueError("种子校验失败，内容或种子码已改变")
    if set(payload) != {"schema", "version", "parent", "protocol"}:
        raise ValueError("种子字段不完整或含未知字段")
    parent = seed["parent"]
    if parent is not None and (not isinstance(parent, dict) or not CODE.fullmatch(parent["code"])
                               or _code(parent["sha256"]) != parent["code"]):
        raise ValueError("父种子标识无效")
    if seed["version"] != (parent["version"] + 1 if parent else 1):
        raise ValueError("种子版本和继承关系不一致")
    spec = seed["protocol"]
    if not spec["profiles"] or not spec["intents"] or not spec["group"]:
        raise ValueError("种子缺少输入要求或流程")
    for item in spec["intents"]:
        if item["intent_id"] not in INTENT_MAP:
            raise ValueError("无法识别种子的分析意图")
    return seed


def read_file(path):
    return validate(json.loads(Path(path).read_text(encoding="utf-8-sig")))


class SeedStore:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get("BIOSIG_SEEDS_DIR") or user_rules_dir().parent / "seeds")

    def resolve(self, key):
        code = str(key).upper()
        if not CODE.fullmatch(code):
            return read_file(key)
        path = self.root / (code + ".biosig.json")
        if not path.is_file():
            raise ValueError(f"本地没有种子 {code}，请指定种子文件或先导入")
        seed = read_file(path)
        if seed["code"] != code:
            raise ValueError("种子码与本地登记文件不一致")
        return seed

    def register(self, seed):
        validate(seed)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / (seed["code"] + ".biosig.json")
        lock = RunLock(self.root)
        lock.acquire()
        try:
            if path.exists():
                if read_file(path) != seed:
                    raise ValueError(f"种子码冲突，未覆盖 {path.name}")
            else:
                atomic_write_json(path, seed)
        finally:
            lock.release()
        return path

    def entries(self):
        return [summary(self.resolve(p.name.split(".")[0])) for p in sorted(self.root.glob("BS-*.biosig.json"))]


def _rule_binding(snapshot, route_id):
    activation = snapshot.activation
    stage = activation.get("stage", "active")
    if stage == "canary":
        salt = activation.get("salt", "biosig")
        bucket = int(hashlib.sha256(f"{route_id}:{salt}".encode()).hexdigest()[:8], 16) % 100
        stage = "active" if bucket < int(activation.get("percent", 100)) else "shadow"
    return {"version": snapshot.version, "hash": snapshot.hash, "stage": stage,
            "effective": checksum(sorted(r.rule_id for r in snapshot.effective_rules()))}


def pinned_rules(store, seed, when=None):
    rule = seed["protocol"]["rules"]
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", rule["version"]):
        raise ValueError("非法规则库版本")
    snapshot = store.load_version(rule["version"])
    snapshot.activation = {"stage": rule["stage"], "percent": 100}
    snapshot.evaluated_at = when or utc_now()
    if _rule_binding(snapshot, seed["code"]) != rule:
        raise ValueError("种子指定规则的内容或生效范围已改变，无法沿用")
    return snapshot


def fixed_intents(seed, request=None):
    original = seed["protocol"]["intents"]
    methods = request.metadata.get("seed_intents") if request else None
    if methods:
        by_id = {row["intent_id"]: row for row in original}
        original = [by_id.get(k, {"intent_id": k, "modality": INTENT_MAP[k].modality,
                                 "score": 1.0}) for k in methods]
    return IntentResolution([IntentMatch(**item, source="seed") for item in original])


def _changed_intents(seed, patch):
    ids = [item["intent_id"] for item in seed["protocol"]["intents"]]
    modalities = {item["input"]["modality"] for item in seed["protocol"]["profiles"]}
    add, remove = patch.get("add_methods", []), patch.get("remove_methods", [])
    for values in (add, remove):
        if not isinstance(values, list) or not all(isinstance(k, str) and k in INTENT_MAP for k in values):
            raise ValueError("add_methods 和 remove_methods 应使用能力目录中的分析意图编号数组")
    if set(remove) - set(ids) or set(add) & set(remove):
        raise ValueError("移除的方法未启用或与新增方法冲突")
    if any(INTENT_MAP[k].modality not in modalities for k in add):
        raise ValueError("新增方法不适用于当前种子的信号类型")
    result = [k for k in ids if k not in remove] + [k for k in dict.fromkeys(add) if k not in ids]
    if not result:
        result = [m.lower() + ".basic" for m in sorted(modalities)]
    return result


def _profile(signal, record, steps):
    # Event times and subject identifiers are deliberately excluded.
    profile = {"modality": signal.modality, "sfreq": float(signal.sfreq),
               "channels": list(signal.ch_names), "units": signal.units,
               "task": _task(record) if record else ""}
    if signal.modality == "FNIRS":
        from .fnirs_scope import optical_profile
        profile["fnirs"] = optical_profile(signal)
    if any(step.capability in {"epoch.events", "fnirs.glm", "fnirs.block", "fnirs.activation"}
           for step, _ in steps):
        profile["event_labels_sha256"] = checksum(sorted({e.label for e in signal.events}))
    return profile


def _methods(steps, signal=None):
    methods = []
    for step, signature in steps:
        cap, params, optional, failure, edges = signature
        # Only the local planner can supply parameters. Private paths, figure
        # titles and per-record annotations never become portable instructions.
        params = {k: v for k, v in params.items() if k not in ("labels_path", "model_path", "title")}
        item = {"method": cap, "parameters_sha256": checksum(params),
                "inputs_sha256": checksum(edges), "optional": optional, "on_failure": failure}
        # Include reviewable, non-identifying settings as well as the full fingerprint.
        item["settings"] = {k: v for k, v in params.items()
                            if k in {"l_freq", "h_freq", "order", "freq", "q", "window", "window_s",
                                     "overlap", "method", "nw", "k", "tmin", "tmax", "reject_uv",
                                     "baseline", "n_cycles", "n_resamples", "random_state", "cv", "seed",
                                     "n_permutations", "correction", "model", "mode", "scale", "whiten"}}
        if cap.startswith("fnirs."):
            cfg = params["config"]
            item["settings"] = {k: cfg[k] for k in ("inference", "metric", "paired", "field", "regressors")
                                if k in cfg}
        if cap == "feature.fnirs_basic":
            item["settings"] = {k: v for k, v in params.items()
                                if k in {"scope", "requested", "exclude", "dpf", "bandpass", "detrend"}}
        if cap == "feature.hrv" and "r_detector" in params:
            item["settings"]["r_detector"] = params["r_detector"]
        if cap == "feature.hrv" and params.get("heart_only"):
            item["settings"]["heart_only"] = True
        if cap == "feature.emg_basic" and params.get("metrics"):
            item["settings"]["metrics"] = sorted(params["metrics"])
        if cap in SPECTRA:
            item["nperseg"] = min(signal.n_samples, int(step.params.get("nperseg", 1024)))
        methods.append(item)
    return methods


def _config(request, plan):
    metadata = request.metadata
    epoch = metadata.get("epoch") or {}
    epochs = [step.params for step in plan.steps if step.capability == "epoch.events"]
    if epochs and all(params == epochs[0] for params in epochs):
        epoch = epochs[0]
    return {
        **({"selection": plan.metadata["selection"]} if "selection" in plan.metadata else {}),
        **({"signal_methods": plan.metadata["signal_methods"]} if plan.metadata.get("signal_methods") else {}),
        **({"fnirs_advanced": plan.metadata["fnirs_advanced"]} if plan.metadata.get("fnirs_advanced") else {}),
        **({"fnirs": metadata["fnirs"]} if metadata.get("fnirs") else {}),
        **({"bandpass": metadata["bandpass"]} if metadata.get("bandpass") else {}),
        "seed": request.seed,
        "epoch": {k: epoch[k] for k in ("tmin", "tmax", "baseline", "reject_uv", "label_map") if k in epoch},
        "eeg_optional": plan.metadata.get("eeg_optional", {}).get("config", {}),
        "paired_analysis": is_paired_request(request) or bool(metadata.get("paired_analysis")),
        "abort_on_ambiguous": bool(request.constraints.get("abort_on_ambiguous")),
        "needs_labels": bool(metadata.get("cohort_labels_path")),
        "cohort_label_column": metadata.get("cohort_label_column", "BBS Score"),
    }


def _seal(spec, parent=None):
    payload = jsonable({"schema": SCHEMA, "version": parent["version"] + 1 if parent else 1,
                        "parent": summary(parent) if parent else None, "protocol": spec})
    digest = checksum(payload)
    return {**payload, "code": _code(digest), "sha256": digest}


def bind(plan, dataset, request, snapshot, route_id, *, seed=None, changed=False):
    """Check the regenerated graph, freezing adaptive windows across datasets."""
    prior = seed["protocol"] if seed else None
    records = {r.signal_id: r for r in request.signals}
    local, group = _routes(plan)
    profiles = {}
    used = set()
    for signal in dataset.signals:
        sid = signal.signal_id
        steps = local.get(sid, [])
        profile = _profile(signal, records.get(sid), steps)
        if prior:
            choices = [p for p in prior["profiles"] if p["input"] == profile]
            if changed and not choices:
                # Adding/removing event analysis changes the event requirement only.
                def compatible(other):
                    key = "event_labels_sha256"
                    if (key in other) == (key in profile):
                        return False
                    return ({k: v for k, v in other.items() if k != key}
                            == {k: v for k, v in profile.items() if k != key})
                choices = [p for p in prior["profiles"] if compatible(p["input"])]
            if len(choices) != 1:
                if signal.modality == "FNIRS":
                    raise ValueError(f"{sid}: fNIRS 种子不匹配，请复核任务、层级、单位、采样率、通道、波长、光程和处理历史后重新预览")
                raise ValueError(f"{sid}: 种子无法唯一匹配模态、任务、采样率、单位、通道或事件标签")
            template = choices[0]
            used.add(checksum(template["input"]))
            widths = [m["nperseg"] for m in template["methods"] if "nperseg" in m]
            spectra = [s for s, _ in steps if s.capability in SPECTRA]
            for step, width in zip(spectra, widths):
                if changed and step.capability == "tf.multitaper":
                    width = plan.metadata["eeg_optional"]["config"]["multitaper"].get("nperseg", width)
                if not isinstance(width, int) or width < 1 or signal.n_samples < width:
                    raise ValueError(f"{sid}: 频谱窗 {width} 与新数据长度不兼容")
                step.params["nperseg"] = width
                step.dedupe_key = None
        methods = _methods(steps, signal)
        entry = {"input": profile, "methods": methods}
        profiles[checksum(entry)] = entry
    if prior and len(used) != len(prior["profiles"]):
        raise ValueError("新数据未覆盖种子需要的所有模态和条件")
    spec = {
        "config": _config(request, plan),
        "intents": [{"intent_id": m.intent_id, "modality": m.modality, "score": m.score}
                    for m in plan.intents.matches],
        "profiles": [profiles[k] for k in sorted(profiles)],
        "group": _methods(group),
        "rules": _rule_binding(snapshot, route_id),
        "software": prior["software"] if prior else {"biosig": __version__, **_dependency_versions()},
    }
    if prior and "label_contract" in prior:
        spec["label_contract"] = prior["label_contract"]
        # An explicitly added event method needs a new event contract. Retain
        # the original count/order rules when only its parameters change.
        if changed:
            def event_scopes(profiles):
                return {(p["input"]["modality"], p["input"]["task"]) for p in profiles
                        if "event_labels_sha256" in p["input"]}

            old_events = event_scopes(prior["profiles"])
            new_events = event_scopes(spec["profiles"])
            if old_events != new_events:
                contract = deepcopy(prior["label_contract"])
                existing = {(r["modality"], r["task"]): r for r in contract["event_rules"]}
                fresh = build_contract(request, dataset, local)
                contract["event_rules"] = [existing.get((r["modality"], r["task"]), r)
                                           for r in fresh["event_rules"]]
                spec["label_contract"] = contract
    elif not prior:
        spec["label_contract"] = (plan.metadata.get("extension", {}).get("label_contract")
                                  or build_contract(request, dataset, local))
    if prior and checksum(spec) == checksum(prior):
        result = seed
    elif prior and not changed:
        raise ValueError("实际方法、参数、规则或步骤依赖与分析种子不一致，已停止")
    else:
        result = _seal(spec, seed)
    if prior and prior["software"] != {"biosig": __version__, **_dependency_versions()}:
        plan.warnings.append("分析种子的创建环境与当前软件版本不同，请复核数值可比性")
    plan.metadata["analysis_seed"] = summary(result)
    return result


def _merge(base, patch):
    for key, value in patch.items():
        if value is None:
            base.pop(key, None)
        elif isinstance(value, dict):
            if not isinstance(base.get(key), dict):
                base[key] = {}
            _merge(base[key], value)
        else:
            base[key] = value


def request_for(seed, data, changes=None, labels=None, *, external_model=None, **alignment):
    config = deepcopy(seed["protocol"]["config"])
    patch = {}
    if changes:
        patch = json.loads(Path(changes).read_text(encoding="utf-8-sig"))
        if not isinstance(patch, dict) or not patch or set(patch) - {"eeg_optional", "epoch", "seed", "bandpass", "fnirs", "fnirs_advanced", "signal_methods", "add_methods", "remove_methods"}:
            raise ValueError("不支持该种子变更字段，专项用 signal_methods 配置")
        if "seed" in patch and (type(patch["seed"]) is not int or patch["seed"] < 0):
            raise ValueError("seed 应为非负整数")
        epoch = patch.get("epoch")
        if epoch is not None and (not isinstance(epoch, dict) or
                                  set(epoch) - {"tmin", "tmax", "baseline", "reject_uv", "label_map"}):
            raise ValueError("不支持的 epoch 配置")
        _merge(config, {k: v for k, v in patch.items() if k not in ("add_methods", "remove_methods")})
    intents = fixed_intents(seed)
    titles = [INTENT_MAP[m.intent_id].title for m in intents.matches]
    metadata = {k: config[k] for k in ("epoch", "eeg_optional", "paired_analysis", "bandpass", "fnirs", "fnirs_advanced", "signal_methods") if config.get(k)}
    if "add_methods" in patch or "remove_methods" in patch:
        metadata["seed_intents"] = _changed_intents(seed, patch)
        titles = [INTENT_MAP[k].title for k in metadata["seed_intents"]]
        for key in patch.get("add_methods", []):
            if key.startswith("fnirs.") and key != "fnirs.basic":
                metadata.setdefault("fnirs_advanced", {}).setdefault(key.split(".")[1], {})
        for key in patch.get("remove_methods", []):
            if key.startswith("fnirs."):
                metadata.get("fnirs_advanced", {}).pop(key.split(".")[1], None)
    methods = metadata.get("signal_methods", {})
    if not isinstance(methods, dict):
        raise ValueError("signal_methods 必须为专项参数对象")
    if ("external_validate" in methods) != (external_model is not None):
        raise ValueError("仅外部验证方案需要重新指定 --external-model，执行时另用 --trust-model 授权")
    if external_model is not None:
        metadata["external_model_path"] = str(Path(external_model).expanduser().resolve(strict=True))
    if config["needs_labels"] != bool(labels):
        raise ValueError("队列标签输入与种子不匹配，请仅为需要标签的方案指定 --labels")
    if labels:
        metadata.update(cohort_labels_path=str(Path(labels).resolve(strict=True)),
                        cohort_label_column=config["cohort_label_column"])
    base = AnalysisRequest(request_id=seed["code"], goal="、".join(titles), signals=[],
                           metadata=metadata, seed=config["seed"],
                           constraints={"abort_on_ambiguous": config["abort_on_ambiguous"]})
    request = append_request({"request": base.to_dict()}, Path(data))
    align(request, seed, **alignment)
    pairs = _validate_pairs(request)
    if "max_t" in (metadata.get("eeg_optional") or {}) and (pairs or 0) < 2:
        raise ValueError("配对 max-T 至少需要两名受试者")
    seen = {}
    for rec in request.signals:
        if Path(rec.path).is_file():
            digest = file_sha256(rec.path)
            if digest in seen:
                raise ValueError(f"{rec.signal_id}: 与 {seen[digest]} 的信号文件重复")
            seen[digest] = rec.signal_id
    if config["paired_analysis"]:
        for rec in request.signals:
            if not (rec.modality_hint or rec.metadata.get("modality")):
                raise ValueError(f"{rec.signal_id}: 配对记录需要明确的 modality_hint")
    return request


def reuse(engine, seed, data, out=None, changes=None, labels=None, *, review=None,
          external_model=None, trusted_model_paths=None, **alignment):
    report = alignment.setdefault("report", {})
    request = request_for(seed, data, changes, labels, external_model=external_model, **alignment)
    if out is not None:
        return engine.run(request, workdir=out, _seed=seed, _changed=bool(changes),
                          trusted_model_paths=trusted_model_paths, _label_report=report, _review=review)
    snapshot = pinned_rules(engine.rule_store, seed)
    plan, dataset, _ = engine.plan_only(request, run_id=seed["code"], snapshot=snapshot,
                                        record_conflicts=False, protocol=seed)
    result = bind(plan, dataset, request, snapshot, seed["code"], seed=seed, changed=bool(changes))
    if review:
        from .provenance import collect_run_provenance
        provenance, _ = collect_run_provenance(request, dataset, snapshot.version, snapshot.hash)
        plan.metadata["label_alignment"] = report
        review(result, request, provenance, plan)
    return result


def publish(root, seed):
    path = root / (seed["code"] + ".biosig.json")
    atomic_write_json(path, validate(seed))
    try:
        SeedStore().register(seed)
    except (OSError, PersistenceError, ValueError) as exc:
        # The per-run portable copy remains usable on read-only/shared hosts.
        warnings.warn(f"本地种子库登记失败，请直接使用 {path}: {exc}", RuntimeWarning)
    return path


def from_run(engine, root):
    """Export from an old successful run without editing its files."""
    from .orchestrator import _plan_from_dict
    from .provenance import collect_run_provenance
    from .reproduction import _check_reference, replay_settings

    root = root.resolve()
    state = engine._read_state(root)
    _check_reference(root, state, require_same_execution=False)
    if state.get("analysis_seed", {}).get("protocol", {}).get("label_contract"):
        return validate(state["analysis_seed"])
    request = AnalysisRequest.from_dict(state["request"])
    snapshot, route = replay_settings(engine.rule_store, state, state["run_id"], state["started_at"])
    _, dataset, _ = engine.plan_only(request, run_id=route, snapshot=snapshot, record_conflicts=False)
    current, _ = collect_run_provenance(request, dataset, snapshot.version, snapshot.hash)
    if current["inputs"] != state["provenance"]["inputs"]:
        raise ValueError("基准输入或标注已改变，不能提取历史方案")
    return validate(bind(_plan_from_dict(state["plan"]), dataset, request, snapshot, route))
