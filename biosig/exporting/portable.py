"""Project a verified selection onto anonymous input roles and stable step names."""
from __future__ import annotations

from collections import defaultdict
from pathlib import PurePosixPath, PureWindowsPath

from ..contracts import checksum

_EVENTS = {"epoch.events", "fnirs.block", "fnirs.glm", "fnirs.activation"}
_PRIVATE_KEYS = {"path", "source_path", "model_path", "external_model_path", "labels_path", "workdir", "out",
                 "subject_id", "patient_id", "request_metadata", "fnirs_event_labels",
                 "__array_ref__", "credentials", "access_token", "password"}


def _portable(value):
    """Do not let unresolved references or private paths become portable config."""
    if isinstance(value, dict):
        if _PRIVATE_KEYS.intersection(map(str.lower, value)):
            raise ValueError("所选步骤包含未解析的引用、文件位置或个人字段，不能直接固化")
        for name, item in value.items():
            _portable(name)
            _portable(item)
    elif isinstance(value, list):
        for item in value:
            _portable(item)
    elif isinstance(value, str):
        p = PureWindowsPath(value)
        if p.drive or p.root or ".." in p.parts or PurePosixPath(value).is_absolute() or "://" in value:
            raise ValueError("固定参数中出现外部路径或地址，请检查所选步骤")


def _needs(step):
    cap, cfg = step["capability"], step["params"].get("config", {})
    if cap == "fnirs.physio":
        return {"physio.sfreq", "physio.time_origin_s", *("physio." + v for v in cfg.get("regressors", []))}
    if cap in {"fnirs.synchrony", "fnirs.multimodal"}:
        return {"subject_id", "alignment.pair_id", "alignment.clock_id", "alignment.start_s"}
    if cap == "fnirs.compare":
        return {"subject_id", cfg.get("field", "group")}
    if cap == "stats.max_t":
        return {"subject_id", "task"}
    return set()


def _role(state, sid, alias, needs, events):
    record = next(r for r in state["request"]["signals"] if r["signal_id"] == sid)
    task = str(record.get("metadata", {}).get("task") or "").strip().lower()
    qc = [s for s in state["plan"]["steps"] if s["capability"] == "qc.signal_quality"
          and s["inputs"].get("signal") == "source:" + sid]
    if len(qc) != 1:
        raise ValueError(f"{alias} 无法唯一确定质控输入")
    raw = state["manifest"]["artifacts"][qc[0]["step_id"] + ".signal"]["summary"]
    if raw.get("signal_id") != sid or not raw.get("ch_names") or not raw.get("sfreq"):
        raise ValueError(f"{alias} 缺少历史通道或采样信息")
    role = {k: raw[k] for k in ("modality", "sfreq", "units", "ch_names")}
    role.update(signal_id=alias, task=task, metadata_required=sorted(needs))
    # Use only the relevant acquisition/label hashes. Never copy the seed itself.
    if events or role["modality"] == "FNIRS":
        profiles = state.get("analysis_seed", {}).get("protocol", {}).get("profiles", [])
        matches = []
        for item in profiles:
            p = item["input"]
            if (p.get("task", "") == task and p.get("channels") == role["ch_names"]
                    and all(p.get(k) == role[k] for k in ("modality", "sfreq", "units"))):
                matches.append(p)
        if role["modality"] == "FNIRS":
            optical = {p["fnirs"]["acquisition_sha256"]: p["fnirs"]["kind"]
                       for p in matches if p.get("fnirs")}
            if len(optical) != 1:
                raise ValueError(f"{alias} 无法唯一核验光学采集条件")
            digest, kind = next(iter(optical.items()))
            role["fnirs"] = {"kind": kind, "acquisition_sha256": digest}
        if events:
            hashes = {p["event_labels_sha256"] for p in matches if "event_labels_sha256" in p}
            labels = record.get("events") or []
            if not hashes and labels:
                hashes.add(checksum(sorted({str(e["label"]) for e in labels})))
            if len(hashes) != 1:
                raise ValueError(f"{alias} 无法唯一核验事件标签集合")
            role["event_labels_sha256"] = next(iter(hashes))
    _portable(role)
    return role


def project(state, selection, *, figures=False, report=False):
    """Keep input order, including cohort port order. Never sort variadic inputs."""
    names = {sid: f"s{i}" for i, sid in enumerate(selection["sources"], 1)}
    steps, config, origins, ids = [], {}, {}, {}
    needs, events = defaultdict(set), set()
    for i, step in enumerate(selection["steps"], 1):
        old, cap, key = step["step_id"], step["capability"], f"t{i}"
        refs, sources = {}, set()
        for pos, (port, ref) in enumerate(step["inputs"].items()):
            if ref.startswith("source:"):
                sid = ref[7:]
                sources.add(sid)
                target = "source:" + names[sid]
            else:
                parent, output = ref.split(".", 1)
                sources.update(origins[parent])
                target = ids[parent] + "." + output
            # Dynamic collectors use step names as input keys in the parent run.
            # Only their order and values matter to the numerical consumer.
            if cap == "bundle.collect":
                port = f"part_{pos}"
            refs[port] = target
        for sid in sources:
            needs[sid].update(_needs(step))
        if cap in _EVENTS:
            events.update(sources)
        origins[old], ids[old] = sources, key
        params = step["params"]
        if cap == "fusion.multimodal" and params.get("synchronized"):
            # The adapter validates the recording prefix of each feature block's sample IDs.
            # Preserve port order while replacing the original IDs with the fixed input roles.
            signals = params.get("signal_ids")
            if (not isinstance(signals, list) or not all(isinstance(s, str) for s in signals)
                    or len(signals) != len(sources) or set(signals) != sources
                    or len(refs) != len(signals)):
                raise ValueError("多模态融合的信号编号与来源无法一一对应")
            for index, sid in enumerate(signals):
                parent = step["inputs"].get(f"features_{index}", "").partition(".")[0]
                if origins.get(parent) != {sid}:
                    raise ValueError("多模态融合的特征端口与声明的信号顺序不一致")
            params = {**params, "signal_ids": [names[sid] for sid in signals]}
        _portable(params)
        config[key] = params
        steps.append(dict(step_id=key, capability=cap, inputs=refs))
    outputs = []
    for row in selection["outputs"]:
        key, port, metric = ids[row["step"]], row["port"], row["metric"]
        name = f"{key}.{port}" + (f".{metric}" if metric else "")
        outputs.append(dict(id=name, step=key, port=port, metric=metric, capability=row["capability"],
                            sources=[names[s] for s in row["sources"]]))
    sources = [_role(state, sid, alias, needs[sid], sid in events) for sid, alias in names.items()]
    pipeline = dict(schema="biosig.fixed/1", sources=sources, steps=steps, outputs=outputs,
                    seed=state["provenance"]["random_seed"], figures=figures, report=report)
    _portable(pipeline)
    return pipeline, config
