"""Append records to a baseline study while enforcing its analysis protocol."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import fields
import json
from pathlib import Path

from .contracts import AnalysisRequest, SignalRecord, checksum, utc_now
from .fnirs_scope import optical_profile
from .paired import is_paired_request
from .persistence import open_resume_directory
from .planner import _source_signal_map
from .provenance import collect_run_provenance
from .reproduction import _check_reference, execution_identity, replay_settings


class ExtensionError(ValueError):
    pass


def _task(record: SignalRecord) -> str:
    return str(record.metadata.get("task") or "").strip().lower()


def _subject(record: SignalRecord) -> str:
    return str(record.metadata.get("subject_id") or "").strip()


def append_request(reference: dict, additions: Path) -> AnalysisRequest:
    extra = json.loads(additions.read_text(encoding="utf-8-sig"))
    if not isinstance(extra, dict) or set(extra) != {"signals"} or not isinstance(extra["signals"], list) or not extra["signals"]:
        raise ExtensionError("新增清单只接受非空 signals 数组，不能改动基准目标、参数或种子")
    allowed = {f.name for f in fields(SignalRecord)}
    request = AnalysisRequest.from_dict(reference["request"])
    ids = {rec.signal_id for rec in request.signals}
    paths = {Path(rec.path).resolve() for rec in request.signals}
    for row in extra["signals"]:
        if not isinstance(row, dict) or set(row) - allowed or not isinstance(row.get("metadata", {}), dict):
            raise ExtensionError("新增记录含未知字段或 metadata 格式不正确")
        sid = row.get("signal_id")
        if not isinstance(sid, str) or not sid.strip() or sid in ids or any(c in sid for c in "/\\:"):
            raise ExtensionError(f"新增 signal_id 缺失、无效或重复: {sid!r}")
        if not isinstance(row.get("path"), str) or not row["path"].strip():
            raise ExtensionError(f"{sid}: 缺少 path")
        path = (additions.resolve().parent / row["path"]).resolve(strict=True)
        if path in paths:
            raise ExtensionError(f"{sid}: 记录路径重复，不能把同一文件重复计入样本")
        ids.add(sid)
        paths.add(path)
        row["path"] = str(path)
    request.signals.extend(AnalysisRequest.from_dict(extra).signals)
    return request


def _validate_pairs(request: AnalysisRequest) -> int | None:
    options = request.metadata.get("eeg_optional") or {}
    contrast = (options.get("max_t") or {}).get("contrast")
    if not contrast and not is_paired_request(request) and not request.metadata.get("paired_analysis"):
        return None
    expected = Counter(str(t).strip().lower() for t in (contrast or ["background", "arithmetic"]))
    pairs = defaultdict(Counter)
    for rec in request.signals:
        if (rec.modality_hint or rec.metadata.get("modality") or "EEG").upper() != "EEG":
            continue
        subject = _subject(rec)
        if not subject:
            raise ExtensionError(f"{rec.signal_id}: 配对分析缺少 subject_id")
        pairs[subject][_task(rec)] += 1
    for subject, tasks in pairs.items():
        if tasks != expected:
            raise ExtensionError(f"{subject}: 配对缺失或重复，每个条件须恰好一条 {list(expected)}，实际 {dict(tasks)}")
    return len(pairs)


def _routes(plan):
    """Describe each record's graph independently of step numbers and cohort size."""
    sources = _source_signal_map(plan)
    local = defaultdict(list)
    shared = []
    slots = {}
    for step in plan.steps:
        origins = sources[step.step_id]
        grouped = (len(origins) != 1 or step.capability in {"bundle.collect", "report.export"}
                   or step.params.get("cohort"))
        target = shared if grouped else local[next(iter(origins))]
        slots[step.step_id] = ("group" if grouped else "record", len(target))
        edges = []
        for name, ref in step.inputs.items():
            if ref.startswith("source:"):
                edges.append((name, "source"))
            else:
                producer, port = ref.split(".", 1)
                variable = step.capability == "bundle.collect" or step.params.get("cohort")
                edges.append(("*" if variable else name, *slots[producer], port))
        params = dict(step.params)
        if step.capability.startswith("viz.") and params.get("name") in origins:
            params["name"] = "{signal_id}"
        if step.capability in {"tf.welch", "tf.multitaper"}:
            params.pop("nperseg", None)  # resolved from the original measured window below
        signature = (step.capability, params, step.optional, step.on_failure, sorted(set(edges)))
        target.append((step, signature))
    return local, shared


def _same_steps(old, new, label):
    if len(old) != len(new):
        raise ExtensionError(f"{label}: 分析步骤数量变化 {len(old)} → {len(new)}")
    for (_, left), (_, right) in zip(old, new):
        if checksum(left) != checksum(right):
            raise ExtensionError(f"{label}: 步骤、参数或依赖变化 {left[0]} → {right[0]}")


def restore_extension(plan, reference: dict) -> None:
    """Reapply only verified window lengths when reproducing or resuming an extension."""
    info = reference["plan"].get("metadata", {}).get("extension")
    if not info:
        return
    for step in plan.steps:
        if step.step_id in info["windows"]:
            step.params["nperseg"] = info["windows"][step.step_id]
            step.dedupe_key = None
    plan.metadata["extension"] = info


def bind_extension(reference: dict, original, request, plan, dataset, provenance) -> dict:
    old = {rec["signal_id"] for rec in reference["request"]["signals"]}
    records = {rec.signal_id: rec for rec in request.signals}
    signals = {sig.signal_id: sig for sig in dataset.signals}
    if len(signals) != len(dataset.signals) or signals.keys() != records.keys():
        raise ExtensionError("扩展分析需要每项对应一个独立信号，请先拆分多流文件或目录")
    paired_count = _validate_pairs(request)
    prior = {entry["signal_id"]: entry for entry in reference["provenance"]["inputs"]}
    seen = {}
    entries = {row["signal_id"]: row for row in provenance["inputs"]}
    for sid in records:
        row = entries[sid]
        if not row["source_available"] or not row["files"] or not all(f["available"] for f in row["files"]):
            raise ExtensionError(f"{sid}: 无法核验输入文件")
        if sid in old and row != prior.get(sid):
            raise ExtensionError(f"{sid}: 基准数据或标注已改变，请另建基准")
        digest = row["input_sha256"]
        if sid not in old and digest in seen:
            raise ExtensionError(f"{sid}: 文件内容与 {seen[digest]} 重复")
        seen[digest] = sid

    profiles = defaultdict(list)
    matches = {}
    for sid, rec in records.items():
        sig = signals[sid]
        optical = optical_profile(sig)["acquisition_sha256"] if sig.modality == "FNIRS" else None
        profile = (sig.modality, sig.sfreq, tuple(sig.ch_names), sig.units, _task(rec), optical)
        if sid in old:
            profiles[profile].append(sid)
            continue
        if paired_count and sig.modality == "EEG" and not (rec.modality_hint or rec.metadata.get("modality")):
            raise ExtensionError(f"{sid}: 配对记录需声明 modality_hint 为 EEG")
        if profile not in profiles:
            closest = min(profiles, key=lambda item: sum(a != b for a, b in zip(item, profile)))
            fields = ("模态", "采样率", "通道顺序", "单位", "任务", "光学层级、源探、波长、光程或处理历史")
            differences = [f"{name} 基准 {a!r}，新增 {b!r}"
                           for name, a, b in zip(fields, closest, profile) if a != b]
            raise ExtensionError(f"{sid}: " + "；".join(differences))
        matches[sid] = profiles[profile]

    before, old_group = _routes(original)
    after, new_group = _routes(plan)
    _same_steps(old_group, new_group, "汇总与报告")
    if set(before) != old or set(after) != set(records):
        raise ExtensionError("部分记录没有独立分析步骤")

    def window(step, sid):
        # Resolve defaults from the baseline length, never the new cohort minimum.
        length = signals[sid].n_samples
        return min(length, int(step.params.get("nperseg", 1024)))

    templates = {}
    windows = {}
    for sid, rec in records.items():
        sig = signals[sid]
        if sid in old:
            source = sid
        else:
            candidates = matches[sid]
            if any(_subject(records[c]) for c in candidates) and not _subject(rec):
                raise ExtensionError(f"{sid}: 缺少 subject_id")
            recipes = {
                checksum([(signature, window(st, candidate) if st.capability in {"tf.welch", "tf.multitaper"} else None)
                          for st, signature in before[candidate]])
                for candidate in candidates
            }
            if len(recipes) > 1:
                raise ExtensionError(f"{sid}: 同类基准记录的流程或频谱窗口不一致，无法唯一确定模板")
            source = candidates[0]
            if any(st.capability in {"epoch.events", "fnirs.block", "fnirs.glm", "fnirs.activation"}
                   for st, _ in before[source]):
                labels = {event.label for event in sig.events}
                if not labels or labels != {event.label for event in signals[source].events}:
                    raise ExtensionError(f"{sid}: 事件标签与基准不一致")
            templates[sid] = source
        _same_steps(before[source], after[sid], sid)
        for (base_step, _), (step, _) in zip(before[source], after[sid]):
            if step.capability not in {"tf.welch", "tf.multitaper"}:
                continue
            width = window(base_step, source)
            if width < 1 or sig.n_samples < width:
                raise ExtensionError(f"{sid}: 基准频谱窗需要 {width} 个样本，实际 {sig.n_samples}")
            windows[step.step_id] = width
            step.params["nperseg"] = width
            step.dedupe_key = None
    info = {
        "baseline_run": reference["run_id"], "baseline_sha256": reference["reproduction_sha256"],
        "baseline_records": len(old), "added": list(templates), "total_records": len(records),
        "paired_subjects": paired_count, "template_by_signal": templates, "windows": windows,
        "rules": reference["rules"], "seed": request.seed, "steps": len(plan.steps),
        "inputs_sha256": provenance["inputs_sha256"],
        "environment_changed": (reference["execution"] != execution_identity()
                                or reference["provenance"]["runtime"] != provenance["runtime"]),
    }
    contract = reference.get("analysis_seed", {}).get("protocol", {}).get("label_contract")
    if contract:
        info["label_contract"] = contract
    plan.metadata["extension"] = info
    return info


def extend(engine, source: Path, additions: Path, out: Path | None, trusted_models=None, *, review=None, **alignment):
    from .orchestrator import _plan_from_dict

    source = open_resume_directory(source)
    if out and out.resolve().is_relative_to(source):
        raise ExtensionError("输出目录必须独立于基准目录")
    reference = engine._read_state(source)
    _check_reference(source, reference, require_same_execution=False)
    from .label_alignment import align
    from .seeds import bind, from_run
    request = append_request(reference, additions)
    original = {row["signal_id"] for row in reference["request"]["signals"]}
    seed = reference.get("analysis_seed")
    if not seed or "label_contract" not in seed["protocol"]:
        seed = from_run(engine, source)
        if not reference.get("seed_bound"):
            reference = {**reference, "analysis_seed": seed}
    report = alignment.setdefault("report", {})
    align(request, seed, old=original, **alignment)
    trusted = engine._resume_trusted_model_inputs(reference, trusted_models)
    if out is None:
        snapshot, route = replay_settings(engine.rule_store, reference, "preview", utc_now())
        plan, dataset, _ = engine.plan_only(
            request, run_id=route, snapshot=snapshot, record_conflicts=False,
            protocol=reference.get("analysis_seed") if reference.get("seed_bound") else None,
        )
        provenance, _ = collect_run_provenance(request, dataset, snapshot.version, snapshot.hash)
        info = bind_extension(reference, _plan_from_dict(reference["plan"]), request, plan, dataset, provenance)
        if review:
            if report:
                plan.metadata["label_alignment"] = report
            bound = bind(plan, dataset, request, snapshot, route,
                         seed=reference.get("analysis_seed") if reference.get("seed_bound") else None)
            review(bound, request, provenance, plan)
        return info
    return engine.run(request, workdir=out, fail_fast=reference["config"]["fail_fast"],
                      trusted_model_paths=trusted, _reference=reference, _extend=True, _label_report=report, _review=review)
