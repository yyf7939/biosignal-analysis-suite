"""Label contracts for independent datasets and appended records."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

from .contracts import checksum
from .extension import ExtensionError, _subject, _task, _validate_pairs
from .ingest import load_records
from .persistence import file_sha256


class AlignmentError(ExtensionError):
    def __init__(self, report):
        self.report = report
        super().__init__("\n".join(
            f"{item['signal_id']}: {item['message']}" for item in report["issues"]
        ))


def norm(value):
    return str(value).strip().casefold()


def number(value):
    return str(int(value)) if float(value).is_integer() else str(float(value))


def build_contract(request, dataset, routes):
    records = {r.signal_id: r for r in request.signals}
    design = request.metadata.get("label_contract") or {}
    contract = {
        "condition_key": "task",
        "tasks": sorted({_task(r) for r in request.signals if _task(r)}),
        "alignment": "onset_seconds_from_record_start",
        "pairs": [], "event_rules": [], "aliases": {"tasks": {}, "events": {}, "codes": {}},
        "count": design.get("count", "review"), "order": design.get("order", "review"),
        "cohort_column": request.metadata.get("cohort_label_column", "BBS Score")
                         if request.metadata.get("cohort_labels_path") else None,
    }
    if design.get("aliases"):
        contract["aliases"] = _parse_map(design["aliases"], None)
    for key in ("count", "order"):
        if contract[key] not in {"fixed", "review", "variable"}:
            raise ValueError(f"label_contract.{key} 只能是 fixed、review 或 variable")
    from .paired import is_paired_request
    contrast = ((request.metadata.get("eeg_optional") or {}).get("max_t") or {}).get("contrast")
    if contrast or is_paired_request(request) or request.metadata.get("paired_analysis"):
        contract["pairs"] = list(contrast or ["background", "arithmetic"])
    groups = defaultdict(list)
    for signal in dataset.signals:
        if not any(s.capability in {"epoch.events", "fnirs.block", "fnirs.glm", "fnirs.activation"}
                   for s, _ in routes.get(signal.signal_id, [])):
            continue
        rec = records.get(signal.signal_id)
        groups[(signal.modality, _task(rec) if rec else "")].append(signal.events)
    for (modality, task), batches in sorted(groups.items()):
        sequences = [[str(e.label) for e in sorted(events, key=lambda e: e.onset)] for events in batches]
        labels = sorted({label for seq in sequences for label in seq})
        counts = [Counter(seq) for seq in sequences]
        intervals = {label: [min(c[label] for c in counts), max(c[label] for c in counts)] for label in labels}
        orders = {checksum(seq) for seq in sequences}
        codes = defaultdict(set)
        for events in batches:
            for event in events:
                if event.value is not None and math.isfinite(float(event.value)):
                    codes[number(event.value)].add(str(event.label))
        if contract["order"] == "fixed" and len(orders) != 1:
            raise ValueError(f"{task}: 基准事件顺序并不固定")
        if contract["count"] == "fixed" and any(lo != hi for lo, hi in intervals.values()):
            raise ValueError(f"{task}: 基准事件数并不固定")
        contract["event_rules"].append({
            "modality": modality, "task": task, "labels": labels, "counts": intervals,
            "order_sha256": next(iter(orders)) if len(orders) == 1 else None,
            "codes": {k: next(iter(v)) for k, v in codes.items() if len(v) == 1},
        })
    return contract


def _json_file(path):
    def unique(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError(f"重复字段 {k}")
            result[k] = v
        return result
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def _mapping(path, seed):
    return _parse_map(_json_file(path) if path else {}, seed)


def _parse_map(data, seed):
    if not isinstance(data, dict) or set(data) - {"tasks", "events", "codes", "seed"}:
        raise ValueError("映射文件仅接受 seed、tasks、events、codes")
    if "seed" in data and data["seed"] != seed:
        raise ValueError("确认的标签映射属于其他分析种子")
    output = {}
    for key in ("tasks", "events", "codes"):
        raw = data.get(key, {})
        if not isinstance(raw, dict):
            raise ValueError(f"映射 {key} 应为对象")
        output[key] = {}
        for name, value in raw.items():
            if not norm(name) or not isinstance(value, str) or not norm(value) or norm(name) in output[key]:
                raise ValueError(f"{key}: 标签为空、重复或目标无效")
            output[key][norm(name)] = value
    return output


def _references(path, ids):
    if not path:
        return {}
    rows = _json_file(path)["signals"]
    result = {r["signal_id"]: r for r in rows}
    if len(rows) != len(result) or set(result) != ids:
        raise ValueError("独立标注的 signal_id 有重复、缺失或多余项")
    for sid, row in result.items():
        if not any(key in row for key in ("task", "subject_id", "events")):
            raise ValueError(f"{sid}: 独立标注缺少核对字段")
    return result


_SYNONYMS = ({"background", "rest", "resting", "静息", "背景"},
             {"arithmetic", "math", "mental arithmetic", "心算"},
             {"left", "左", "左手"}, {"right", "右", "右手"})


def _suggest(actual, expected, aliases):
    if norm(actual) in aliases:
        return _canonical(actual, expected, aliases)
    options = [x for x in expected if any(norm(x) in group and norm(actual) in group for group in _SYNONYMS)]
    return options[0] if len(options) == 1 else None


def _canonical(raw, expected, mapping):
    name = norm(raw)
    target = norm(mapping.get(name, name))
    matches = [v for v in expected if norm(v) == target]
    if len(matches) == 1:
        return matches[0]
    return raw if raw in matches else None


def align(request, seed, *, old=(), label_map=None, reference=None, confirm=None, report=None):
    """Validate before allocating an output directory. Confirmations bind to these inputs."""
    report = report if report is not None else {}
    protocol = seed["protocol"]
    contract = protocol.get("label_contract")
    code = seed["code"]
    incoming = [r for r in request.signals if r.signal_id not in old]
    report.update(seed=code, status="ok", records=len(incoming), issues=[], normalized=[],
                  suggestions={}, independent_reference=bool(reference), limitations=[
                      "仅校验提供的字段。标签与真实刺激是否一致需要独立实验记录。"
                  ])

    def issue(kind, message, level="error", rec=None):
        report["issues"].append({"level": level, "kind": kind, "message": message,
                                 "signal_id": rec.signal_id if rec else "dataset",
                                 "file": Path(rec.path).name if rec else None})

    try:
        aliases = _mapping(label_map, code)
        refs = _references(reference, {r.signal_id for r in incoming})
        if reference:
            report["reference_sha256"] = file_sha256(Path(reference))
            report["reference_fields"] = {
                sid: sorted({"task", "subject_id", "events"}.intersection(row)) for sid, row in refs.items()
            }
    except (KeyError, TypeError, ValueError, OSError) as exc:
        issue("invalid_input", str(exc))
        report["status"] = "error"
        raise AlignmentError(report) from exc
    if not contract:
        report["limitations"].append("旧种子未保存标签契约，无法验证原始事件数量或顺序。")
        contract = {"tasks": sorted({p["input"]["task"] for p in protocol["profiles"] if p["input"]["task"]}),
                    "event_rules": [], "pairs": []}
        if any("event_labels_sha256" in p["input"] for p in protocol["profiles"]):
            issue("legacy_seed", "旧种子缺少事件契约，请先核对原实验记录或从原运行重新导出", "review")
    report["approved_map"] = {"seed": code, **aliases}
    tasks = contract["tasks"]
    inputs = [checksum(request)]
    for rec in incoming:
        sid = rec.signal_id
        meta = rec.metadata
        ref = refs.get(sid, {})
        raw = str(meta.get("task") or "")
        unresolved_task = False
        subject = _subject(rec)
        if subject:
            meta["subject_id"] = subject
        if not raw.strip() and tasks and not any(not p["input"]["task"] for p in protocol["profiles"]):
            issue("missing_task", f"缺少 task，预期条件 {tasks}", rec=rec)
        if raw and tasks:
            task = _canonical(raw, tasks, aliases["tasks"])
            if task is None:
                unresolved_task = True
                hint = _suggest(raw, tasks, contract.get("aliases", {}).get("tasks", {}))
                if hint:
                    report["suggestions"].setdefault("tasks", {})[raw] = hint
                issue("unknown_task", f"条件 {raw!r} 未匹配，预期 {tasks}，请核对映射", "mapping", rec)
            else:
                if task != raw:
                    report["normalized"].append({"signal_id": sid, "task": [raw, task]})
                meta["task"] = task
                if "task" not in ref:
                    tokens = (sid.casefold(), Path(rec.path).stem.casefold())
                    for other in tasks:
                        if other != task and any(re.search(r"(?:^|[_\-.])"+re.escape(other)+r"(?:$|[_\-.])", t) for t in tokens):
                            issue("task_hint", f"记录名提示 {other}，声明为 {task}，请核对实验记录", "review", rec)
                            break
        if not unresolved_task and "task" in ref and norm(ref["task"]) != _task(rec):
            issue("reference_task", f"独立标注条件 {ref['task']} 与输入 {_task(rec)} 不符", rec=rec)
        if "subject_id" in ref and str(ref["subject_id"]).strip() != subject:
            issue("reference_subject", "独立标注的受试者编号与输入不符", rec=rec)
        if contract["pairs"] and (rec.modality_hint or meta.get("modality") or "EEG").upper() == "EEG" and not subject:
            issue("subject", "配对记录缺少 subject_id", rec=rec)
        inputs.append([sid, subject, _task(rec), file_sha256(rec.path) if Path(rec.path).is_file() else None])
        modality = (rec.modality_hint or meta.get("modality") or "").upper()
        if modality in {"FNIR", "功能性近红外", "功能性近红外光谱", "功能近红外"}:
            modality = "FNIRS"
        rules = [r for r in contract["event_rules"]
                 if r["task"] == _task(rec) and (not modality or r["modality"] == modality)]
        if not rules and "events" not in ref:
            continue
        try:
            loaded, _ = load_records(rec)
        except (ValueError, OSError, RuntimeError, TypeError) as exc:
            issue("events_read", str(exc), rec=rec)
            continue
        if len(loaded) != 1:
            issue("ambiguous", "事件核对要求每项对应一个信号", rec=rec)
            continue
        signal = loaded[0]
        if signal.modality == "FNIRS":
            rules = [r for r in rules if r["modality"] == "FNIRS"]
        elif not modality and signal.modality in {"EEG", "EMG", "ECG"}:
            rules = [r for r in rules if r["modality"] == signal.modality]
        if not rules and "events" not in ref:
            continue
        rates = sorted({p["input"]["sfreq"] for p in protocol["profiles"]
                        if p["input"]["task"] == _task(rec) and p["input"]["modality"] == signal.modality})
        if rates and signal.sfreq not in rates:
            issue("sampling_rate", f"采样率不匹配，基准 {rates} Hz，实际 {signal.sfreq:g} Hz", rec=rec)
            continue
        inputs[-1].append(checksum(signal.events))
        if len(rules) > 1:
            issue("ambiguous", "请指定事件记录的模态", rec=rec)
            continue
        _events(rec, signal, rules[0] if rules else None, aliases, contract, ref, report, issue)
    if not any(x["kind"] == "unknown_task" for x in report["issues"]):
        try:
            _validate_pairs(request)
        except ExtensionError as exc:
            issue("pairing", str(exc))
    if request.metadata.get("cohort_labels_path"):
        _cohort(request, report, issue)
    levels = {i["level"] for i in report["issues"]}
    if "error" in levels:
        report["status"] = "error"
    elif "mapping" in levels:
        report["status"] = "needs_mapping"
    elif "review" in levels:
        token = checksum([code, inputs, refs, aliases, report.get("cohort"), report["issues"]])
        if token != confirm:
            report.update(status="needs_confirmation", confirmation_token=token)
        else:
            report.update(status="confirmed", confirmed=token)
    if report["status"] not in {"ok", "confirmed"}:
        raise AlignmentError(report)
    return report


def _events(rec, signal, rule, aliases, contract, ref, report, issue):
    events = signal.events
    source_events = checksum(events)
    if any(type(value) not in (int, float) for e in events for value in (e.onset, e.duration)):
        issue("invalid_time", "事件 onset 和 duration 必须为以秒计的数值", rec=rec)
        return
    if any(not math.isfinite(float(e.onset)) or not math.isfinite(float(e.duration))
           or e.onset < 0 or e.onset >= signal.duration_s or e.duration < 0
           or e.onset + e.duration > signal.duration_s + 1e-9 for e in events):
        issue("out_of_bounds", f"事件时间越界，记录长度 {signal.duration_s:g} 秒", rec=rec)
        return
    ordered = sorted(events, key=lambda e: e.onset)
    changed = ordered != events
    if changed:
        report["normalized"].append({"signal_id": rec.signal_id, "sorted_by": "onset"})
    unknown = set()
    if rule:
        labels = rule["labels"]
        replacements = Counter()
        for ev in ordered:
            if not isinstance(ev.label, (str, int, float)) or not norm(ev.label):
                issue("invalid_label", f"{ev.onset:g}s 事件标签为空或无效", rec=rec)
                return
            original = str(ev.label)
            target = _canonical(original, labels, aliases["events"])
            if target is None:
                unknown.add(original)
                continue
            if ev.label != target:
                replacements[(original, target)] += 1
                ev.label = target
                changed = True
            if rule["codes"]:
                if type(ev.value) not in (int, float) or not math.isfinite(float(ev.value)):
                    issue("code_missing", f"{ev.onset:g}s 缺少必要数字编码", rec=rec)
                    continue
                code = number(ev.value)
                meaning = aliases["codes"].get(code, rule["codes"].get(code))
                if meaning != target:
                    candidate = contract.get("aliases", {}).get("codes", {}).get(code)
                    if candidate == target:
                        report["suggestions"].setdefault("codes", {})[code] = candidate
                    issue("code_mismatch", f"{ev.onset:g}s 编码 {code} 预期 {meaning!r}，实际 {target!r}",
                          "mapping", rec)
        for (before, after), count in replacements.items():
            report["normalized"].append({"signal_id": rec.signal_id, "event": [before, after], "count": count})
        counts = Counter(e.label for e in ordered)
        missing = sorted(set(labels) - counts.keys())
        if not ordered:
            issue("no_events", f"缺少事件，预期 {labels}", rec=rec)
        elif unknown:
            for name in sorted(unknown):
                suggestion = _suggest(name, labels, contract.get("aliases", {}).get("events", {}))
                if suggestion:
                    report["suggestions"].setdefault("events", {})[name] = suggestion
            issue("unknown_event", f"预期标签 {labels}，实际 {sorted(counts)}，未知 {sorted(unknown)}，缺少 {missing}",
                  "mapping", rec)
        elif missing:
            issue("missing_class", f"缺少必要事件类别 {missing}，实际 {dict(counts)}", rec=rec)
        else:
            bad = {name: counts[name] for name, (lo, hi) in rule["counts"].items() if not lo <= counts[name] <= hi}
            if bad and contract["count"] != "variable":
                issue("count", f"事件数量偏离基准范围 {rule['counts']}，实际 {dict(counts)}",
                      "error" if contract["count"] == "fixed" else "review", rec)
            order = rule["order_sha256"]
            if order and checksum([e.label for e in ordered]) != order and contract["order"] != "variable":
                issue("order", "按发生时间排列的事件标签序列与基准不一致",
                      "error" if contract["order"] == "fixed" else "review", rec)
    if "events" in ref and not unknown:
        try:
            if not isinstance(ref["events"], list):
                raise ValueError("events 应为数组")
            expected = sorted(ref["events"], key=lambda x: float(x["onset"]))
            if len(expected) != len(ordered):
                issue("reference_count", f"独立标注 {len(expected)} 条，信号事件 {len(ordered)} 条", rec=rec)
            for i, (e, row) in enumerate(zip(ordered, expected), 1):
                t = float(row["onset"])
                if not math.isfinite(t) or abs(t - e.onset) * signal.sfreq > 0.5 or norm(row["label"]) != norm(e.label):
                    issue("reference_event", f"第 {i} 个事件与独立标注不符，预期 {t:g}s {row['label']}，"
                          f"实际 {e.onset:g}s {e.label}", rec=rec)
                    break
        except (TypeError, ValueError, KeyError) as exc:
            issue("reference_format", f"独立标注格式不正确 {exc}", rec=rec)
    if changed:
        # Only carry an override for records that actually need one. The original
        # files are never rewritten, and the normalized events survive replay.
        if signal.modality == "FNIRS":
            # Preserve file/request agreement on event times, duration and values.
            # The reviewed label mapping applies only to this exact event stream.
            rec.metadata["fnirs_event_labels"] = {"source": source_events,
                                                   "labels": [e.label for e in events]}
        else:
            rec.events = ordered


def _cohort(request, report, issue):
    from .capabilities.ml import _normalize_subject, _read_labels
    from .contracts import SkipStep
    path = Path(request.metadata["cohort_labels_path"])
    try:
        labels, column = _read_labels(path, request.metadata.get("cohort_label_column", "BBS Score"))
        subjects = set()
        for rec in request.signals:
            if not _subject(rec):
                issue("subject", "队列记录缺少 subject_id", rec=rec)
            else:
                subjects.add(_normalize_subject(_subject(rec)))
        missing = sorted(subjects - labels.keys())
        if missing:
            issue("unmatched", f"外部标签列 {column} 缺少受试者 {missing}")
        report["cohort"] = {"column": column, "subjects": len(subjects),
                            "unused_labels": len(labels.keys() - subjects), "sha256": file_sha256(path)}
    except (SkipStep, ValueError, OSError) as exc:
        issue("cohort", str(exc))
