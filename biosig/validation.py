"""Leakage-aware split planning shared by ML, DL, and spatial evaluation.

The planner is intentionally independent of the orchestrator.  A capability
can infer a split policy from ``FeatureSet.groups`` / metadata or from
``Epochs.sample_ids`` / metadata, or a caller can force one of
``group``, ``time``, or ``independent``.

Two rules are non-negotiable:

* group/session splits never put the same group in both train and test, including
  nested inner splits;
* time splits never put overlapping original windows in train and test, and use
  an explicit gap between the two sides.

When the requested information is absent, the planner falls back to independent
folds only when there is no grouping/temporal requirement.  Explicit group/time
requests, malformed/empty group labels, and unmappable multi-subject data return
``mode="unverifiable"``; callers must skip rather than run ordinary CV and
deliver its scores.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class SplitError(ValueError):
    """Raised when a requested split cannot be constructed."""


@dataclass
class SplitSpec:
    mode: str
    groups: np.ndarray | None
    group_kind: str | None
    sessions: np.ndarray | None
    intervals: np.ndarray | None
    sample_ids: list[str]
    n_samples: int
    reason: str
    leakage_status: str
    subject_count: int
    session_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Fold:
    train: np.ndarray
    test: np.ndarray
    detail: dict[str, Any]

    def __iter__(self):
        yield self.train
        yield self.test


@dataclass
class InnerPlan:
    folds: list[tuple[np.ndarray, np.ndarray]]
    strategy: str
    leakage_status: str
    details: list[dict[str, Any]]


_SUBJECT_RE = re.compile(r"sub(?:ject)?[\s_-]*(\d+)", re.IGNORECASE)
_SESSION_RE = re.compile(r"ses(?:sion)?[\s_-]*(\d+)", re.IGNORECASE)
_EVENT_RE = re.compile(r"event@([-+]?\d+(?:\.\d+)?)s", re.IGNORECASE)
_TAIL_TIME_RE = re.compile(r":([-+]?\d+(?:\.\d+)?)s$")
FEATURE_METADATA_KEYS = (
    "subject_id",
    "participant_id",
    "subject_ids",
    "session_id",
    "session_ids",
    "groups",
    "window_s",
    "overlap",
    "start_samples",
    "start_times_s",
    "intervals_s",
    "window_intervals_s",
    "tmin",
    "tmax",
    "temporal",
)


def _n_samples(data: Any) -> int:
    if hasattr(data, "X"):
        return int(np.asarray(data.X).shape[0])
    if hasattr(data, "n_epochs"):
        return int(data.n_epochs)
    return len(getattr(data, "sample_ids", []) or [])


def _as_string_list(value: Any, n: int) -> list[str] | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=object).reshape(-1)
    if array.size == 1 and n > 1:
        array = np.repeat(array, n)
    if array.size != n:
        return None
    return [str(item) for item in array]


def feature_metadata_from_epochs(epochs: Any) -> tuple[dict[str, Any], np.ndarray | None]:
    """Copy only verifiable identity/window fields from Epochs to a FeatureSet.

    No subject or time value is invented.  A scalar subject/session ID is
    expanded along the existing epoch axis only because it is explicitly
    attached to the whole recording.
    """
    n = int(getattr(epochs, "n_epochs", 0))
    source = dict(getattr(epochs, "metadata", {}) or {})
    metadata: dict[str, Any] = {}
    for key in FEATURE_METADATA_KEYS:
        if key in source and source[key] is not None:
            metadata[key] = source[key]
    sfreq = getattr(epochs, "sfreq", None)
    if sfreq is not None:
        metadata["sfreq"] = float(sfreq)
    subject_ids = _as_string_list(metadata.get("subject_ids"), n)
    if subject_ids is None:
        subject_ids = _as_string_list(metadata.get("subject_id"), n)
    elif "subject_id" not in metadata and len(set(subject_ids)) == 1:
        metadata["subject_id"] = subject_ids[0]
    if subject_ids is not None:
        metadata["subject_ids"] = subject_ids
    session_ids = _as_string_list(metadata.get("session_ids"), n)
    if session_ids is None:
        session_ids = _as_string_list(metadata.get("session_id"), n)
    elif "session_id" not in metadata and len(set(session_ids)) == 1:
        metadata["session_id"] = session_ids[0]
    if session_ids is not None:
        metadata["session_ids"] = session_ids
    groups = None
    if subject_ids is not None:
        groups = np.asarray(subject_ids, dtype=object)
    elif metadata.get("groups") is not None:
        groups = _as_vector(metadata.get("groups"), n, "groups")
    return metadata, groups


def _same_metadata_value(left: Any, right: Any) -> bool:
    if left is None and right is None:
        return True
    try:
        return bool(np.array_equal(np.asarray(left, dtype=object), np.asarray(right, dtype=object)))
    except Exception:
        return left == right


def merge_feature_metadata(left: Any, right: Any) -> tuple[dict[str, Any], np.ndarray | None]:
    """Merge identity/window metadata from two feature blocks.

    Conflicting values are dropped and recorded, never averaged or guessed.
    """
    merged: dict[str, Any] = {"merged": True, "left": left.metadata, "right": right.metadata}
    conflicts: list[str] = []
    for key in (*FEATURE_METADATA_KEYS, "sfreq"):
        left_value = (left.metadata or {}).get(key)
        right_value = (right.metadata or {}).get(key)
        if left_value is None and right_value is None:
            continue
        if left_value is None:
            merged[key] = right_value
        elif right_value is None:
            merged[key] = left_value
        elif _same_metadata_value(left_value, right_value):
            merged[key] = left_value
        else:
            conflicts.append(key)
    if conflicts:
        merged["metadata_conflict"] = conflicts
        if any(key in conflicts for key in ("subject_id", "subject_ids", "session_id", "session_ids", "groups")):
            merged.pop("subject_ids", None)
            merged.pop("subject_id", None)
            merged.pop("session_ids", None)
            merged.pop("session_id", None)
            merged["group_conflict"] = True
    elif "groups" in merged and "subject_ids" not in merged:
        merged["subject_ids"] = list(np.asarray(merged["groups"], dtype=object))
    if left.groups is None:
        groups = right.groups
    elif right.groups is None:
        groups = left.groups
    elif np.array_equal(np.asarray(left.groups, dtype=object), np.asarray(right.groups, dtype=object)):
        groups = left.groups
    else:
        groups = None
        merged["group_conflict"] = True
    if groups is None and merged.get("subject_ids") is not None:
        groups = _as_vector(merged["subject_ids"], left.X.shape[0], "groups")
    if merged.get("group_conflict"):
        groups = None
    return merged, groups


def _metadata(data: Any) -> dict[str, Any]:
    return dict(getattr(data, "metadata", {}) or {})


def _goal(ctx: Any) -> str:
    request = getattr(ctx, "request", None)
    return str(getattr(request, "goal", "") or "").lower()


def _request_metadata(ctx: Any) -> dict[str, Any]:
    request = getattr(ctx, "request", None)
    return dict(getattr(request, "metadata", {}) or {})


def _normalize_subject(value: Any) -> str:
    text = str(value).strip()
    match = _SUBJECT_RE.search(text)
    return f"sub-{int(match.group(1)):02d}" if match else text


def _normalize_session(value: Any) -> str | None:
    text = str(value).strip()
    match = _SESSION_RE.search(text)
    return f"ses-{int(match.group(1)):02d}" if match else None


def _prefix(sample_id: Any) -> str:
    return str(sample_id).split(":", 1)[0].strip()


def _as_vector(value: Any, n: int, name: str) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=object).reshape(-1)
    if array.size == 1 and n > 1:
        array = np.repeat(array, n)
    if array.size != n:
        return None
    return np.asarray([str(item) if item is not None else "" for item in array])


def _infer_groups(metadata: dict[str, Any], sample_ids: list[str], n: int, explicit: Any = None) -> np.ndarray | None:
    for value in (explicit, metadata.get("groups"), metadata.get("subject_ids"), metadata.get("subjects")):
        groups = _as_vector(value, n, "groups")
        if groups is not None and np.any(groups != ""):
            return groups
    scalar = metadata.get("subject_id") or metadata.get("participant_id")
    if scalar is not None:
        groups = np.repeat(_normalize_subject(scalar), n)
        return groups
    if sample_ids:
        prefixes = [_prefix(item) for item in sample_ids]
        if any(_SUBJECT_RE.search(prefix) for prefix in prefixes):
            return np.asarray([_normalize_subject(prefix) for prefix in prefixes], dtype=object)
    return None


def _infer_sessions(metadata: dict[str, Any], sample_ids: list[str], n: int) -> np.ndarray | None:
    for value in (metadata.get("session_ids"), metadata.get("sessions")):
        sessions = _as_vector(value, n, "sessions")
        if sessions is not None and np.any(sessions != ""):
            return sessions
    scalar = metadata.get("session_id")
    if scalar is not None:
        return np.repeat(str(scalar), n)
    if sample_ids:
        prefixes = [_prefix(item) for item in sample_ids]
        if any(_SESSION_RE.search(prefix) for prefix in prefixes):
            return np.asarray([_normalize_session(prefix) or prefix for prefix in prefixes], dtype=object)
    return None


def _interval_matrix(value: Any, n: int) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.ndim == 1 and array.size == 2:
        array = np.tile(array.reshape(1, 2), (n, 1))
    if array.shape != (n, 2):
        return None
    if not np.all(np.isfinite(array)) or np.any(array[:, 1] <= array[:, 0]):
        return None
    return array.astype(float)


def _intervals_from_metadata(metadata: dict[str, Any], sample_ids: list[str], n: int, sfreq: float) -> np.ndarray | None:
    for key in ("intervals_s", "window_intervals_s"):
        intervals = _interval_matrix(metadata.get(key), n)
        if intervals is not None:
            return intervals
    window_s = metadata.get("window_s")
    start_times = metadata.get("start_times_s")
    if start_times is None:
        start_times = metadata.get("window_times_s")
    if window_s is not None and start_times is not None:
        starts = np.asarray(start_times, dtype=float).reshape(-1)
        if starts.size == n and np.all(np.isfinite(starts)):
            return np.column_stack([starts, starts + float(window_s)])
    start_samples = metadata.get("start_samples")
    if window_s is not None and start_samples is not None and sfreq > 0:
        starts = np.asarray(start_samples, dtype=float).reshape(-1) / sfreq
        if starts.size == n and np.all(np.isfinite(starts)):
            return np.column_stack([starts, starts + float(window_s)])
    if not sample_ids:
        return None
    event_onsets: list[float] = []
    for sample_id in sample_ids:
        match = _EVENT_RE.search(str(sample_id))
        if match is None:
            break
        event_onsets.append(float(match.group(1)))
    if len(event_onsets) == n and metadata.get("tmin") is not None and metadata.get("tmax") is not None:
        onsets = np.asarray(event_onsets, dtype=float)
        return np.column_stack([onsets + float(metadata["tmin"]), onsets + float(metadata["tmax"])])
    if window_s is not None:
        starts = []
        for sample_id in sample_ids:
            match = _TAIL_TIME_RE.search(str(sample_id))
            if match is None:
                starts = []
                break
            starts.append(float(match.group(1)))
        if len(starts) == n:
            starts_array = np.asarray(starts, dtype=float)
            return np.column_stack([starts_array, starts_array + float(window_s)])
    return None


def _temporal_hint(ctx: Any, metadata: dict[str, Any], params: dict[str, Any]) -> bool:
    if str(params.get("split_policy", "auto")).lower() == "time":
        return True
    request_metadata = _request_metadata(ctx)
    flags = (
        metadata.get("temporal"),
        metadata.get("time_series"),
        metadata.get("temporal_task"),
        request_metadata.get("temporal"),
        request_metadata.get("time_series"),
    )
    if any(bool(value) for value in flags):
        return True
    task = str(metadata.get("task") or request_metadata.get("task") or "").lower()
    if task in {"forecast", "time_series", "temporal", "prediction_time_series"}:
        return True
    goal = _goal(ctx)
    return any(token in goal for token in ("时序", "时间序列", "连续时间", "forecast", "time series", "temporal"))


def _request_signals(ctx: Any) -> list[Any]:
    request = getattr(ctx, "request", None)
    return list(getattr(request, "signals", []) or [])


def _field(record: Any, name: str) -> Any:
    if isinstance(record, dict):
        return record.get(name)
    return getattr(record, name, None)


def _request_subject_map(ctx: Any) -> tuple[dict[str, str], set[str]]:
    mapping: dict[str, str] = {}
    subjects: set[str] = set()
    for record in _request_signals(ctx):
        signal_id = _field(record, "signal_id")
        metadata = _field(record, "metadata") or {}
        subject = metadata.get("subject_id") if isinstance(metadata, dict) else None
        if subject is None and isinstance(metadata, dict):
            subject = metadata.get("participant_id")
        if subject is None:
            continue
        subject_text = str(subject)
        subjects.add(subject_text)
        if signal_id is not None:
            mapping[str(signal_id)] = subject_text
    return mapping, subjects


def _request_groups(ctx: Any, sample_ids: list[str], n: int) -> tuple[np.ndarray | None, str | None]:
    mapping, subjects = _request_subject_map(ctx)
    if not sample_ids:
        if len(subjects) >= 2:
            return None, "multiple request subjects are declared but no sample-to-signal mapping exists"
        return None, None
    mapped: list[str] = []
    missing = 0
    for sample_id in sample_ids:
        prefix = _prefix(sample_id)
        subject = mapping.get(prefix)
        if subject is None:
            # Some loaders prefix sample IDs with the signal ID plus a suffix.
            candidates = sorted((key for key in mapping if prefix.startswith(key)), key=len, reverse=True)
            if candidates:
                subject = mapping[candidates[0]]
        if subject is None:
            missing += 1
        else:
            mapped.append(subject)
    if missing == 0 and len(mapped) == n:
        return np.asarray(mapped, dtype=object), None
    if mapped:
        return None, "some sample IDs cannot be mapped to request subject IDs"
    if len(subjects) >= 2:
        return None, "multiple request subjects are declared but sample IDs do not map to signal IDs"
    return None, None


def _contains_missing_group(values: np.ndarray | None) -> bool:
    if values is None:
        return False
    for value in np.asarray(values, dtype=object).reshape(-1):
        text = str(value).strip()
        if text == "" or text.lower() in {"none", "nan", "null"}:
            return True
    return False


def _declared_labels_missing(values: Any) -> bool:
    if values is None:
        return False
    array = np.asarray(values, dtype=object).reshape(-1)
    return array.size == 0 or _contains_missing_group(array)


def _unverifiable(n: int, groups, sessions, intervals, sample_ids, metadata, reason: str) -> SplitSpec:
    return SplitSpec(
        mode="unverifiable",
        groups=groups,
        group_kind=None,
        sessions=sessions,
        intervals=intervals,
        sample_ids=sample_ids,
        n_samples=n,
        reason=reason,
        leakage_status="not_verifiable",
        subject_count=len(np.unique(groups)) if groups is not None else 0,
        session_count=len(np.unique(sessions)) if sessions is not None else 0,
        metadata=metadata,
    )


def _subset_spec(spec: SplitSpec, indices: np.ndarray) -> SplitSpec:
    groups = None if spec.groups is None else np.asarray(spec.groups)[indices]
    sessions = None if spec.sessions is None else np.asarray(spec.sessions)[indices]
    intervals = None if spec.intervals is None else np.asarray(spec.intervals)[indices]
    sample_ids = [spec.sample_ids[int(index)] for index in indices] if spec.sample_ids else []
    return SplitSpec(
        mode=spec.mode,
        groups=groups,
        group_kind=spec.group_kind,
        sessions=sessions,
        intervals=intervals,
        sample_ids=sample_ids,
        n_samples=len(indices),
        reason=spec.reason,
        leakage_status=spec.leakage_status,
        subject_count=len(np.unique(groups)) if groups is not None else 0,
        session_count=len(np.unique(sessions)) if sessions is not None else 0,
        metadata=dict(spec.metadata),
    )


def infer_split_spec(ctx: Any, data: Any, params: dict[str, Any] | None = None) -> SplitSpec:
    params = dict(params or {})
    metadata = _metadata(data)
    n = _n_samples(data)
    sample_ids = [str(item) for item in (getattr(data, "sample_ids", []) or [])]
    sfreq = float(getattr(data, "sfreq", metadata.get("sfreq", 0.0)) or 0.0)
    explicit_groups = getattr(data, "groups", None)
    groups = _infer_groups(metadata, sample_ids, n, explicit_groups)
    sessions = _infer_sessions(metadata, sample_ids, n)
    intervals = _intervals_from_metadata(metadata, sample_ids, n, sfreq)
    request_groups, request_group_problem = _request_groups(ctx, sample_ids, n)
    if groups is None and request_groups is not None:
        groups = request_groups
    requested = str(params.get("split_policy", "auto")).lower()
    if requested not in {"auto", "group", "time", "independent"}:
        raise ValueError(f"unknown split_policy: {requested}")
    temporal = _temporal_hint(ctx, metadata, params)
    independent_hint = bool(metadata.get("independent_samples"))
    request_subjects = _request_subject_map(ctx)[1]
    group_metadata_declared = bool(
        explicit_groups is not None
        or any(
            key in metadata
            for key in ("groups", "subject_ids", "subjects", "subject_id", "participant_id", "session_ids", "session_id")
        )
        or any(_SUBJECT_RE.search(_prefix(item)) for item in sample_ids)
        or any(_SESSION_RE.search(_prefix(item)) for item in sample_ids)
        or len(request_subjects) >= 2
    )
    group_problem = None
    declared_group_missing = any(
        _declared_labels_missing(value)
        for value in (
            explicit_groups,
            metadata.get("groups"),
            metadata.get("subject_ids"),
            metadata.get("subjects"),
            metadata.get("subject_id"),
            metadata.get("participant_id"),
        )
    )
    declared_session_missing = any(
        _declared_labels_missing(value)
        for value in (metadata.get("session_ids"), metadata.get("sessions"), metadata.get("session_id"))
    )
    if _contains_missing_group(groups) or declared_group_missing:
        group_problem = "group labels contain empty values"
    elif _contains_missing_group(sessions) or declared_session_missing:
        group_problem = "session labels contain empty values"
    elif request_group_problem and groups is None:
        group_problem = request_group_problem
    n_subjects = len(np.unique(groups)) if groups is not None else 0
    n_sessions = len(np.unique(sessions)) if sessions is not None else 0

    if group_problem:
        return _unverifiable(
            n, groups, sessions, intervals, sample_ids, metadata,
            f"cannot verify grouping: {group_problem}",
        )
    if requested == "independent" or independent_hint:
        conflict = []
        if n_subjects >= 2:
            conflict.append("multiple groups are present")
        if n_sessions >= 2:
            conflict.append("multiple sessions are present")
        if temporal:
            conflict.append("a temporal requirement is present")
        if group_metadata_declared and n_subjects > 1:
            conflict.append("group metadata is present")
        if conflict:
            return _unverifiable(
                n, groups, sessions, intervals, sample_ids, metadata,
                "independent cross-validation is not allowed while "
                + ", ".join(conflict)
                + "; use group/time metadata or explicitly declare truly independent samples",
            )
        return SplitSpec(
            mode="independent",
            groups=groups,
            group_kind=None,
            sessions=sessions,
            intervals=intervals,
            sample_ids=sample_ids,
            n_samples=n,
            reason="caller requested independent samples" if requested == "independent" else "metadata declares independent samples",
            leakage_status="not_applicable",
            subject_count=n_subjects,
            session_count=n_sessions,
            metadata=metadata,
        )
    if requested == "group":
        if n_subjects >= 2:
            return SplitSpec("group", groups, "subject", sessions, intervals, sample_ids, n, "subject groups recovered", "pending", n_subjects, n_sessions, metadata)
        if n_sessions >= 2:
            return SplitSpec("group", sessions, "session", sessions, intervals, sample_ids, n, "session groups recovered", "pending", n_subjects, n_sessions, metadata)
        return _unverifiable(
            n, groups, sessions, intervals, sample_ids, metadata,
            "split_policy=group requested but fewer than two non-empty subjects/sessions were recoverable",
        )
    if requested == "time":
        if n_subjects >= 2:
            return _unverifiable(
                n, groups, sessions, intervals, sample_ids, metadata,
                "split_policy=time requested for multi-subject data; a combined subject-and-time policy is not implemented",
            )
        if intervals is not None:
            return SplitSpec("time", groups, None, sessions, intervals, sample_ids, n, "caller requested a temporal block split", "pending", n_subjects, n_sessions, metadata)
        return _unverifiable(
            n, groups, sessions, None, sample_ids, metadata,
            "split_policy=time requested but original window intervals were not recoverable",
        )

    if n_subjects >= 2:
        return SplitSpec("group", groups, "subject", sessions, intervals, sample_ids, n, "multiple subjects recovered from metadata/sample IDs", "pending", n_subjects, n_sessions, metadata)
    if n_sessions >= 2:
        return SplitSpec("group", sessions, "session", sessions, intervals, sample_ids, n, "single subject with multiple sessions recovered", "pending", n_subjects, n_sessions, metadata)
    if temporal and intervals is not None:
        return SplitSpec("time", groups, None, sessions, intervals, sample_ids, n, "single-subject temporal task with recoverable window intervals", "pending", n_subjects, n_sessions, metadata)
    if temporal and intervals is None:
        return _unverifiable(
            n, groups, sessions, None, sample_ids, metadata,
            "temporal task detected but original window intervals were not recoverable",
        )
    return SplitSpec(
        "independent", groups, None, sessions, intervals, sample_ids, n,
        "no cross-subject or temporal split requirement was declared; independent samples assumed",
        "not_applicable", n_subjects, n_sessions, metadata,
    )


def _time_range(intervals: np.ndarray | None, indices: np.ndarray) -> list[float] | None:
    if intervals is None or len(indices) == 0:
        return None
    selected = np.asarray(intervals)[indices]
    return [float(np.min(selected[:, 0])), float(np.max(selected[:, 1]))]


def _max_overlap(intervals: np.ndarray | None, left: np.ndarray, right: np.ndarray) -> float:
    if intervals is None or len(left) == 0 or len(right) == 0:
        return 0.0
    # Sweep-line maximum overlap.  This stays linear-logarithmic for large
    # window sets instead of materializing an n_train x n_test matrix.
    events: list[tuple[float, int, int]] = []
    for index in np.asarray(left, dtype=int):
        start, stop = np.asarray(intervals)[index]
        events.append((float(start), 1, 0))
        events.append((float(stop), -1, 0))
    for index in np.asarray(right, dtype=int):
        start, stop = np.asarray(intervals)[index]
        events.append((float(start), 1, 1))
        events.append((float(stop), -1, 1))
    events.sort(key=lambda item: (item[0], item[1]))  # end before start at a boundary
    active = [0, 0]
    previous = events[0][0]
    maximum = 0.0
    cursor = 0
    while cursor < len(events):
        time = events[cursor][0]
        if active[0] and active[1]:
            maximum = max(maximum, time - previous)
        while cursor < len(events) and events[cursor][0] == time:
            _, delta, side = events[cursor]
            active[side] += delta
            cursor += 1
        previous = time
    return float(maximum)


def _fold_detail(
    fold: int,
    train: np.ndarray,
    test: np.ndarray,
    spec: SplitSpec,
    *,
    gap_s: float = 0.0,
) -> dict[str, Any]:
    groups = spec.groups
    intervals = spec.intervals
    train_groups = sorted({str(item) for item in groups[train]}) if groups is not None else None
    test_groups = sorted({str(item) for item in groups[test]}) if groups is not None else None
    overlap_groups = (
        sorted(set(train_groups or []) & set(test_groups or []))
        if spec.mode == "group"
        else []
    )
    return {
        "fold": fold,
        "train_n": int(len(train)),
        "test_n": int(len(test)),
        "train_groups": train_groups,
        "test_groups": test_groups,
        "group_overlap": overlap_groups,
        "train_time_range": _time_range(intervals, train),
        "test_time_range": _time_range(intervals, test),
        "gap_s": float(gap_s),
        "time_overlap_s": _max_overlap(intervals, train, test),
    }


def _group_folds(
    spec: SplitSpec,
    y: np.ndarray,
    n_splits: int,
    task: str,
    seed: int,
) -> list[Fold]:
    groups = np.asarray(spec.groups)
    unique = np.unique(groups)
    n_splits = min(int(n_splits), len(unique))
    if n_splits < 2:
        raise SplitError("group/session split needs at least two groups")
    split_iter: list[tuple[np.ndarray, np.ndarray]]
    strategy = "GroupKFold"
    if task == "classification":
        try:
            from sklearn.model_selection import StratifiedGroupKFold

            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            split_iter = list(splitter.split(np.zeros((len(y), 1)), y, groups))
            strategy = "StratifiedGroupKFold"
        except Exception:
            split_iter = []
    else:
        split_iter = []
    if len(split_iter) < 2:
        from sklearn.model_selection import GroupKFold

        split_iter = list(GroupKFold(n_splits=n_splits).split(np.zeros((len(y), 1)), y, groups))
        strategy = "GroupKFold"
    folds = [Fold(np.asarray(train, dtype=int), np.asarray(test, dtype=int), _fold_detail(index, train, test, spec)) for index, (train, test) in enumerate(split_iter)]
    if any(fold.detail["group_overlap"] for fold in folds):
        raise SplitError("group split produced overlapping train/test groups")
    spec.metadata["cv_strategy"] = f"{strategy}({len(folds)})"
    return folds


def _time_folds(
    spec: SplitSpec,
    y: np.ndarray,
    n_splits: int,
    task: str,
    gap_s: float,
) -> list[Fold]:
    intervals = np.asarray(spec.intervals, dtype=float)
    n = len(intervals)
    max_splits = min(int(n_splits), max(2, n // 2))
    for requested in range(max_splits, 1, -1):
        order = np.argsort(intervals.mean(axis=1), kind="stable")
        blocks = np.array_split(order, requested)
        folds: list[Fold] = []
        for block in blocks:
            test = np.sort(block.astype(int))
            if len(test) == 0:
                continue
            test_start = float(intervals[test, 0].min())
            test_end = float(intervals[test, 1].max())
            train = np.asarray(
                [
                    int(index)
                    for index in order
                    if intervals[index, 1] <= test_start - gap_s or intervals[index, 0] >= test_end + gap_s
                ],
                dtype=int,
            )
            if len(train) < 2:
                continue
            if task == "classification" and len(np.unique(y[train])) < 2:
                continue
            folds.append(Fold(train, test, _fold_detail(len(folds), train, test, spec, gap_s=gap_s)))
        if len(folds) >= 2:
            spec.metadata["cv_strategy"] = f"TimeBlockCV({len(folds)},gap={gap_s:g}s)"
            spec.metadata["embargo_s"] = gap_s
            return folds
    raise SplitError("time split could not produce two valid boundary-protected folds")


def _independent_folds(spec: SplitSpec, y: np.ndarray, n_splits: int, task: str, seed: int) -> list[Fold]:
    from sklearn.model_selection import KFold, StratifiedKFold

    n = len(y)
    requested = int(n_splits)
    if task == "classification":
        _, counts = np.unique(y, return_counts=True)
        n_splits = min(requested, int(counts.min()), n // 2)
        if n_splits < 2:
            raise SplitError("not enough samples per class for independent cross-validation")
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        strategy = "StratifiedKFold"
    else:
        n_splits = min(requested, n // 2)
        if n_splits < 2:
            raise SplitError("not enough samples for independent cross-validation")
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        strategy = "KFold"
    folds = [Fold(np.asarray(train, dtype=int), np.asarray(test, dtype=int), _fold_detail(index, train, test, spec)) for index, (train, test) in enumerate(splitter.split(np.zeros((n, 1)), y))]
    spec.metadata["cv_strategy"] = f"{strategy}({len(folds)})"
    return folds


def make_outer_folds(spec: SplitSpec, y: np.ndarray, params: dict[str, Any] | None = None, task: str = "classification") -> list[Fold]:
    params = dict(params or {})
    requested = int(params.get("cv", 5))
    seed = int(params.get("random_state", 42))
    if spec.mode == "unverifiable":
        raise SplitError(spec.reason)
    if spec.mode == "group":
        return _group_folds(spec, y, requested, task, seed)
    if spec.mode == "time":
        gap = max(0.0, float(params.get("embargo_s", 0.0)))
        return _time_folds(spec, y, requested, task, gap)
    return _independent_folds(spec, y, requested, task, seed)


def make_inner_folds(
    spec: SplitSpec,
    train_indices: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any] | None = None,
    task: str = "classification",
) -> InnerPlan | None:
    train_indices = np.asarray(train_indices, dtype=int)
    if spec.mode == "unverifiable":
        return None
    if len(train_indices) < 4:
        return None
    subset = _subset_spec(spec, train_indices)
    inner_params = dict(params or {})
    inner_params["cv"] = 3
    try:
        folds = make_outer_folds(subset, np.asarray(y)[train_indices], inner_params, task=task)
    except (SplitError, ValueError):
        return None
    local = [(np.asarray(fold.train, dtype=int), np.asarray(fold.test, dtype=int)) for fold in folds]
    meta = fold_metadata(subset, folds)
    return InnerPlan(
        folds=local,
        strategy=meta["cv_strategy"],
        leakage_status=meta["leakage_check"]["status"],
        details=[fold.detail for fold in folds],
    )


def fold_metadata(spec: SplitSpec, folds: list[Fold]) -> dict[str, Any]:
    details = [fold.detail for fold in folds]
    group_overlaps = (
        [detail.get("group_overlap", []) for detail in details if detail.get("group_overlap")]
        if spec.mode == "group"
        else []
    )
    time_overlap = max((float(detail.get("time_overlap_s", 0.0)) for detail in details), default=0.0)
    if spec.leakage_status == "not_verifiable":
        leakage_status = "not_verifiable"
        message = spec.reason
    elif spec.mode == "group":
        leakage_status = "verified" if not group_overlaps else "failed"
        message = "no train/test group overlap" if not group_overlaps else "train/test group overlap detected"
    elif spec.mode == "time":
        leakage_status = "verified" if time_overlap <= 1e-12 else "failed"
        message = "no original window interval overlap" if time_overlap <= 1e-12 else "train/test window interval overlap detected"
    else:
        leakage_status = "not_applicable"
        message = "independent samples; no group/time requirement declared"
    return {
        "cv_strategy": spec.metadata.get("cv_strategy", spec.mode),
        "split_mode": spec.mode,
        "group_kind": spec.group_kind,
        "split_reason": spec.reason,
        "cv_n_folds": len(folds),
        "cv_fold_details": details,
        "leakage_check": {
            "status": leakage_status,
            "message": message,
            "group_overlap_folds": group_overlaps,
            "time_overlap_s": time_overlap if spec.mode == "time" else None,
            "time_overlap_scope": "train/test original window intervals" if spec.mode == "time" else "not used for group isolation",
            "intervals_available": spec.intervals is not None,
            "n_folds_checked": len(folds),
        },
    }


def simple_baseline(y: np.ndarray, folds: list[Fold], task: str) -> dict[str, Any]:
    y = np.asarray(y)
    if task == "classification":
        predictions = np.empty(len(y), dtype=object)
        strategy = "majority_class"
    else:
        predictions = np.empty(len(y), dtype=float)
        strategy = "train_mean"
    per_fold: list[dict[str, Any]] = []
    for fold in folds:
        if task == "classification":
            values, counts = np.unique(y[fold.train], return_counts=True)
            prediction = values[int(np.argmax(counts))]
            predictions[fold.test] = prediction
            rendered: Any = str(prediction)
        else:
            prediction = float(np.mean(np.asarray(y[fold.train], dtype=float)))
            predictions[fold.test] = prediction
            rendered = prediction
        per_fold.append({"fold": int(fold.detail["fold"]), "train_n": int(len(fold.train)), "test_n": int(len(fold.test)), "prediction": rendered})
    metrics: dict[str, Any] = {}
    try:
        if task == "classification":
            from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

            metrics = {
                "accuracy": float(accuracy_score(y, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
                "f1_macro": float(f1_score(y, predictions, average="macro")),
            }
        else:
            from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

            metrics = {
                "r2": float(r2_score(y, predictions)),
                "mae": float(mean_absolute_error(y, predictions)),
                "rmse": float(root_mean_squared_error(y, predictions)),
            }
    except Exception:
        metrics = {}
    return {"strategy": strategy, "metrics": metrics, "per_fold": per_fold}


def model_split_metadata(
    spec: SplitSpec,
    folds: list[Fold],
    y: np.ndarray,
    task: str,
    *,
    inner_strategy: str | None = None,
) -> dict[str, Any]:
    metadata = fold_metadata(spec, folds)
    metadata["simple_baseline"] = simple_baseline(y, folds, task)
    metadata["inner_cv_strategy"] = inner_strategy
    return metadata
