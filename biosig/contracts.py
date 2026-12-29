"""Core contracts for the biosignal analysis suite.

Everything that crosses a module boundary is defined here.  Capability
implementations must not depend on each other's internal classes; they exchange
the dataclasses in this module (or plain JSON-compatible values) only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Protocol, runtime_checkable

import numpy as np

MODALITIES = ("EEG", "EMG", "ECG", "FNIRS", "UNKNOWN")
STAGES = (
    "qc",
    "preprocess",
    "filter",
    "artifact",
    "epoch",
    "feature",
    "reduce",
    "timefreq",
    "causal",
    "source",
    "ml",
    "dl",
    "explain",
    "stats",
    "viz",
    "report",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def jsonable(value: Any) -> Any:
    """Convert numpy/dataclass values into JSON-compatible structures."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": True,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "data": jsonable(value.tolist()),
        }
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value):
        return jsonable(dataclasses.asdict(value))
    return str(value)


def checksum(payload: Any) -> str:
    return sha256_text(json.dumps(jsonable(payload), sort_keys=True, ensure_ascii=False))


@dataclass
class Event:
    onset: float
    label: str = ""
    duration: float = 0.0
    value: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SignalRecord:
    """A file or in-memory source named by the user, before loading."""

    signal_id: str
    path: str
    modality_hint: str | None = None
    ch_names: list[str] | None = None
    sfreq: float | None = None
    units: str | None = None
    events: list[Event] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalysisRequest:
    request_id: str
    goal: str
    signals: list[SignalRecord]
    intent_hints: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=lambda: ["report", "figures", "metrics"])
    locale: str = "zh-CN"
    seed: int = 42
    user_role: str = "researcher"
    allow_rule_auto_activation: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AnalysisRequest":
        records = []
        for raw in payload.get("signals", []):
            events = [Event(**e) for e in raw.get("events", [])]
            records.append(
                SignalRecord(
                    signal_id=raw["signal_id"],
                    path=raw["path"],
                    modality_hint=raw.get("modality_hint"),
                    ch_names=raw.get("ch_names"),
                    sfreq=raw.get("sfreq"),
                    units=raw.get("units"),
                    events=events,
                    metadata=raw.get("metadata", {}),
                )
            )
        return cls(
            request_id=payload.get("request_id") or new_id("req"),
            goal=payload.get("goal", ""),
            signals=records,
            intent_hints=payload.get("intent_hints", []),
            constraints=payload.get("constraints", {}),
            outputs=payload.get("outputs", ["report", "figures", "metrics"]),
            locale=payload.get("locale", "zh-CN"),
            seed=int(payload.get("seed", 42)),
            user_role=payload.get("user_role", "researcher"),
            allow_rule_auto_activation=bool(payload.get("allow_rule_auto_activation", False)),
            metadata=payload.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class Signal:
    """A continuous multichannel signal, channels x samples.

    ``units`` is the unit of the stored values.  Modules must not silently
    change it; conversions go through ``preprocess.scale``.
    """

    data: np.ndarray
    sfreq: float
    ch_names: list[str]
    units: str = "uV"
    modality: str = "UNKNOWN"
    signal_id: str = "signal"
    events: list[Event] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=np.float64)
        if self.data.ndim != 2:
            raise ValueError(f"Signal.data must be 2-D (channels x samples), got {self.data.shape}")
        if len(self.ch_names) != self.data.shape[0]:
            raise ValueError(
                f"ch_names has {len(self.ch_names)} entries but data has {self.data.shape[0]} channels"
            )
        if self.sfreq <= 0:
            raise ValueError("sfreq must be positive")
        self.modality = self.modality.upper()
        if self.modality in {"FNIR", "功能性近红外", "功能近红外", "功能性近红外光谱"}:
            self.modality = "FNIRS"
        if self.modality == "FNIRS" and self.units == "uV":
            self.units = "unknown"
        if self.modality not in MODALITIES:
            self.modality = "UNKNOWN"

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[1])

    @property
    def duration_s(self) -> float:
        return self.n_samples / float(self.sfreq)

    def channel_indices(self, channels: Iterable[str]) -> list[int]:
        index = {name: i for i, name in enumerate(self.ch_names)}
        return [index[c] for c in channels if c in index]

    def select(self, channels: Iterable[str]) -> "Signal":
        idx = self.channel_indices(channels)
        if not idx:
            raise ValueError("none of the requested channels are present")
        metadata = dict(self.metadata)
        if self.modality == "FNIRS" and "fnirs" in metadata:
            optical = dict(metadata["fnirs"])
            if "channels" in optical:
                optical["channels"] = [dict(optical["channels"][i]) for i in idx]
            metadata["fnirs"] = optical
            metadata.pop("_fnirs_qc", None)
        return Signal(
            data=self.data[idx].copy(),
            sfreq=self.sfreq,
            ch_names=[self.ch_names[i] for i in idx],
            units=self.units,
            modality=self.modality,
            signal_id=self.signal_id,
            events=list(self.events),
            metadata=metadata,
        )

    def copy(self) -> "Signal":
        return Signal(
            data=self.data.copy(),
            sfreq=self.sfreq,
            ch_names=list(self.ch_names),
            units=self.units,
            modality=self.modality,
            signal_id=self.signal_id,
            events=list(self.events),
            metadata=dict(self.metadata),
        )

    def summary(self) -> dict[str, Any]:
        finite = np.isfinite(self.data)
        return {
            "signal_id": self.signal_id,
            "modality": self.modality,
            "n_channels": self.n_channels,
            "n_samples": self.n_samples,
            "sfreq": self.sfreq,
            "duration_s": round(self.duration_s, 3),
            "units": self.units,
            "ch_names": list(self.ch_names),
            "finite_ratio": float(finite.mean()) if self.data.size else 0.0,
        }


@dataclass
class Epochs:
    data: np.ndarray  # n_epochs x n_channels x n_times
    times: np.ndarray
    sfreq: float
    ch_names: list[str]
    labels: np.ndarray | None = None
    sample_ids: list[str] = field(default_factory=list)
    modality: str = "UNKNOWN"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=np.float64)
        if self.data.ndim != 3:
            raise ValueError("Epochs.data must be 3-D (epochs x channels x times)")
        if len(self.ch_names) != self.data.shape[1]:
            raise ValueError("ch_names does not match Epochs.data channel dimension")
        if len(self.times) != self.data.shape[2]:
            raise ValueError("times does not match Epochs.data time dimension")
        if self.labels is not None:
            self.labels = np.asarray(self.labels)

    @property
    def n_epochs(self) -> int:
        return int(self.data.shape[0])

    def summary(self) -> dict[str, Any]:
        return {
            "n_epochs": self.n_epochs,
            "n_channels": int(self.data.shape[1]),
            "n_times": int(self.data.shape[2]),
            "sfreq": self.sfreq,
            "tmin": float(self.times[0]) if len(self.times) else None,
            "tmax": float(self.times[-1]) if len(self.times) else None,
            "labels": None if self.labels is None else [str(x) for x in np.unique(self.labels)],
            "label_counts": None
            if self.labels is None
            else {str(k): int(v) for k, v in zip(*np.unique(self.labels, return_counts=True))},
        }


@dataclass
class FeatureSet:
    X: np.ndarray  # n_samples x n_features
    feature_names: list[str]
    y: np.ndarray | None = None
    groups: np.ndarray | None = None
    sample_ids: list[str] = field(default_factory=list)
    modality: str = "UNKNOWN"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float64)
        if self.X.ndim != 2:
            raise ValueError("FeatureSet.X must be 2-D")
        if len(self.feature_names) != self.X.shape[1]:
            raise ValueError("feature_names does not match X columns")
        if self.y is not None:
            self.y = np.asarray(self.y)

    def summary(self) -> dict[str, Any]:
        return {
            "n_samples": int(self.X.shape[0]),
            "n_features": int(self.X.shape[1]),
            "feature_names": list(self.feature_names),
            "has_labels": self.y is not None,
            "modality": self.modality,
            "metadata": jsonable(self.metadata),
        }


@dataclass
class QualityReport:
    signal_id: str
    modality: str
    metrics: dict[str, float]
    bad_channels: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    segments: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class SpectralResult:
    freqs: np.ndarray
    psd: np.ndarray  # channels x freqs
    ch_names: list[str]
    method: str = "welch"
    band_power: dict[str, np.ndarray] = field(default_factory=dict)  # band -> channels
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n_channels": len(self.ch_names),
            "n_freqs": int(len(self.freqs)),
            "freq_range": [float(self.freqs[0]), float(self.freqs[-1])] if len(self.freqs) else None,
            "band_power": {k: jsonable(v) for k, v in self.band_power.items()},
        }


@dataclass
class TimeFrequencyResult:
    power: np.ndarray  # channels x freqs x times (or channels x times for Hilbert)
    freqs: np.ndarray
    times: np.ndarray
    ch_names: list[str]
    method: str
    baseline: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "shape": list(self.power.shape),
            "n_channels": len(self.ch_names),
            "freq_range": [float(self.freqs[0]), float(self.freqs[-1])] if len(self.freqs) else None,
            "time_range": [float(self.times[0]), float(self.times[-1])] if len(self.times) else None,
        }


@dataclass
class ConnectivityResult:
    matrix: np.ndarray
    ch_names: list[str]
    method: str
    band: str | None = None
    pvalues: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "band": self.band,
            "n_channels": len(self.ch_names),
            "ch_names": list(self.ch_names),
            "matrix_shape": list(self.matrix.shape),
            "mean_strength": float(np.nanmean(self.matrix)) if self.matrix.size else 0.0,
            "metadata": jsonable(self.metadata),
        }


@dataclass
class CausalResult:
    matrix: np.ndarray  # target x source (or source x target; documented per method)
    ch_names: list[str]
    method: str
    pvalues: np.ndarray | None = None
    lag: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n_channels": len(self.ch_names),
            "ch_names": list(self.ch_names),
            "matrix_shape": list(self.matrix.shape),
            "matrix_orientation": self.metadata.get("matrix_orientation", "target_x_source"),
            "lag": self.lag,
            "metadata": jsonable(self.metadata),
        }


@dataclass
class StatsResult:
    test: str
    statistic: float
    pvalue: float
    effect_size: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    corrected_pvalue: float | None = None
    per_feature: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class ModelResult:
    task: str
    model_name: str
    backend: str
    metrics: dict[str, float]
    cv_folds: int
    predictions: np.ndarray | None = None
    probabilities: np.ndarray | None = None
    feature_importance: dict[str, float] = field(default_factory=dict)
    confusion_matrix: np.ndarray | None = None
    classes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "model_name": self.model_name,
            "backend": self.backend,
            "metrics": {k: jsonable(v) for k, v in self.metrics.items()},
            "cv_folds": self.cv_folds,
            "classes": list(self.classes),
            "confusion_matrix": jsonable(self.confusion_matrix),
            "feature_importance": {k: float(v) for k, v in self.feature_importance.items()},
            "metadata": jsonable(self.metadata),
        }


@dataclass
class Figure:
    path: str
    caption: str
    kind: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class ReportResult:
    markdown_path: str
    html_path: str
    title: str
    sections: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class SourceEstimate:
    """Source-space estimate: vertices x times (or vertices x frequencies)."""

    data: np.ndarray
    vertices: np.ndarray
    method: str
    ch_names: list[str] = field(default_factory=list)
    times: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n_vertices": int(self.data.shape[0]),
            "n_times": int(self.data.shape[1]) if self.data.ndim > 1 else 1,
            "ch_names": list(self.ch_names),
            "metadata": jsonable(self.metadata),
        }


@dataclass
class SleepResult:
    stages: list[str]
    times_s: np.ndarray
    probabilities: np.ndarray | None = None
    method: str = "rule_based"
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for stage in self.stages:
            counts[stage] = counts.get(stage, 0) + 1
        return {
            "method": self.method,
            "n_epochs": len(self.stages),
            "stage_counts": counts,
            "stage_fraction": {k: v / max(1, len(self.stages)) for k, v in counts.items()},
            "metadata": jsonable(self.metadata),
        }


@dataclass
class SeizureEvent:
    start_s: float
    end_s: float
    score: float
    label: str = "seizure"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SeizureResult:
    events: list[SeizureEvent]
    scores: np.ndarray
    times_s: np.ndarray
    threshold: float
    method: str = "feature_threshold"
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n_events": len(self.events),
            "threshold": self.threshold,
            "events": [jsonable(e) for e in self.events],
            "metadata": jsonable(self.metadata),
        }


@dataclass
class DelineationResult:
    r_peaks_s: np.ndarray
    qrs_on_s: np.ndarray
    qrs_off_s: np.ndarray
    p_on_s: np.ndarray
    p_off_s: np.ndarray
    t_on_s: np.ndarray
    t_off_s: np.ndarray
    rr_ms: np.ndarray
    method: str = "pan_tompkins_like"
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n_beats": int(len(self.r_peaks_s)),
            "median_rr_ms": float(np.median(self.rr_ms)) if len(self.rr_ms) else None,
            "median_qrs_ms": float(np.median((self.qrs_off_s - self.qrs_on_s) * 1000))
            if len(self.qrs_on_s)
            else None,
            "metadata": jsonable(self.metadata),
        }


@dataclass
class AAMIResult:
    per_class: dict[str, dict[str, float]]
    overall: dict[str, float]
    labels: list[str]
    predictions: list[str]
    matches: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "overall": jsonable(self.overall),
            "per_class": jsonable(self.per_class),
            "n_labels": len(self.labels),
            "metadata": jsonable(self.metadata),
        }


@dataclass
class AttributionResult:
    method: str
    feature_importance: dict[str, float]
    stability: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "top_features": sorted(self.feature_importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[:15],
            "stability": {k: float(v) for k, v in self.stability.items()},
            "metadata": jsonable(self.metadata),
        }


@dataclass
class ComplianceResult:
    framework: str
    items: list[dict[str, Any]]
    missing: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for item in self.items:
            counts[item.get("status", "unknown")] = counts.get(item.get("status", "unknown"), 0) + 1
        return {
            "framework": self.framework,
            "counts": counts,
            "items": jsonable(self.items),
            "missing": list(self.missing),
            "metadata": jsonable(self.metadata),
        }


@dataclass
class ModuleResult:
    outputs: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class SkipStep(RuntimeError):
    """Raised by a capability when an optional step cannot run on this data."""


@dataclass
class PortSpec:
    name: str
    kind: str
    required: bool = True
    description: str = ""


@dataclass
class CapabilitySpec:
    name: str
    version: str
    title: str
    description: str
    stage: str
    modalities: tuple[str, ...]
    input_ports: dict[str, PortSpec]
    output_ports: dict[str, PortSpec]
    params_schema: dict[str, Any] = field(default_factory=dict)
    deterministic: bool = True
    cost: str = "low"
    variadic_inputs: bool = False
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class StepSpec:
    step_id: str
    capability: str
    inputs: dict[str, str]  # port -> "source:<id>" or "<step_id>.<port>"
    params: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    optional: bool = False
    on_failure: str = "fail"  # fail | skip | warn
    dedupe_key: str | None = None
    rule_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class ModalityScore:
    modality: str
    score: float
    evidence: list[str] = field(default_factory=list)
    features: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamDecision:
    signal_id: str
    primary: str
    confidence: float
    scores: dict[str, float]
    evidence: list[str] = field(default_factory=list)
    channel_groups: dict[str, list[int]] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
    needs_confirmation: bool = False
    quality: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class IdentificationResult:
    streams: list[StreamDecision]
    recording_primary: str = "UNKNOWN"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class Intent:
    intent_id: str
    modality: str
    title: str
    keywords: list[str]
    template: str
    default_outputs: list[str] = field(default_factory=list)
    labels_required: bool = False
    description: str = ""
    priority: int = 50


@dataclass
class IntentMatch:
    intent_id: str
    modality: str
    score: float
    matched_keywords: list[str] = field(default_factory=list)
    source: str = "goal"  # goal | hint | fallback


@dataclass
class IntentResolution:
    matches: list[IntentMatch]
    unmatched_goal: bool = False
    notes: list[str] = field(default_factory=list)

    def by_modality(self) -> dict[str, list[IntentMatch]]:
        out: dict[str, list[IntentMatch]] = {}
        for match in self.matches:
            out.setdefault(match.modality, []).append(match)
        return out


@dataclass
class RuleTraceEntry:
    rule_id: str
    version: str
    action: str  # applied | skipped | conflicted
    effects: list[dict[str, Any]] = field(default_factory=list)
    detail: str = ""


@dataclass
class AnalysisPlan:
    plan_id: str
    request_id: str
    identification: IdentificationResult
    intents: IntentResolution
    steps: list[StepSpec]
    outputs: dict[str, str]
    ruleset_version: str
    ruleset_hash: str
    rule_trace: list[RuleTraceEntry] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def digest(self) -> str:
        return checksum(self.to_dict())


@dataclass
class StepRecord:
    step_id: str
    capability: str
    status: str  # pending | running | success | skipped | failed
    started_at: str = ""
    ended_at: str = ""
    elapsed_ms: float = 0.0
    error: str = ""
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class RunManifest:
    run_id: str
    request: AnalysisRequest
    plan: AnalysisPlan
    steps: list[StepRecord]
    artifacts: dict[str, Any]
    status: str
    outputs: dict[str, str]
    environment: dict[str, Any]
    started_at: str
    ended_at: str = ""
    elapsed_ms: float = 0.0
    notes: list[str] = field(default_factory=list)
    delivery_status: str = "complete"
    delivery_reasons: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    provenance_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@runtime_checkable
class Capability(Protocol):
    spec: CapabilitySpec

    def validate(self, inputs: Mapping[str, Any], params: Mapping[str, Any]) -> ValidationReport:
        ...

    def run(
        self, ctx: "RunContext", inputs: Mapping[str, Any], params: Mapping[str, Any]
    ) -> ModuleResult:
        ...


@dataclass
class RunContext:
    run_id: str
    request: AnalysisRequest
    workdir: str
    seed: int
    ruleset_version: str
    ruleset_hash: str
    plan_id: str = ""
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    events: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def path(self, *parts: str) -> str:
        import os

        path = os.path.join(self.workdir, *parts)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        return path

    def log(self, event: str, **fields: Any) -> None:
        self.events.append({"event": event, "at": utc_now(), **jsonable(fields)})


def validate_params(schema: Mapping[str, Any], params: Mapping[str, Any]) -> list[str]:
    """Small, dependency-free validator for the subset of JSON Schema we use."""
    errors: list[str] = []
    if not isinstance(params, Mapping):
        return [f"params must be an object, got {type(params).__name__}"]
    required = schema.get("required", [])
    for key in required:
        if key not in params:
            errors.append(f"missing required parameter: {key}")
    props = schema.get("properties", {})
    if schema.get("additionalProperties", True) is False:
        for key in params:
            if key not in props:
                errors.append(f"unknown parameter: {key}")
    for key, value in params.items():
        spec = props.get(key)
        if not spec:
            continue
        expected = spec.get("type")
        if expected:
            ok = {
                "number": isinstance(value, (int, float)) and not isinstance(value, bool),
                "integer": isinstance(value, int) and not isinstance(value, bool),
                "string": isinstance(value, str),
                "boolean": isinstance(value, bool),
                "array": isinstance(value, (list, tuple)),
                "object": isinstance(value, Mapping),
                "null": value is None,
            }.get(expected, True)
            if not ok:
                errors.append(f"parameter '{key}' must be {expected}, got {type(value).__name__}")
                continue
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"parameter '{key}' must be one of {spec['enum']}, got {value!r}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in spec and value < spec["minimum"]:
                errors.append(f"parameter '{key}' must be >= {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                errors.append(f"parameter '{key}' must be <= {spec['maximum']}")
    return errors
