"""Shared helpers for capability implementations."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..contracts import (
    CapabilitySpec,
    Epochs,
    FeatureSet,
    Signal,
    ValidationReport,
    validate_params,
)


class BaseCapability:
    spec: CapabilitySpec

    def validate(self, inputs: Mapping[str, Any], params: Mapping[str, Any]) -> ValidationReport:
        errors = validate_params(self.spec.params_schema, params)
        warnings: list[str] = []
        for name, port in self.spec.input_ports.items():
            if port.required and name not in inputs:
                errors.append(f"missing required input port: {name}")
        for name, value in inputs.items():
            if name not in self.spec.input_ports and not self.spec.variadic_inputs:
                errors.append(f"undeclared input port: {name}")
                continue
            port = self.spec.input_ports.get(name)
            if port and not _kind_matches(port.kind, value):
                errors.append(
                    f"input '{name}' expects {port.kind}, got {type(value).__name__}"
                )
        return ValidationReport(ok=not errors, errors=errors, warnings=warnings)


def _kind_matches(kind: str, value: Any) -> bool:
    if kind == "any":
        return True
    if kind == "signal":
        return isinstance(value, Signal)
    if kind == "epochs":
        return isinstance(value, Epochs)
    if kind == "features":
        return isinstance(value, FeatureSet)
    if kind == "figure":
        from ..contracts import Figure

        return isinstance(value, Figure)
    if kind == "stats":
        from ..contracts import StatsResult

        return isinstance(value, StatsResult)
    if kind == "model":
        from ..contracts import ModelResult

        return isinstance(value, ModelResult)
    if kind == "quality":
        from ..contracts import QualityReport

        return isinstance(value, QualityReport)
    if kind == "spectral":
        from ..contracts import SpectralResult

        return isinstance(value, SpectralResult)
    if kind == "tfr":
        from ..contracts import TimeFrequencyResult

        return isinstance(value, TimeFrequencyResult)
    if kind == "connectivity":
        from ..contracts import ConnectivityResult

        return isinstance(value, ConnectivityResult)
    if kind == "causal":
        from ..contracts import CausalResult

        return isinstance(value, CausalResult)
    if kind == "report":
        from ..contracts import ReportResult

        return isinstance(value, ReportResult)
    if kind == "bundle":
        return isinstance(value, dict)
    if kind == "source":
        from ..contracts import SourceEstimate

        return isinstance(value, SourceEstimate)
    if kind == "sleep":
        from ..contracts import SleepResult

        return isinstance(value, SleepResult)
    if kind == "seizure":
        from ..contracts import SeizureResult

        return isinstance(value, SeizureResult)
    if kind == "delineation":
        from ..contracts import DelineationResult

        return isinstance(value, DelineationResult)
    if kind == "aami":
        from ..contracts import AAMIResult

        return isinstance(value, AAMIResult)
    if kind == "attribution":
        from ..contracts import AttributionResult

        return isinstance(value, AttributionResult)
    if kind == "compliance":
        from ..contracts import ComplianceResult

        return isinstance(value, ComplianceResult)
    return True


def as_signal(value: Any) -> Signal:
    if not isinstance(value, Signal):
        raise TypeError(f"expected Signal, got {type(value).__name__}")
    return value


def as_epochs(value: Any) -> Epochs:
    if not isinstance(value, Epochs):
        raise TypeError(f"expected Epochs, got {type(value).__name__}")
    return value


def as_features(value: Any) -> FeatureSet:
    if not isinstance(value, FeatureSet):
        raise TypeError(f"expected FeatureSet, got {type(value).__name__}")
    return value


def require_labels(features: FeatureSet) -> np.ndarray:
    if features.y is None:
        from ..contracts import SkipStep

        raise SkipStep("supervised step requires labels, but FeatureSet.y is None")
    y = np.asarray(features.y)
    if len(np.unique(y)) < 2:
        from ..contracts import SkipStep

        raise SkipStep("supervised step requires at least two classes")
    return y


def finite(data: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(data, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def channel_or_first(signal: Signal, names: list[str]) -> np.ndarray:
    for name in names:
        if name in signal.ch_names:
            return signal.data[signal.ch_names.index(name)]
    return signal.data[0]