"""Capability registry.

Capabilities register themselves by a stable name.  The registry is the only
place the planner/orchestrator consult to turn a capability name into an
implementation, which is what makes individual modules replaceable.
"""

from __future__ import annotations

from typing import Any, Iterable

from .contracts import Capability, CapabilitySpec


class CapabilityRegistry:
    def __init__(self) -> None:
        self._capabilities: dict[str, Capability] = {}
        self._specs: dict[str, CapabilitySpec] = {}

    def register(self, capability: Capability | type[Capability]) -> Capability:
        instance = capability() if isinstance(capability, type) else capability
        spec = instance.spec
        if spec.name in self._capabilities:
            raise ValueError(f"capability already registered: {spec.name}")
        if spec.stage not in {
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
        }:
            raise ValueError(f"unknown stage for {spec.name}: {spec.stage}")
        self._capabilities[spec.name] = instance
        self._specs[spec.name] = spec
        return instance

    def get(self, name: str) -> Capability:
        try:
            return self._capabilities[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._capabilities))
            raise KeyError(f"unknown capability '{name}'; available: {available}") from exc

    def spec(self, name: str) -> CapabilitySpec:
        return self.get(name).spec

    def has(self, name: str) -> bool:
        return name in self._capabilities

    def names(self, stage: str | None = None, modality: str | None = None) -> list[str]:
        result = []
        for name, spec in self._specs.items():
            if stage and spec.stage != stage:
                continue
            if modality and modality not in spec.modalities and "ANY" not in spec.modalities:
                continue
            result.append(name)
        return sorted(result)

    def specs(self, stage: str | None = None, modality: str | None = None) -> list[CapabilitySpec]:
        return [self._specs[name] for name in self.names(stage, modality)]

    def catalog(self) -> list[dict[str, Any]]:
        return [spec.to_dict() for spec in sorted(self._specs.values(), key=lambda s: s.name)]


_REGISTRY = CapabilityRegistry()


def register(name: str):
    """Class decorator that instantiates and registers a capability."""

    def decorator(cls: type[Capability]) -> type[Capability]:
        instance = cls()
        if instance.spec.name != name:
            raise ValueError(f"capability spec name mismatch: {instance.spec.name} != {name}")
        _REGISTRY.register(instance)
        return cls

    return decorator


def get_registry(reload: bool = False) -> CapabilityRegistry:
    if reload or not _REGISTRY.names():
        _discover()
    return _REGISTRY


def _discover() -> None:
    # Importing the package triggers registration of every built-in module.
    from . import capabilities  # noqa: F401


def validate_catalog(required: Iterable[str]) -> list[str]:
    registry = get_registry()
    return [name for name in required if not registry.has(name)]