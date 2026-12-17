"""Artifact and run bookkeeping.

Downstream steps receive live Python objects for speed, but every boundary is
also described by an ArtifactRef (kind, summary, path, producer).  The manifest
therefore remains inspectable even when arrays are not persisted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import Figure, jsonable, utc_now


@dataclass
class ArtifactRef:
    artifact_id: str
    key: str
    step_id: str
    port: str
    kind: str
    summary: Any
    path: str
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


class ArtifactStore:
    def __init__(self, workdir: str | Path) -> None:
        self.workdir = Path(workdir)
        self.artifacts_dir = self.workdir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._values: dict[str, Any] = {}
        self._refs: dict[str, ArtifactRef] = {}

    def put(
        self,
        key: str,
        value: Any,
        step_id: str,
        port: str,
        persist_arrays: bool = False,
    ) -> ArtifactRef:
        self._values[key] = value
        summary = value.summary() if hasattr(value, "summary") else jsonable(value)
        path = self.artifacts_dir / f"{_safe(key)}.json"
        path.write_text(
            json.dumps(
                {
                    "artifact_id": key,
                    "step_id": step_id,
                    "port": port,
                    "kind": type(value).__name__,
                    "created_at": utc_now(),
                    "summary": summary,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if persist_arrays and isinstance(value, np.ndarray):
            np.save(self.artifacts_dir / f"{_safe(key)}.npy", value)
        ref = ArtifactRef(
            artifact_id=key,
            key=key,
            step_id=step_id,
            port=port,
            kind=type(value).__name__,
            summary=summary,
            path=str(path),
        )
        self._refs[key] = ref
        return ref

    def get(self, key: str) -> Any:
        if key not in self._values:
            raise KeyError(f"artifact not found: {key}")
        return self._values[key]

    def has(self, key: str) -> bool:
        return key in self._values

    def ref(self, key: str) -> ArtifactRef:
        if key not in self._refs:
            raise KeyError(f"artifact ref not found: {key}")
        return self._refs[key]

    def refs(self) -> list[ArtifactRef]:
        return list(self._refs.values())

    def figures(self) -> list[Figure]:
        return [value for value in self._values.values() if isinstance(value, Figure)]

    def write_json(self, name: str, payload: Any) -> Path:
        path = self.workdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def write_text(self, name: str, text: str) -> Path:
        path = self.workdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        return path


class EventLogger:
    def __init__(self, workdir: str | Path) -> None:
        self.path = Path(workdir) / "events.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def log(self, event: str, **fields: Any) -> None:
        entry = {"event": event, "at": utc_now(), **jsonable(fields)}
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", key)