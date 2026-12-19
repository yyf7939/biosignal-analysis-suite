"""Artifact and run bookkeeping.

Downstream steps receive live Python objects for speed, but every boundary is
also described by an ArtifactRef.  Persisted JSON is deliberately compact:
large numeric arrays are stored once as content-addressed, pickle-free ``.npy``
blobs and JSON keeps a typed reference (relative path, dtype, shape, SHA-256).
"""

from __future__ import annotations

import json
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contracts import Figure, jsonable, utc_now
from .persistence import (
    DEFAULT_ARRAY_THRESHOLD,
    BlobStore,
    atomic_write_json,
    atomic_write_text,
)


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
        self.workdir = Path(workdir).resolve()
        self.artifacts_dir = self.workdir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.blobs = BlobStore(self.workdir)
        self._values: dict[str, Any] = {}
        self._refs: dict[str, ArtifactRef] = {}
        self._checkpoints: dict[str, dict[str, Any]] = {}

    def put(
        self,
        key: str,
        value: Any,
        step_id: str,
        port: str,
        persist_arrays: bool = False,
    ) -> ArtifactRef:
        # ``persist_arrays`` is retained for source compatibility; arrays are
        # now always represented by the safe reference layer.
        del persist_arrays
        self._values[key] = value
        summary = self.blobs.summarize_value(value, threshold=DEFAULT_ARRAY_THRESHOLD)
        path = self.artifacts_dir / _artifact_filename(key)
        created_at = utc_now()
        atomic_write_json(
            path,
            {
                "schema_version": "biosig.artifact/1",
                "artifact_id": key,
                "step_id": step_id,
                "port": port,
                "kind": type(value).__name__,
                "created_at": created_at,
                "summary": summary,
            },
        )
        ref = ArtifactRef(
            artifact_id=key,
            key=key,
            step_id=step_id,
            port=port,
            kind=type(value).__name__,
            summary=summary,
            path=path.relative_to(self.workdir).as_posix(),
            created_at=created_at,
        )
        self._refs[key] = ref
        return ref

    def restore(self, ref: dict[str, Any], value: Any) -> ArtifactRef:
        """Restore a committed artifact without rewriting its JSON sidecar."""
        key = str(ref.get("key") or ref.get("artifact_id") or "")
        if not key:
            raise ValueError("artifact ref has no key")
        record = ArtifactRef(
            artifact_id=str(ref.get("artifact_id") or key),
            key=key,
            step_id=str(ref.get("step_id") or ""),
            port=str(ref.get("port") or ""),
            kind=str(ref.get("kind") or type(value).__name__),
            summary=ref.get("summary", {}),
            path=str(ref.get("path") or ""),
            created_at=str(ref.get("created_at") or utc_now()),
        )
        self._values[key] = value
        self._refs[key] = record
        return record

    def checkpoint_step(
        self,
        step_id: str,
        outputs: dict[str, Any],
        *,
        metrics: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        info = self.blobs.write_checkpoint(
            step_id,
            outputs,
            metrics=metrics,
            warnings=warnings,
        )
        self._checkpoints[step_id] = info
        return info

    def drop_step(self, step_id: str) -> None:
        """Remove in-memory artifacts for a step that will be re-executed."""
        prefix = f"{step_id}."
        for key in [key for key in self._values if key.startswith(prefix)]:
            self._values.pop(key, None)
        for key in [key for key in self._refs if key.startswith(prefix)]:
            self._refs.pop(key, None)
        self._checkpoints.pop(step_id, None)

    def restore_checkpoint_info(self, step_id: str, info: dict[str, Any]) -> None:
        self._checkpoints[step_id] = info

    def read_checkpoint(self, info: dict[str, Any]) -> dict[str, Any]:
        return self.blobs.read_checkpoint(info)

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

    def checkpoints(self) -> dict[str, dict[str, Any]]:
        return dict(self._checkpoints)

    def figures(self) -> list[Figure]:
        return [value for value in self._values.values() if isinstance(value, Figure)]

    def compact(self, payload: Any) -> Any:
        return self.blobs.externalize_document(payload)

    def write_json(self, name: str, payload: Any) -> Path:
        path = self.workdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, self.compact(jsonable(payload)))
        return path

    def write_text(self, name: str, text: str) -> Path:
        path = self.workdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, text)
        return path


class EventLogger:
    def __init__(self, workdir: str | Path) -> None:
        self.path = Path(workdir).resolve() / "events.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Never truncate: a resumed run must retain the pre-interruption log.
        self.path.touch(exist_ok=True)

    def log(self, event: str, **fields: Any) -> None:
        entry = {"event": event, "at": utc_now(), **jsonable(fields)}
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", key)


def _artifact_filename(key: str) -> str:
    """Readable prefix plus a digest suffix prevents sanitized-name collisions."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
    return f"{_safe(key)}-{digest}.json"
