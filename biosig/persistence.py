"""Safe, atomic persistence for run artifacts and resumable checkpoints.

This module deliberately has no dependency on the orchestrator.  It provides:

* content-addressed, pickle-free ``.npy`` blobs for numeric arrays;
* compact JSON documents whose arrays become ``__array_ref__`` records;
* atomic sibling-temp + flush/fsync + replace publication, using short temp
  names and extended-length paths so deep Windows checkouts still publish;
* a small allowlisted dataclass codec for resumable step checkpoints;
* run-directory locking with stale-lock recovery after a hard exit.

Object arrays are never accepted by :class:`BlobStore`.  Checkpoint decoding
never imports a class named by a JSON document; only the explicit allowlist in
``_DATACLASSES`` is instantiated.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import time
import uuid
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import contracts

CHECKPOINT_SCHEMA_VERSION = "biosig.checkpoint/1"
STATE_SCHEMA_VERSION = "biosig.run-state/1"
ARRAY_REF_KEY = "__array_ref__"
INLINE_ARRAY_KEY = "__inline_array__"
DATACLASS_KEY = "__dataclass__"
TUPLE_KEY = "__tuple__"
COMPLEX_KEY = "__complex__"
FLOAT_SPECIAL_KEY = "__float_special__"
PATH_KEY = "__path__"
BYTES_KEY = "__bytes__"
OBJECT_ARRAY_KEY = "__object_array__"

DEFAULT_ARRAY_THRESHOLD = 256

# Windows still rejects legacy (non-prefixed) paths longer than about 260
# characters.  This threshold leaves headroom for the short sibling temp name
# while keeping ordinary short paths byte-for-byte unchanged.
_LONG_PATH_THRESHOLD = 240
_TEMP_PREFIX = ".t-"
_TEMP_SUFFIX_CHARS = 12
_TEMP_RETRIES = 8


class PersistenceError(RuntimeError):
    """Unsafe or damaged persisted state."""


class LockError(PersistenceError):
    """A live writer owns the run directory."""


class RunDirectoryError(PersistenceError):
    """The requested run directory cannot be used safely."""


def utc_now() -> str:
    from .contracts import utc_now as _utc_now

    return _utc_now()


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with _open_binary(path) as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: str | Path) -> None:
    """Best-effort directory fsync (not available on Windows)."""
    if os.name != "posix":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _win_native(path: str | Path) -> str:
    """Return a path usable beyond the legacy Windows MAX_PATH limit.

    Only long Windows paths are rewritten with the ``\\\\?\\`` extended-length
    prefix; short paths and every POSIX path keep their previous string form so
    existing behavior and error messages do not change.
    """
    raw = os.fspath(path)
    if os.name != "nt":
        return raw
    if raw.startswith("\\\\?\\"):
        return raw
    absolute = os.path.abspath(raw)
    if len(absolute) < _LONG_PATH_THRESHOLD:
        return raw
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


def _mkdir_durable(path: str | Path, *, exist_ok: bool, parents: bool = True) -> None:
    directory = Path(path)
    if os.name == "nt" and len(os.path.abspath(os.fspath(directory))) >= _LONG_PATH_THRESHOLD:
        if parents:
            os.makedirs(_win_native(directory), exist_ok=exist_ok)
        else:
            try:
                os.mkdir(_win_native(directory))
            except FileExistsError:
                if not exist_ok:
                    raise
        return
    directory.mkdir(parents=parents, exist_ok=exist_ok)


def _ensure_directory(path: str | Path) -> None:
    _mkdir_durable(path, exist_ok=True)


def _path_exists(path: str | Path) -> bool:
    try:
        os.stat(_win_native(path))
    except OSError:
        return False
    return True


def _path_is_dir(path: str | Path) -> bool:
    try:
        return os.path.isdir(_win_native(path))
    except OSError:
        return False


def _path_is_link(path: str | Path) -> bool:
    try:
        return os.path.islink(_win_native(path))
    except OSError:
        return False


def _file_size(path: str | Path) -> int:
    return os.stat(_win_native(path)).st_size


def _iter_children(path: str | Path) -> list[os.DirEntry]:
    return list(os.scandir(_win_native(path)))


def _open_binary(path: str | Path):
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    return os.fdopen(os.open(_win_native(path), flags), "rb")


def _read_text_file(path: str | Path) -> str:
    with _open_binary(path) as fh:
        return fh.read().decode("utf-8")


def _remove_file(path: str | Path) -> None:
    try:
        os.unlink(_win_native(path))
    except OSError:
        pass


def _replace_file(source: str | Path, destination: str | Path) -> None:
    os.replace(_win_native(source), _win_native(destination))


def _open_exclusive(path: str | Path) -> int:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    return os.open(_win_native(path), flags, 0o600)


def _temp_path(target: Path) -> Path:
    """Short sibling temp name that stays in the target directory.

    The earlier ``.tmp-{target.name}-{uuid}`` form embedded the full target
    name and 32 hex characters, which pushed otherwise valid deep Windows
    paths past MAX_PATH and raised ``FileNotFoundError`` at publish time.
    """
    return target.parent / f"{_TEMP_PREFIX}{uuid.uuid4().hex[:_TEMP_SUFFIX_CHARS]}"


def _create_temp_file(target: Path) -> tuple[Path, int]:
    last_error: OSError | None = None
    for _ in range(_TEMP_RETRIES):
        candidate = _temp_path(target)
        try:
            return candidate, _open_exclusive(candidate)
        except FileExistsError as exc:  # pragma: no cover - collision retry
            last_error = exc
    raise PersistenceError(
        f"cannot allocate a temporary file next to {target.name}: {last_error}"
    )


def atomic_write_bytes(path: str | Path, payload: bytes) -> Path:
    target = Path(path)
    _ensure_directory(target.parent)
    tmp: Path | None = None
    try:
        tmp, fd = _create_temp_file(target)
        with os.fdopen(fd, "wb", closefd=True) as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_file(tmp, target)
        _fsync_directory(target.parent)
    except BaseException:
        if tmp is not None:
            _remove_file(tmp)
        raise
    return target


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    return atomic_write_text(path, text + "\n")


def atomic_write_npy(path: str | Path, array: np.ndarray) -> Path:
    target = Path(path)
    _ensure_directory(target.parent)
    tmp: Path | None = None
    try:
        tmp, fd = _create_temp_file(target)
        with os.fdopen(fd, "wb", closefd=True) as fh:
            np.save(fh, array, allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_file(tmp, target)
        _fsync_directory(target.parent)
    except BaseException:
        if tmp is not None:
            _remove_file(tmp)
        raise
    return target


def _normalise_canonical(value: str) -> str:
    """Put a Win32 final path and the run root into one comparable form."""
    text = value
    if os.name == "nt":
        if text.startswith("\\\\?\\UNC\\"):
            text = "\\\\" + text[len("\\\\?\\UNC\\") :]
        elif text.startswith("\\\\?\\"):
            text = text[len("\\\\?\\") :]
    return os.path.normcase(os.path.normpath(text))


def _canonical_native_path(path: str | Path) -> str:
    """Authoritative canonical path for an extended-length Win32 path.

    ``os.path.realpath(..., strict=True)`` uses ``GetFinalPathNameByHandleW``
    with the ``\\\\?\\`` form, so every reparse point (symlink or junction) in
    the path is actually followed.  Any failure to resolve is surfaced as a
    :class:`PersistenceError` instead of trusting a lexical guess.
    """
    try:
        resolved = os.path.realpath(_win_native(path), strict=True)
    except (OSError, ValueError, TypeError) as exc:
        raise PersistenceError(
            f"cannot resolve persisted path {os.fspath(path)!r} unambiguously: {exc}"
        ) from exc
    if not isinstance(resolved, str) or not resolved:
        raise PersistenceError(
            f"cannot resolve persisted path {os.fspath(path)!r} unambiguously"
        )
    return _normalise_canonical(resolved)


def _is_within_root(root_canonical: str, candidate_canonical: str) -> bool:
    """Component-wise containment on two already canonicalised paths."""
    if candidate_canonical == root_canonical:
        return True
    prefix = (
        root_canonical
        if root_canonical.endswith(os.sep)
        else root_canonical + os.sep
    )
    return candidate_canonical.startswith(prefix)


def _safe_relative_native(root_resolved: Path, rel: Path, candidate: Path) -> Path:
    """Validate a persisted path that is too long for pathlib's resolver."""
    if not _path_exists(candidate):
        raise PersistenceError(f"persisted file is missing: {rel.as_posix()!r}")
    if _path_is_link(candidate):
        raise PersistenceError(
            f"symlink persisted path is not allowed: {rel.as_posix()!r}"
        )
    root_canonical = _canonical_native_path(root_resolved)
    candidate_canonical = _canonical_native_path(candidate)
    if not _is_within_root(root_canonical, candidate_canonical):
        raise PersistenceError(
            f"persisted path escapes the run directory: {rel.as_posix()!r}"
        )
    return Path(os.path.abspath(os.fspath(candidate)))


def _safe_relative(root: Path, relative: str | Path) -> Path:
    rel = Path(relative)
    if rel.is_absolute():
        raise PersistenceError(f"absolute persisted path is not allowed: {relative!r}")
    if any(part == ".." for part in rel.parts):
        raise PersistenceError(f"path traversal is not allowed: {relative!r}")
    root_resolved = root.resolve()
    candidate = root_resolved / rel
    if (
        os.name == "nt"
        and len(os.path.abspath(os.fspath(candidate))) >= _LONG_PATH_THRESHOLD
    ):
        return _safe_relative_native(root_resolved, rel, candidate)
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise PersistenceError(f"persisted file is missing: {relative!r}") from exc
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise PersistenceError(f"persisted path escapes the run directory: {relative!r}")
    if resolved.is_symlink():
        raise PersistenceError(f"symlink persisted path is not allowed: {relative!r}")
    return resolved


def _is_array_ref(value: Any) -> bool:
    return isinstance(value, dict) and value.get(ARRAY_REF_KEY) is True


def _is_inline_array(value: Any) -> bool:
    return isinstance(value, dict) and value.get(INLINE_ARRAY_KEY) is True


def _is_ndarray_marker(value: Any) -> bool:
    return isinstance(value, dict) and value.get("__ndarray__") is True


def _public_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _scalar_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _numeric_list(value: Any) -> np.ndarray | None:
    """Return a rectangular numeric array for a large numeric list, else None."""
    if not isinstance(value, (list, tuple)) or len(value) < DEFAULT_ARRAY_THRESHOLD:
        return None
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        return None
    if array.ndim == 0 or array.size < DEFAULT_ARRAY_THRESHOLD:
        return None
    if array.dtype.hasobject or array.dtype.kind not in "biufc":
        return None
    return array


def _json_inline_array(array: np.ndarray) -> dict[str, Any]:
    if array.dtype.hasobject:
        raise PersistenceError("object arrays are never persisted")
    if array.dtype.kind == "c":
        raise PersistenceError("complex arrays must be persisted as blobs")
    return {
        INLINE_ARRAY_KEY: True,
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "data": [_public_scalar(v) for v in array.reshape(-1).tolist()],
    }


def _encode_object_array(
    array: np.ndarray,
    blobs: BlobStore,
    *,
    threshold: int,
    path: str,
) -> dict[str, Any]:
    """Encode object-dtype arrays without ever invoking numpy pickle."""
    flat = array.reshape(-1).tolist()
    if all(isinstance(item, str) for item in flat):
        converted = np.asarray(flat, dtype=str).reshape(array.shape)
        return blobs.write_array(converted, original_type="object", force_blob=True)
    if all(isinstance(item, (bool, int, float, np.bool_, np.integer, np.floating)) for item in flat):
        converted = np.asarray(flat).reshape(array.shape)
        if converted.dtype.hasobject:
            converted = converted.astype(np.float64)
        return blobs.write_array(converted, original_type="object", force_blob=True)
    # Mixed Python objects are kept as a JSON object array; they are not
    # numeric arrays and must never be written as a pickled NPY object.
    return {
        OBJECT_ARRAY_KEY: True,
        "dtype": "object",
        "shape": list(array.shape),
        "data": [
            encode_checkpoint_value(item, blobs, threshold=threshold, path=f"{path}[]")
            for item in flat
        ],
    }


class BlobStore:
    """Content-addressed safe array storage rooted at one run directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.blobs_dir = self.root / "blobs"
        _ensure_directory(self.blobs_dir)

    def _relative(self, path: Path) -> str:
        return path.relative_to(self.root.resolve()).as_posix()

    def write_array(
        self,
        array: np.ndarray,
        *,
        original_type: str = "ndarray",
        threshold: int = DEFAULT_ARRAY_THRESHOLD,
        force_blob: bool = False,
    ) -> dict[str, Any]:
        value = np.asarray(array)
        if value.dtype.hasobject:
            raise PersistenceError("object arrays are not allowed in persisted artifacts")
        if (
            not force_blob
            and value.size <= threshold
            and value.dtype.kind in "biufU"
        ):
            return _json_inline_array(value)

        target_dir = self.blobs_dir
        tmp: Path | None = None
        try:
            tmp, fd = _create_temp_file(target_dir / "array.npy")
            with os.fdopen(fd, "wb", closefd=True) as fh:
                np.save(fh, value, allow_pickle=False)
                fh.flush()
                os.fsync(fh.fileno())
            digest = file_sha256(tmp)
            target = target_dir / f"{digest}.npy"
            if _path_exists(target):
                # A content-addressed target may be damaged by an external
                # process; never silently reuse a file whose bytes changed.
                if file_sha256(target) != digest:
                    _replace_file(tmp, target)
                else:
                    _remove_file(tmp)
            else:
                _replace_file(tmp, target)
            _fsync_directory(target_dir)
        except BaseException:
            if tmp is not None:
                _remove_file(tmp)
            raise
        return {
            ARRAY_REF_KEY: True,
            "path": self._relative(target),
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "sha256": "sha256:" + digest,
            "bytes": _file_size(target),
            "original_type": original_type,
        }

    def load_array(self, ref: dict[str, Any]) -> Any:
        if not _is_array_ref(ref):
            raise PersistenceError("not an array reference")
        path = _safe_relative(self.root, str(ref.get("path", "")))
        if path.suffix.lower() != ".npy":
            raise PersistenceError(f"array blob must be .npy: {ref.get('path')!r}")
        expected_sha = str(ref.get("sha256", ""))
        actual_sha = "sha256:" + file_sha256(path)
        if expected_sha != actual_sha:
            raise PersistenceError(
                f"blob hash mismatch for {ref.get('path')!r}: {expected_sha} != {actual_sha}"
            )
        expected_bytes = ref.get("bytes")
        if expected_bytes is not None and int(expected_bytes) != _file_size(path):
            raise PersistenceError(
                f"blob size mismatch for {ref.get('path')!r}: "
                f"{expected_bytes} != {_file_size(path)}"
            )
        try:
            array = np.load(_win_native(path), allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise PersistenceError(f"cannot load safe NPY blob {ref.get('path')!r}: {exc}") from exc
        if not isinstance(array, np.ndarray) or array.dtype.hasobject:
            raise PersistenceError(f"blob is not a safe numeric/string array: {ref.get('path')!r}")
        expected_dtype = ref.get("dtype")
        expected_shape = ref.get("shape")
        if expected_dtype is not None and array.dtype.str != str(expected_dtype):
            raise PersistenceError(
                f"blob dtype mismatch for {ref.get('path')!r}: "
                f"{array.dtype.str} != {expected_dtype}"
            )
        if expected_shape is not None and list(array.shape) != list(expected_shape):
            raise PersistenceError(
                f"blob shape mismatch for {ref.get('path')!r}: "
                f"{list(array.shape)} != {list(expected_shape)}"
            )
        original_type = ref.get("original_type", "ndarray")
        if original_type == "object":
            return np.asarray(
                array.astype(object).tolist(), dtype=object
            ).reshape(tuple(array.shape))
        if original_type == "list":
            return array.tolist()
        if original_type == "tuple":
            return tuple(array.tolist())
        if original_type != "ndarray":
            raise PersistenceError(f"unknown original_type in array ref: {original_type!r}")
        return array

    def externalize_summary(self, value: Any, *, threshold: int = DEFAULT_ARRAY_THRESHOLD) -> Any:
        """Turn large numeric structures in a JSON summary into blob references."""
        if _is_array_ref(value):
            return value
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                return {
                    "__object_array_summary__": True,
                    "dtype": "object",
                    "shape": list(value.shape),
                    "data": [_public_scalar(item) for item in value.reshape(-1).tolist()],
                }
            if value.size > threshold or value.dtype.kind not in "biufU":
                return self.write_array(value)
            return _json_inline_array(value)
        if isinstance(value, np.generic):
            return _public_scalar(value)
        if isinstance(value, float):
            return _public_scalar(value)
        if _is_ndarray_marker(value):
            try:
                array = np.asarray(value.get("data"))
                if value.get("dtype"):
                    array = array.astype(np.dtype(str(value["dtype"])), copy=False)
            except (TypeError, ValueError) as exc:
                raise PersistenceError(f"invalid ndarray marker: {exc}") from exc
            if array.dtype.hasobject:
                return value
            if array.size > threshold or array.dtype.kind == "c":
                return self.write_array(array)
            return value
        if isinstance(value, dict):
            return {
                str(key): self.externalize_summary(item, threshold=threshold)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            numeric = _numeric_list(value)
            if numeric is not None and numeric.size > threshold:
                original_type = "tuple" if isinstance(value, tuple) else "list"
                return self.write_array(numeric, original_type=original_type)
            return [self.externalize_summary(item, threshold=threshold) for item in value]
        if isinstance(value, Path):
            return str(value)
        return value

    def externalize_document(self, payload: Any) -> Any:
        return self.externalize_summary(payload)

    def summarize_value(self, value: Any, *, threshold: int = DEFAULT_ARRAY_THRESHOLD) -> Any:
        """Build a compact artifact summary without serializing live objects."""
        if _is_ndarray_marker(value):
            return self.externalize_summary(value, threshold=threshold)
        if is_dataclass(value) and hasattr(value, "summary"):
            summary = value.summary()
            return self.externalize_summary(summary, threshold=threshold)
        if isinstance(value, dict):
            return {
                str(key): self.summarize_value(item, threshold=threshold)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            numeric = _numeric_list(value)
            if numeric is not None and numeric.size > threshold:
                original_type = "tuple" if isinstance(value, tuple) else "list"
                return self.write_array(numeric, original_type=original_type)
            return [self.summarize_value(item, threshold=threshold) for item in value]
        if isinstance(value, np.ndarray):
            return self.externalize_summary(value, threshold=threshold)
        return self.externalize_summary(value, threshold=threshold)

    def write_checkpoint(
        self,
        step_id: str,
        outputs: dict[str, Any],
        *,
        metrics: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
        threshold: int = DEFAULT_ARRAY_THRESHOLD,
    ) -> dict[str, Any]:
        safe = _safe_component(step_id)
        safe = f"{safe}-{hashlib.sha256(step_id.encode('utf-8')).hexdigest()[:10]}"
        target = self.root / "checkpoints" / f"{safe}.json"
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "step_id": step_id,
            "created_at": utc_now(),
            "outputs": encode_checkpoint_value(outputs, self, threshold=threshold),
            "metrics": encode_checkpoint_value(metrics or {}, self, threshold=threshold),
            "warnings": list(warnings or []),
        }
        atomic_write_json(target, payload)
        return {
            "step_id": step_id,
            "path": target.relative_to(self.root.resolve()).as_posix(),
            "sha256": "sha256:" + file_sha256(target),
            "bytes": _file_size(target),
        }

    def read_checkpoint(self, info: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(info, dict):
            raise PersistenceError("checkpoint record is not an object")
        path = _safe_relative(self.root, str(info.get("path", "")))
        expected = str(info.get("sha256", ""))
        actual = "sha256:" + file_sha256(path)
        if expected != actual:
            raise PersistenceError(
                f"checkpoint hash mismatch for {info.get('path')!r}: {expected} != {actual}"
            )
        if info.get("bytes") is not None and int(info["bytes"]) != _file_size(path):
            raise PersistenceError(
                f"checkpoint size mismatch for {info.get('path')!r}: "
                f"{info['bytes']} != {_file_size(path)}"
            )
        try:
            payload = json.loads(_read_text_file(path))
        except (OSError, ValueError) as exc:
            raise PersistenceError(f"cannot read checkpoint {info.get('path')!r}: {exc}") from exc
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise PersistenceError(
                f"unsupported checkpoint schema in {info.get('path')!r}: "
                f"{payload.get('schema_version')!r}"
            )
        if payload.get("step_id") != info.get("step_id"):
            raise PersistenceError(
                f"checkpoint step mismatch in {info.get('path')!r}: "
                f"{payload.get('step_id')!r} != {info.get('step_id')!r}"
            )
        return decode_checkpoint_value(payload, self)


def _safe_component(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
    return safe or "item"


def _encode_float(value: float) -> Any:
    if math.isnan(value):
        return {FLOAT_SPECIAL_KEY: "nan"}
    if math.isinf(value):
        return {FLOAT_SPECIAL_KEY: "inf" if value > 0 else "-inf"}
    return value


def _decode_float(value: Any) -> float:
    if isinstance(value, dict) and FLOAT_SPECIAL_KEY in value:
        marker = value[FLOAT_SPECIAL_KEY]
        if marker == "nan":
            return float("nan")
        if marker == "inf":
            return float("inf")
        if marker == "-inf":
            return float("-inf")
        raise PersistenceError(f"invalid special float marker: {marker!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PersistenceError(f"invalid float payload: {value!r}")
    return float(value)


def encode_checkpoint_value(
    value: Any,
    blobs: BlobStore,
    *,
    threshold: int = DEFAULT_ARRAY_THRESHOLD,
    path: str = "$",
) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return _encode_float(float(value))
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return _encode_float(float(value))
    if isinstance(value, np.complexfloating):
        return {
            COMPLEX_KEY: [
                _encode_float(float(value.real)),
                _encode_float(float(value.imag)),
            ]
        }
    if isinstance(value, complex):
        return {
            COMPLEX_KEY: [_encode_float(float(value.real)), _encode_float(float(value.imag))]
        }
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return _encode_object_array(value, blobs, threshold=threshold, path=path)
        if value.dtype.kind not in "biufU" or value.size > threshold:
            return blobs.write_array(value, force_blob=True)
        return _json_inline_array(value)
    if isinstance(value, Path):
        return {PATH_KEY: str(value)}
    if isinstance(value, (bytes, bytearray)):
        return {BYTES_KEY: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, tuple):
        return {
            TUPLE_KEY: [
                encode_checkpoint_value(item, blobs, threshold=threshold, path=f"{path}[{i}]")
                for i, item in enumerate(value)
            ]
        }
    if isinstance(value, list):
        numeric = _numeric_list(value)
        if numeric is not None and numeric.size > threshold:
            return blobs.write_array(numeric, original_type="list", force_blob=True)
        return [
            encode_checkpoint_value(item, blobs, threshold=threshold, path=f"{path}[{i}]")
            for i, item in enumerate(value)
        ]
    if isinstance(value, dict):
        encoded: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PersistenceError(f"non-string metadata key at {path}: {key!r}")
            encoded[key] = encode_checkpoint_value(
                item, blobs, threshold=threshold, path=f"{path}.{key}"
            )
        return encoded
    if is_dataclass(value):
        cls = type(value)
        allowed = _DATACLASSES.get(cls.__name__)
        if allowed is not cls:
            raise PersistenceError(
                f"dataclass {cls.__module__}.{cls.__name__} at {path} is not on the checkpoint allowlist"
            )
        return {
            DATACLASS_KEY: cls.__name__,
            "fields": {
                field.name: encode_checkpoint_value(
                    getattr(value, field.name),
                    blobs,
                    threshold=threshold,
                    path=f"{path}.{field.name}",
                )
                for field in fields(value)
            },
        }
    raise PersistenceError(
        f"unsupported checkpoint type {type(value).__name__} at {path}; refusing silent data loss"
    )


def decode_checkpoint_value(value: Any, blobs: BlobStore) -> Any:
    if isinstance(value, list):
        return [decode_checkpoint_value(item, blobs) for item in value]
    if not isinstance(value, dict):
        return value
    if _is_array_ref(value):
        return blobs.load_array(value)
    if _is_inline_array(value):
        array = np.asarray(value.get("data"), dtype=np.dtype(str(value.get("dtype"))))
        try:
            return array.reshape(tuple(int(x) for x in value.get("shape", [])))
        except (TypeError, ValueError) as exc:
            raise PersistenceError(f"invalid inline array shape: {exc}") from exc
    if value.get(OBJECT_ARRAY_KEY) is True:
        data = [
            decode_checkpoint_value(item, blobs)
            for item in value.get("data", [])
        ]
        array = np.empty(len(data), dtype=object)
        array[:] = data
        try:
            return array.reshape(tuple(int(x) for x in value.get("shape", [])))
        except (TypeError, ValueError) as exc:
            raise PersistenceError(f"invalid object array shape: {exc}") from exc
    if DATACLASS_KEY in value:
        name = str(value[DATACLASS_KEY])
        cls = _DATACLASSES.get(name)
        if cls is None:
            raise PersistenceError(f"unknown checkpoint dataclass: {name!r}")
        raw_fields = value.get("fields")
        if not isinstance(raw_fields, dict):
            raise PersistenceError(f"invalid checkpoint fields for {name}")
        decoded = {
            key: decode_checkpoint_value(item, blobs) for key, item in raw_fields.items()
        }
        try:
            return cls(**decoded)
        except (TypeError, ValueError, KeyError) as exc:
            raise PersistenceError(f"cannot reconstruct checkpoint dataclass {name}: {exc}") from exc
    if TUPLE_KEY in value:
        return tuple(decode_checkpoint_value(item, blobs) for item in value[TUPLE_KEY])
    if COMPLEX_KEY in value:
        parts = value[COMPLEX_KEY]
        if not isinstance(parts, list) or len(parts) != 2:
            raise PersistenceError("invalid complex checkpoint value")
        return complex(_decode_float(parts[0]), _decode_float(parts[1]))
    if FLOAT_SPECIAL_KEY in value:
        return _decode_float(value)
    if PATH_KEY in value:
        return Path(str(value[PATH_KEY]))
    if BYTES_KEY in value:
        try:
            return base64.b64decode(str(value[BYTES_KEY]), validate=True)
        except Exception as exc:
            raise PersistenceError(f"invalid base64 checkpoint bytes: {exc}") from exc
    return {str(key): decode_checkpoint_value(item, blobs) for key, item in value.items()}


def _build_dataclass_allowlist() -> dict[str, type]:
    names = [
        "Event",
        "Signal",
        "Epochs",
        "FeatureSet",
        "QualityReport",
        "SpectralResult",
        "TimeFrequencyResult",
        "ConnectivityResult",
        "CausalResult",
        "StatsResult",
        "ModelResult",
        "Figure",
        "ReportResult",
        "SourceEstimate",
        "SleepResult",
        "SeizureEvent",
        "SeizureResult",
        "DelineationResult",
        "AAMIResult",
        "AttributionResult",
        "ComplianceResult",
        "AnalysisPlan",
        "StepSpec",
        "IdentificationResult",
        "StreamDecision",
        "IntentResolution",
        "IntentMatch",
        "RuleTraceEntry",
    ]
    return {name: getattr(contracts, name) for name in names}


_DATACLASSES = _build_dataclass_allowlist()


class RunLock:
    """Exclusive writer lock backed by an OS advisory byte lock.

    The lock survives as a small JSON file, but ownership is enforced by the
    operating system (``flock`` on POSIX, ``msvcrt.locking`` on Windows).  A
    hard exit therefore releases ownership automatically; the next process can
    acquire the same file even though its old PID metadata remains.
    """

    def __init__(self, workdir: str | Path) -> None:
        self.workdir = Path(workdir)
        self.path = self.workdir / "run.lock"
        self.token = uuid.uuid4().hex
        self.acquired = False
        self._fh = None

    def _read_info(self) -> dict[str, Any] | None:
        try:
            payload = json.loads(_read_text_file(self.path))
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    def _try_lock(self):
        if _path_is_link(self.path):
            raise LockError(f"run lock must not be a symlink: {self.path}")
        try:
            fh = open(_win_native(self.path), "a+b")
        except OSError as exc:
            raise LockError(f"cannot open run lock {self.path}: {exc}") from exc
        try:
            if os.name == "nt":
                import msvcrt

                if _file_size(self.path) == 0:
                    fh.write(b"\n")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, IOError):
            fh.close()
            return None
        return fh

    def acquire(self) -> "RunLock":
        _ensure_directory(self.workdir)
        fh = self._try_lock()
        if fh is None:
            info = self._read_info() or {}
            raise LockError(
                f"active writer owns {self.workdir}: pid={info.get('pid', '?')} "
                f"started_at={info.get('started_at', '?')}"
            )
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(
                json.dumps(
                    {
                        "token": self.token,
                        "pid": os.getpid(),
                        "started_at": utc_now(),
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
            )
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            fh.close()
            raise
        self._fh = fh
        self.acquired = True
        return self

    def release(self) -> None:
        if not self.acquired:
            return
        fh = self._fh
        assert fh is not None
        token_ok = False
        try:
            fh.seek(0)
            raw = fh.read()
            info = json.loads(raw.decode("utf-8")) if raw else None
            token_ok = isinstance(info, dict) and info.get("token") == self.token
        except (OSError, ValueError):
            token_ok = False
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()
            self._fh = None
        self.acquired = False
        if not token_ok:
            raise LockError(f"run lock token changed: {self.path}")

    def __enter__(self) -> "RunLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def create_run_directory(
    *,
    workdir: str | Path | None = None,
    runs_dir: str | Path | None = None,
    run_id: str | None = None,
) -> tuple[Path, str]:
    """Create a new run directory exclusively; never reuse a non-empty one."""
    if workdir is not None:
        path = Path(workdir)
        if _path_is_link(path):
            raise RunDirectoryError(f"run output must not be a symlink: {path}")
        if _path_exists(path):
            if not _path_is_dir(path):
                raise RunDirectoryError(f"run output is not a directory: {path}")
            if _iter_children(path):
                raise RunDirectoryError(
                    f"run output already exists and is not empty: {path}; "
                    "use --resume for an interrupted run"
                )
        else:
            try:
                _mkdir_durable(path, exist_ok=False)
            except FileExistsError:
                if _iter_children(path):
                    raise RunDirectoryError(f"run output already exists: {path}")
        rid = run_id or path.name
        return _resolve_directory(path), rid

    root = Path(runs_dir or "runs")
    _ensure_directory(root)
    for _ in range(50):
        rid = run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        path = root / rid
        try:
            _mkdir_durable(path, exist_ok=False, parents=False)
            return _resolve_directory(path), rid
        except FileExistsError:
            if run_id:
                raise RunDirectoryError(f"run directory already exists: {path}") from None
    raise RunDirectoryError(f"could not allocate a unique run directory under {root}")


def open_resume_directory(workdir: str | Path) -> Path:
    path = Path(workdir)
    if not _path_exists(path) or not _path_is_dir(path):
        raise RunDirectoryError(f"resume directory does not exist: {path}")
    if _path_is_link(path):
        raise RunDirectoryError(f"resume directory must not be a symlink: {path}")
    return _resolve_directory(path)


def _resolve_directory(path: Path) -> Path:
    """Resolve without failing on extended-length Windows paths."""
    try:
        return path.resolve()
    except OSError:
        if os.name != "nt":
            raise
        return Path(os.path.abspath(os.fspath(path)))
