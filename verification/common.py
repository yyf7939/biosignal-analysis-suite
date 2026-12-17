"""Shared helpers for the independent verification suite."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUX_CHANNELS = {"A1-A2", "A2-A1"}


def repo_root() -> Path:
    return ROOT


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(jsonable(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def jsonable(value: Any) -> Any:
    """Convert numpy/path values into JSON-safe primitives recursively."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def ndarray(value: Any) -> np.ndarray:
    """Decode the serialized ``{"__ndarray__": ...}`` convention."""
    if isinstance(value, dict) and value.get("__ndarray__"):
        data = np.asarray(value.get("data", []), dtype=float)
        shape = value.get("shape")
        if shape:
            data = data.reshape(tuple(int(item) for item in shape))
        return data
    return np.asarray(value, dtype=float)


def relative_error(expected: float, actual: float) -> float:
    denominator = max(abs(float(expected)), 1e-15)
    return abs(float(actual) - float(expected)) / denominator


def close(expected: float, actual: float, rtol: float, atol: float) -> bool:
    return bool(np.isclose(float(actual), float(expected), rtol=rtol, atol=atol, equal_nan=False))


def max_abs(values: list[float]) -> float:
    return max((abs(float(value)) for value in values), default=0.0)


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return "—"
        if number != 0.0 and (abs(number) < 1e-4 or abs(number) >= 1e5):
            return f"{number:.{digits}e}"
        return f"{number:.{digits}f}"
    text = str(value)
    return text if len(text) <= 160 else text[:157] + "..."


def relpath(path: str | Path, root: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None

