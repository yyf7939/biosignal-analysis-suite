"""Deterministic, path-free run provenance.

The provenance record is intentionally independent of run IDs and wall-clock
timestamps so two runs over the same code, rules, dependencies, seed, input
files, and annotations produce the same ``provenance_sha256``.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from .contracts import AnalysisRequest, Signal, checksum, jsonable
from .ingest import LoadedDataset

PROVENANCE_SCHEMA_VERSION = "provenance/1"
_ANNOTATION_ROLES = frozenset({"events_sidecar", "annotations", "events_tsv", "npy_sidecar", "fnirs_sidecar"})
_ANNOTATION_SOURCE_LABELS = {
    "events_sidecar": "edf_sidecar",
    "annotations": "wfdb_atr",
    "events_tsv": "bids_events_tsv",
    "npy_sidecar": "npy_sidecar",
    "fnirs_sidecar": "fnirs_sidecar",
}
_DEPENDENCIES = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("matplotlib", "matplotlib"),
    ("PyYAML", "yaml"),
    ("h5py", "h5py"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _git_command(root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_identity(root: Path) -> dict[str, Any]:
    """Read local Git metadata without changing config or requiring a commit."""

    if not (root / ".git").exists() or not (root / "pyproject.toml").is_file():
        return {
            "available": False,
            "reason": "not a source checkout",
            "commit": None,
            "commit_available": False,
            "dirty": None,
        }
    top = _git_command(root, "rev-parse", "--show-toplevel")
    if top is None or top.returncode != 0:
        return {
            "available": False,
            "reason": "git metadata unavailable",
            "commit": None,
            "commit_available": False,
            "dirty": None,
        }
    try:
        top_path = Path(top.stdout.strip()).resolve()
    except OSError:
        top_path = None
    if top_path != root.resolve():
        return {
            "available": False,
            "reason": "package root is not the git work tree",
            "commit": None,
            "commit_available": False,
            "dirty": None,
        }
    commit_result = _git_command(root, "rev-parse", "--verify", "HEAD")
    commit = (
        commit_result.stdout.strip()
        if commit_result is not None and commit_result.returncode == 0
        else None
    )
    status_result = _git_command(root, "status", "--porcelain", "--untracked-files=normal")
    dirty = (
        bool(status_result.stdout.strip())
        if status_result is not None and status_result.returncode == 0
        else None
    )
    return {
        "available": True,
        "reason": "" if commit else "git HEAD unavailable (no commit yet)",
        "commit": commit,
        "commit_available": bool(commit),
        "dirty": dirty,
    }


@lru_cache(maxsize=1)
def _wheel_release() -> dict[str, Any]:
    """Hash installed distribution files to identify a wheel without its path."""

    try:
        distribution = metadata.distribution("biosignal-analysis-suite")
    except metadata.PackageNotFoundError:
        return {
            "available": False,
            "reason": "distribution metadata unavailable",
            "release_id": None,
            "file_count": 0,
        }
    rows: list[list[str]] = []
    for item in distribution.files or ():
        relative = item.as_posix()
        if relative.startswith("../") or "/__pycache__/" in f"/{relative}/":
            continue
        if relative.endswith((".pyc", ".pyo")):
            continue
        if relative.endswith(("/RECORD", "/INSTALLER", "/REQUESTED", "/direct_url.json")):
            continue
        path = Path(distribution.locate_file(item))
        if not path.is_file():
            continue
        rows.append([relative, _sha256_file(path)])
    if not rows:
        return {
            "available": False,
            "reason": "distribution file list is empty",
            "release_id": None,
            "file_count": 0,
        }
    digest = checksum(sorted(rows))
    return {
        "available": True,
        "reason": "",
        "release_id": "wheel:" + digest.removeprefix("sha256:"),
        "file_count": len(rows),
    }


def _code_identity() -> dict[str, Any]:
    package_root = Path(__file__).resolve().parents[1]
    from . import __version__ as package_version
    git = _git_identity(package_root)
    # A source export can shadow another installed wheel on sys.path.
    if (package_root / "pyproject.toml").is_file():
        if git["available"] and git["commit"]:
            dirty = bool(git["dirty"])
            release_id = f"git:{git['commit']}" + ("+dirty" if dirty else "")
            return {
                "source_kind": "git",
                "package_version": package_version,
                "release_id": release_id,
                "release_id_available": True,
                "reproducible": not dirty,
                "git": git,
            }
        return {
            "source_kind": "source",
            "package_version": package_version,
            "release_id": None,
            "release_id_available": False,
            "reproducible": False,
            "git": git,
        }
    wheel = _wheel_release()
    return {
        "source_kind": "wheel" if wheel["available"] else "unknown",
        "package_version": package_version,
        "release_id": wheel["release_id"],
        "release_id_available": wheel["available"],
        "reproducible": wheel["available"],
        "wheel": {
            "file_count": wheel["file_count"],
            "reason": wheel["reason"],
        },
        "git": {
            "available": False,
            "reason": "no git checkout for installed wheel",
            "commit": None,
            "commit_available": False,
            "dirty": None,
        },
    }


def _dependency_versions() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for distribution_name, module_name in _DEPENDENCIES:
        try:
            packages[distribution_name] = metadata.version(distribution_name)
        except metadata.PackageNotFoundError:
            try:
                module = __import__(module_name)
                packages[distribution_name] = str(getattr(module, "__version__", "unknown"))
            except Exception:
                packages[distribution_name] = "not installed"
    return {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()}",
        "packages": packages,
    }


def _source_path(signal: Signal) -> Path | None:
    meta = signal.metadata if isinstance(signal.metadata, dict) else {}
    for key in ("bids_path", "source_path", "source"):
        raw = meta.get(key)
        if not raw:
            continue
        try:
            candidate = Path(str(raw)).expanduser()
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


def _format_for(signal: Signal, path: Path) -> str:
    meta = signal.metadata if isinstance(signal.metadata, dict) else {}
    declared = str(meta.get("format") or "").lower()
    suffix = path.suffix.lower().lstrip(".")
    if declared == "bids" or meta.get("bids_path"):
        return f"bids_{suffix or 'unknown'}"
    if declared in {"edf", "bdf", "wfdb", "npz", "npy", "csv", "xlsx"}:
        return declared
    return suffix or "unknown"


class _FileSet:
    def __init__(self) -> None:
        self._entries: dict[tuple[str, Path], dict[str, Any]] = {}
        self.sources: set[str] = set()

    def add(self, path: Path, role: str, *, annotation: bool = False) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        key = (role, resolved)
        if key in self._entries:
            if annotation:
                self.sources.add(role)
            return
        try:
            entry = {
                "role": role,
                "sha256": _sha256_file(resolved),
                "bytes": resolved.stat().st_size,
                "available": True,
            }
        except OSError:
            entry = {
                "role": role,
                "sha256": None,
                "bytes": None,
                "available": False,
            }
        self._entries[key] = entry
        if annotation:
            self.sources.add(role)

    def files(self) -> list[dict[str, Any]]:
        return sorted(
            self._entries.values(),
            key=lambda entry: (entry["role"], entry.get("sha256") or "", entry.get("available", False)),
        )

    def annotation_files(self) -> list[dict[str, Any]]:
        return [
            entry
            for entry in self.files()
            if entry["role"] in _ANNOTATION_ROLES and entry.get("available")
        ]


def _add_bids_sidecars(files: _FileSet, path: Path) -> None:
    name = path.name
    for suffix, role, annotation in (
        ("_eeg.json", "eeg_sidecar", False),
        ("_channels.tsv", "channels_tsv", False),
        ("_events.tsv", "events_tsv", True),
    ):
        marker = "_eeg" + path.suffix
        if marker not in name:
            continue
        sidecar = path.with_name(name.replace(marker, suffix))
        if sidecar.is_file():
            files.add(sidecar, role, annotation=annotation)
    for parent in (path.parent, *path.parents):
        participants = parent / "participants.tsv"
        if participants.is_file():
            files.add(participants, "participants_tsv")
            break
    for parent in (path.parent, *path.parents):
        description = parent / "dataset_description.json"
        if description.is_file():
            files.add(description, "dataset_description")
            break


def _add_edf_sidecar(files: _FileSet, path: Path) -> None:
    sidecar = Path(str(path) + ".events.json")
    if sidecar.is_file():
        files.add(sidecar, "events_sidecar", annotation=True)


def _add_wfdb_files(files: _FileSet, path: Path) -> None:
    files.add(path, "header")
    try:
        lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    except OSError:
        lines = []
    first = lines[0].split() if lines else []
    try:
        n_signals = int(first[1]) if len(first) > 1 else 0
    except ValueError:
        n_signals = 0
    for line in lines[1 : 1 + max(0, n_signals)]:
        parts = line.split()
        if not parts:
            continue
        data_path = path.parent / parts[0]
        if data_path.is_file():
            files.add(data_path, "signal_data")
    fallback = path.with_suffix(".dat")
    if fallback.is_file() and not any(
        entry["role"] == "signal_data" and entry.get("available")
        for entry in files.files()
    ):
        files.add(fallback, "signal_data")
    atr = path.with_suffix(".atr")
    if atr.is_file():
        files.add(atr, "annotations", annotation=True)


def _add_npy_sidecar(files: _FileSet, path: Path) -> None:
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        files.add(sidecar, "npy_sidecar", annotation=True)


def _add_workbook_metadata(files: _FileSet, path: Path) -> None:
    demographics = path.parent / "Demographics.xlsx"
    if demographics.is_file() and demographics.resolve() != path.resolve():
        files.add(demographics, "demographics_workbook")


def _annotation_sources(request: AnalysisRequest, signal: Signal, discovered: set[str]) -> list[str]:
    sources = {_ANNOTATION_SOURCE_LABELS.get(role, role) for role in discovered}
    for record in request.signals:
        if record.signal_id == signal.signal_id and record.events:
            sources.add("request")
    if not sources and signal.events:
        sources.add("embedded")
    if not sources:
        sources.add("none")
    return sorted(sources)


def _input_record(files: _FileSet, signal: Signal, request: AnalysisRequest, fmt: str, path: Path | None,
                  *, optical_dataset: bool = False) -> dict[str, Any]:
    event_rows = [jsonable(event) for event in signal.events]
    annotation_files = files.annotation_files()
    annotations = {
        "sources": _annotation_sources(request, signal, files.sources),
        "count": len(event_rows),
        "events_sha256": checksum(event_rows),
        "files_sha256": checksum(annotation_files) if annotation_files else None,
    }
    if optical_dataset or signal.modality == "FNIRS":
        record = next((r for r in request.signals if r.signal_id == signal.signal_id), None)
        if record:
            fields = {"subject_id", "group", "condition", "task", "visit", "label", "alignment", "physio"}
            inputs = {k: v for k, v in record.metadata.items() if k in fields}
            if inputs:
                annotations["analysis_metadata_sha256"] = checksum(inputs)
    file_rows = files.files()
    return {
        "signal_id": signal.signal_id,
        "modality": str(signal.modality or "UNKNOWN").upper(),
        "format": fmt,
        "source_available": path is not None,
        "files": file_rows,
        "input_sha256": checksum(file_rows),
        "annotations": annotations,
        "bundle_sha256": checksum({"files": file_rows, "annotations": annotations}),
    }


def collect_run_provenance(
    request: AnalysisRequest,
    dataset: LoadedDataset,
    ruleset_version: str,
    ruleset_hash: str,
    seed: int | None = None,
) -> tuple[dict[str, Any], str]:
    """Build a deterministic provenance record and its audit hash."""

    inputs: list[dict[str, Any]] = []
    optical_dataset = any(signal.modality == "FNIRS" for signal in dataset.signals)
    for signal in sorted(dataset.signals, key=lambda item: item.signal_id):
        path = _source_path(signal)
        files = _FileSet()
        fmt = _format_for(signal, path) if path else "unknown"
        if path is not None:
            suffix = path.suffix.lower()
            is_bids = str((signal.metadata or {}).get("format", "")).lower() == "bids" or bool(
                (signal.metadata or {}).get("bids_path")
            )
            if suffix in {".edf", ".bdf"}:
                files.add(path, "signal")
                _add_edf_sidecar(files, path)
            elif suffix == ".hea":
                _add_wfdb_files(files, path)
            elif suffix == ".npy":
                files.add(path, "signal")
                _add_npy_sidecar(files, path)
            elif suffix in {".xlsx", ".xlsm"}:
                files.add(path, "workbook")
                _add_workbook_metadata(files, path)
            else:
                files.add(path, "signal")
            if signal.modality == "FNIRS" and signal.metadata.get("fnirs_sidecar"):
                files.add(Path(signal.metadata["fnirs_sidecar"]), "fnirs_sidecar")
            if is_bids:
                _add_bids_sidecars(files, path)
        inputs.append(
            _input_record(
                files,
                signal,
                request,
                fmt,
                path,
                optical_dataset=optical_dataset,
            )
        )

    cohort_label = request.metadata.get("cohort_labels_path")
    if cohort_label:
        # Include the actual dependent variable file in resume and replay checks.
        label_hash = _sha256_file(Path(cohort_label))
        for entry in inputs:
            entry["annotations"]["cohort_labels_sha256"] = label_hash
            entry["bundle_sha256"] = checksum({"files": entry["files"], "annotations": entry["annotations"]})
    annotations_sha256 = checksum(
        [
            {"signal_id": entry["signal_id"], "annotations": entry["annotations"]}
            for entry in inputs
        ]
    )
    provenance = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "code": _code_identity(),
        "runtime": _dependency_versions(),
        "rules": {"version": ruleset_version, "hash": ruleset_hash},
        "random_seed": int(request.seed if seed is None else seed),
        "inputs": inputs,
        "inputs_sha256": checksum(inputs),
        "annotations_sha256": annotations_sha256,
    }
    return provenance, checksum(provenance)
