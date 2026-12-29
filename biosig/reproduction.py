"""Fresh computation against a completed, locally trusted run. Never restore its models."""
from __future__ import annotations

import html
import json
import re
from importlib import metadata
from pathlib import Path
from typing import Any

from .contracts import AnalysisRequest, checksum, sha256_text
from .persistence import BlobStore, atomic_write_json, file_sha256, open_resume_directory
from .rules.store import RuleStore, RulesetSnapshot

_FOLDERS = {"artifacts", "checkpoints", "blobs", "models", "figures", "qc_figures"}
_FILES = {
    "label_alignment.json", "approved_label_map.json",
    "paired_spectral.json", "extension.json", "results.json", "manifest.json", "model_registry.json", "figure_index.json",
    "qc_record_index.json", "qc_figure_index.json", "report.md", "report.html",
}
_SETTINGS = (
    "request_sha256", "plan_sha256", "rules", "activation", "evaluated_at",
    "routing_id", "execution", "config", "step_ids",
)


class ReproductionError(ValueError):
    """A reference or candidate is unsuitable for exact comparison."""


def execution_identity() -> dict:
    # A dirty working tree or an unpacked source tree has no unique Git release ID.
    package = Path(__file__).resolve().parent
    files = {
        p.relative_to(package).as_posix(): file_sha256(p)
        for p in package.rglob("*")
        if p.suffix in {".py", ".css", ".svg", ".yaml", ".json"} and p.is_file()
    }
    versions = {}
    for name in ("joblib", "threadpoolctl", "pillow", "openpyxl", "mne", "torch", "braindecode"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"package_sha256": checksum(files), "additional_packages": versions}


def replay_settings(store: RuleStore, reference: dict | None, run_id: str,
                    started_at: str) -> tuple[RulesetSnapshot, str]:
    if reference is None:
        snapshot = store.load_active()
        snapshot.evaluated_at = started_at
        return snapshot, run_id
    version = reference["rules"]["version"]
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", version):
        raise ReproductionError("invalid ruleset version")
    snapshot = store.load_version(version)
    if snapshot.hash != reference["rules"]["hash"]:
        raise ReproductionError("original ruleset hash changed")
    # Pin temporal validity and canary assignment without activating the archived rules.
    snapshot.activation = reference["activation"]
    snapshot.evaluated_at = reference["evaluated_at"]
    return snapshot, reference["routing_id"]


def verify_settings(reference: dict, candidate: dict) -> None:
    for key in ("inputs_sha256", "annotations_sha256", "random_seed", "runtime", "rules"):
        if reference["provenance"][key] != candidate["provenance"][key]:
            raise ReproductionError(f"changed {key} since original run")
    for key in _SETTINGS:
        if checksum(reference[key]) != checksum(candidate[key]):
            raise ReproductionError(f"changed {key} since original run")


def _inventory(root: Path) -> dict[str, str]:
    paths = [root / name for name in _FILES if (root / name).exists()]
    paths.extend(root.glob("BS-*.biosig.json"))
    for name in _FOLDERS:
        folder = root / name
        if folder.is_symlink():
            raise ReproductionError(f"unexpected linked output: {name}")
        if folder.is_dir():
            paths.extend(p for p in folder.rglob("*") if p.is_file())
    result = {}
    for path in sorted(paths):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ReproductionError(f"unexpected linked output: {path}")
        result[path.relative_to(root).as_posix()] = "sha256:" + file_sha256(path)
    return result


def _identity(state: dict) -> str:
    keys = (*_SETTINGS, "run_id", "provenance_sha256", "files")
    if "analysis_seed" in state:
        keys += ("analysis_seed", "seed_bound")
    return checksum({k: state[k] for k in keys})


def freeze_run(root: Path, state: dict) -> None:
    state["files"] = _inventory(root)
    state["reproduction_sha256"] = _identity(state)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _differences(first: dict, second: dict) -> list[str]:
    return sorted(k for k in first.keys() | second.keys() if first.get(k) != second.get(k))


def _expand_lists(value: Any, blobs: BlobStore) -> Any:
    # ArtifactStore may have compacted large numeric request/plan lists.
    if isinstance(value, dict):
        if value.get("__array_ref__") and value.get("original_type") == "list":
            return blobs.load_array(value)
        return {k: _expand_lists(v, blobs) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_lists(v, blobs) for v in value]
    return value


def _check_reference(root: Path, state: dict | None, *, require_same_execution: bool = True) -> None:
    if not state or state.get("phase") != "complete":
        raise ReproductionError("reference must be a completed run")
    if not state.get("reproduction_sha256"):
        raise ReproductionError("no complete reproduction record; run the original request as a new baseline")
    if state["reproduction_sha256"] != _identity(state):
        raise ReproductionError("reference settings or file list changed")
    for key in ("request", "provenance", "plan"):
        data = dict(state[key])
        if key == "plan":
            data.pop("created_at", None)
        if checksum(data) != state[key + "_sha256"]:
            if not (root / "blobs").is_dir():
                raise ReproductionError(f"reference {key} changed")
            data = _expand_lists(data, BlobStore(root))
            if checksum(data) != state[key + "_sha256"]:
                raise ReproductionError(f"reference {key} changed")
            if key == "request":
                state[key] = data
    inventory = _inventory(root)
    if not require_same_execution and "paired_spectral.json" not in state["files"]:
        # Older inventories covered the paired report but omitted this sidecar.
        inventory.pop("paired_spectral.json", None)
    changed = _differences(state["files"], inventory)
    if changed:
        raise ReproductionError("reference files changed or missing: " + ", ".join(changed))
    for name in ("manifest.json", "results.json"):
        doc = _read(root / name)
        if (doc["status"], doc["delivery_status"], doc["run_id"]) != ("success", "complete", state["run_id"]):
            raise ReproductionError(f"incomplete or inconsistent {name}")
    if not {"report.md", "report.html"} <= state["files"].keys():
        raise ReproductionError("reference lacks required reports")
    inputs = state["provenance"]["inputs"]
    if not inputs or any(not row["source_available"] or not row["files"]
                         or not all(f["available"] for f in row["files"]) for row in inputs):
        raise ReproductionError("reference lacks verifiable input files")
    if require_same_execution and state["execution"] != execution_identity():
        raise ReproductionError("runtime code or additional dependency versions changed")


def _relative(name: str, run_id: str) -> str:
    prefix = f"models/{run_id}_"
    if name.startswith(prefix):
        return "models/{run}_" + name[len(prefix):]
    return name


def _paths(value: Any, root: Path, run_id: str) -> Any:
    if isinstance(value, dict):
        return {k: _paths(v, root, run_id) for k, v in value.items()}
    if isinstance(value, list):
        return [_paths(v, root, run_id) for v in value]
    if isinstance(value, str) and value.startswith(str(root)):
        path = Path(value)
        if path.is_relative_to(root):
            return "{out}/" + _relative(path.relative_to(root).as_posix(), run_id)
    return value


def _document(root: Path, name: str, run_id: str) -> str:
    doc = _read(root / name)
    # Only strip volatile fields at their known locations. Metrics and annotations
    # with names such as "elapsed_ms" must still compare exactly.
    doc.pop("created_at", None)
    if name in _FILES:
        doc.pop("run_id", None)
    if name in {"manifest.json", "results.json"}:
        # The runtime package digest was verified separately. Git working tree
        # metadata and interpreter location may differ between identical installs.
        doc["provenance"].pop("code", None)
        doc.pop("provenance_sha256")
        for step in doc["steps"]:
            for key in ("started_at", "ended_at", "elapsed_ms"):
                step.pop(key, None)
        if name == "manifest.json":
            for key in ("started_at", "ended_at", "elapsed_ms"):
                doc.pop(key, None)
            doc["environment"].pop("executable", None)
            doc["plan"].pop("created_at", None)
            for item in doc["artifacts"].values():
                item.pop("created_at", None)
    if name in {"model_registry.json", "results.json"}:
        for model in doc.get("models", doc.get("trusted_models", [])):
            model.pop("run_id", None)
            model.pop("registered_at", None)
    if name == "qc_figure_index.json":
        if doc.pop("source_qc_record_index_sha256") != "sha256:" + file_sha256(root / "qc_record_index.json"):
            raise ReproductionError("QC index checksum mismatch")
    return checksum(_paths(doc, root, run_id))


def _report(root: Path, name: str, run_id: str) -> str:
    text = (root / name).read_text(encoding="utf-8")
    if name == "report.md":
        text = text.replace(f"运行 ID：`{run_id}`", "运行 ID：{run}", 1)
        text = text.replace(f"| 工作目录 | {root} |", "| 工作目录 | {out} |", 1)
    else:
        text = text.replace(f"运行 ID：<code>{html.escape(run_id)}</code>", "运行 ID：{run}", 1)
        text = text.replace(f"工作目录</td><td>{html.escape(str(root))}</td>", "工作目录</td><td>{out}</td>", 1)
    return sha256_text(re.sub(r"生成时间：\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", "生成时间：{time}", text, count=1))


def fingerprints(root: Path, state: dict) -> dict:
    run_id = state["run_id"]
    digests = {}
    for name, digest in state["files"].items():
        if name.endswith(".json"):
            digest = _document(root, name, run_id)
        elif name in {"report.md", "report.html"}:
            digest = _report(root, name, run_id)
        digests[_relative(name, run_id)] = digest
    return digests


def _group(name: str) -> str:
    if name.endswith((".png", ".svg", ".npy", ".joblib")):
        return name.rsplit(".", 1)[1]
    if name in {"report.md", "report.html"}:
        return "reports"
    return name.split("/", 1)[0] if "/" in name else "indexes_and_results"


def reproduce(orchestrator, source: Path, out: Path, trusted_models: list[str] | None = None) -> dict:
    source = open_resume_directory(source)
    if out.resolve().is_relative_to(source):
        raise ReproductionError("output must be outside the reference run")
    reference = orchestrator._read_state(source)
    _check_reference(source, reference)
    trusted = orchestrator._resume_trusted_model_inputs(reference, trusted_models)
    request = AnalysisRequest.from_dict(reference["request"])
    expected = fingerprints(source, reference)
    result = orchestrator.run(
        request, workdir=out, fail_fast=reference["config"]["fail_fast"],
        trusted_model_paths=trusted, _reference=reference,
    )
    candidate = orchestrator._read_state(result.workdir)
    if not candidate.get("reproduction_sha256"):
        problems = ["new run did not deliver a complete result"]
        actual = {}
        code = 1 if result.manifest.status == "failed" else 2
    else:
        _check_reference(result.workdir, candidate)
        _check_reference(source, reference)
        actual = fingerprints(result.workdir, candidate)
        problems = _differences(expected, actual)
        code = 2 if problems else 0
    groups = {}
    for name in sorted(expected.keys() | actual.keys()):
        group = groups.setdefault(_group(name), {"compared": 0, "matched": 0})
        group["compared"] += 1
        group["matched"] += int(expected.get(name) == actual.get(name))
    report = {
        "groups": groups,
        "source_run": reference["run_id"], "run_id": result.manifest.run_id,
        "source_dir": str(source), "workdir": str(result.workdir),
        "matched": code == 0, "exit_code": code, "differences": problems,
        "checked_files": len(actual), "steps": len(result.manifest.steps),
        "reference_sha256": checksum(expected), "candidate_sha256": checksum(actual),
        "seed": request.seed, "rules": candidate["rules"],
        "runtime": candidate["provenance"]["runtime"],
        "package_sha256": candidate["execution"]["package_sha256"],
        "request_sha256": candidate["request_sha256"], "plan_sha256": candidate["plan_sha256"],
        "inputs_sha256": candidate["provenance"]["inputs_sha256"],
        "annotations_sha256": candidate["provenance"]["annotations_sha256"],
    }
    atomic_write_json(result.workdir / "reproduction.json", report)
    return report
