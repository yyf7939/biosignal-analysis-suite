"""Level 1: read-only provenance, coverage, and evidence-integrity checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .checks import Recorder
from .common import read_json, relpath, sha256_file

RAW_SUFFIXES = {".edf", ".bdf", ".dat", ".atr", ".arff", ".xlsx", ".npz", ".npy", ".zip"}
MAX_NON_RAW_FILE_BYTES = 5 * 1024 * 1024


def _path(root: Path, relative: str) -> Path:
    return root / relative


def _exists(rec: Recorder, root: Path, relative: str, check_id: str, title: str, dataset: str) -> bool:
    target = _path(root, relative)
    if target.exists():
        return True
    rec.missing(
        check_id,
        1,
        dataset,
        title,
        expected=relative,
        actual=None,
        message="required evidence path is absent",
    )
    return False


def _hash_compare(
    rec: Recorder,
    root: Path,
    relative: str,
    expected: str,
    check_id: str,
    title: str,
    dataset: str,
) -> None:
    target = _path(root, relative)
    if not target.exists():
        rec.missing(check_id, 1, dataset, title, expected=relative, actual=None, message="file absent")
        return
    actual = sha256_file(target)
    if actual == expected:
        rec.passed(
            check_id,
            1,
            dataset,
            title,
            expected=expected,
            actual=actual,
            evidence=[relpath(target, root)],
        )
    else:
        rec.failed(
            check_id,
            1,
            dataset,
            title,
            expected=expected,
            actual=actual,
            message="SHA-256 differs from the pinned evidence version",
            evidence=[relpath(target, root)],
        )


def _check_eegmat_raw(rec: Recorder, root: Path, descriptor: dict[str, Any], skip_raw_hash: bool) -> None:
    raw_dir = _path(root, descriptor["raw_dir"])
    checksum_path = _path(root, descriptor["checksum_file"])
    if not checksum_path.exists():
        rec.missing(
            "L1-EEGMAT-CHECKSUMS",
            1,
            "eegmat",
            "EEGMAT SHA256SUMS present",
            expected=descriptor["checksum_file"],
            actual=None,
        )
        return
    lines = [line.strip() for line in checksum_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    declared = descriptor["declared"]
    edf_lines = [line for line in lines if line.endswith(".edf")]
    if len(lines) == 75 and len(edf_lines) == declared["signals"]:
        rec.passed(
            "L1-EEGMAT-CHECKSUM-COVERAGE",
            1,
            "eegmat",
            "EEGMAT checksum manifest covers all declared files",
            expected={"lines": 75, "edf": declared["signals"]},
            actual={"lines": len(lines), "edf": len(edf_lines)},
            evidence=[descriptor["checksum_file"]],
        )
    else:
        rec.failed(
            "L1-EEGMAT-CHECKSUM-COVERAGE",
            1,
            "eegmat",
            "EEGMAT checksum manifest covers all declared files",
            expected={"lines": 75, "edf": declared["signals"]},
            actual={"lines": len(lines), "edf": len(edf_lines)},
        )
    if skip_raw_hash:
        rec.skipped(
            "L1-EEGMAT-RAW-HASH",
            1,
            "eegmat",
            "EEGMAT raw EDF files match SHA256SUMS",
            message="raw hashing skipped by --skip-raw-hash",
            expected={"files": len(edf_lines)},
        )
        return
    mismatches: list[dict[str, str]] = []
    checked = 0
    for line in lines:
        parts = line.split(None, 1)
        if len(parts) != 2:
            mismatches.append({"file": line, "reason": "malformed checksum line"})
            continue
        expected_hash, filename = parts[0].strip(), parts[1].strip()
        target = raw_dir / filename
        if not target.exists():
            mismatches.append({"file": filename, "reason": "missing"})
            continue
        actual_hash = sha256_file(target)
        checked += 1
        if actual_hash != expected_hash:
            mismatches.append({"file": filename, "reason": "sha256 mismatch"})
    if mismatches:
        rec.failed(
            "L1-EEGMAT-RAW-HASH",
            1,
            "eegmat",
            "EEGMAT raw EDF files match SHA256SUMS",
            expected={"files": len(lines), "mismatches": 0},
            actual={"checked": checked, "mismatches": len(mismatches)},
            message=f"{len(mismatches)} checksum mismatch(es)",
            evidence=[descriptor["checksum_file"]],
        )
    else:
        rec.passed(
            "L1-EEGMAT-RAW-HASH",
            1,
            "eegmat",
            "EEGMAT raw EDF files match SHA256SUMS",
            expected={"files": len(lines), "mismatches": 0},
            actual={"checked": checked, "mismatches": 0},
            evidence=[descriptor["checksum_file"]],
        )


def _check_eegmat_evidence(rec: Recorder, root: Path, descriptor: dict[str, Any]) -> None:
    files = descriptor["files"]
    for key in ("pairs", "results", "manifest", "subject_info"):
        if not _exists(rec, root, files[key], f"L1-EEGMAT-{key.upper()}", f"EEGMAT {key} present", "eegmat"):
            continue
    try:
        pairs = read_json(_path(root, files["pairs"]))
        results = read_json(_path(root, files["results"]))
    except (OSError, ValueError) as exc:
        rec.failed(
            "L1-EEGMAT-STATUS",
            1,
            "eegmat",
            "EEGMAT paired run completed with full coverage",
            expected="complete 36/36",
            actual=None,
            message=f"cannot read evidence JSON: {exc}",
        )
        return
    declared = descriptor["declared"]
    steps = results.get("steps", [])
    step_ok = all(step.get("status") == "success" for step in steps)
    signal_ids = [pair.get("background_signal_id") for pair in pairs.get("pairs", [])]
    signal_ids += [pair.get("arithmetic_signal_id") for pair in pairs.get("pairs", [])]
    subject_ids = [pair.get("subject_id") for pair in pairs.get("pairs", [])]
    problems = []
    if pairs.get("status") != "complete":
        problems.append(f"paired status={pairs.get('status')!r}")
    if pairs.get("valid_pairs") != declared["pairs"]:
        problems.append(f"valid_pairs={pairs.get('valid_pairs')!r}")
    if pairs.get("expected_subjects") != declared["subjects"]:
        problems.append(f"expected_subjects={pairs.get('expected_subjects')!r}")
    if pairs.get("missing") or pairs.get("duplicates") or pairs.get("invalid"):
        problems.append("missing/duplicate/invalid records are non-empty")
    if len(set(signal_ids)) != declared["signals"]:
        problems.append(f"unique signal IDs={len(set(signal_ids))}")
    if len(set(subject_ids)) != declared["subjects"]:
        problems.append(f"unique subjects={len(set(subject_ids))}")
    if results.get("status") != "success":
        problems.append(f"run status={results.get('status')!r}")
    if results.get("delivery_status") != "complete":
        problems.append(f"delivery_status={results.get('delivery_status')!r}")
    if len(steps) != 578 or not step_ok:
        problems.append(f"steps={len(steps)}, all_success={step_ok}")
    if len(results.get("outputs", {})) < declared["signals"]:
        problems.append(f"outputs={len(results.get('outputs', {}))}")
    payload = {
        "status": pairs.get("status"),
        "valid_pairs": pairs.get("valid_pairs"),
        "expected_subjects": pairs.get("expected_subjects"),
        "unique_signals": len(set(signal_ids)),
        "unique_subjects": len(set(subject_ids)),
        "run_status": results.get("status"),
        "delivery_status": results.get("delivery_status"),
        "steps": len(steps),
        "all_steps_success": step_ok,
    }
    if problems:
        rec.failed(
            "L1-EEGMAT-STATUS",
            1,
            "eegmat",
            "EEGMAT paired run completed with full coverage",
            expected={"pairs": 36, "signals": 72, "steps": 578, "delivery": "complete"},
            actual=payload,
            message="; ".join(problems),
            evidence=[files["pairs"], files["results"]],
        )
    else:
        rec.passed(
            "L1-EEGMAT-STATUS",
            1,
            "eegmat",
            "EEGMAT paired run completed with full coverage",
            expected={"pairs": 36, "signals": 72, "steps": 578, "delivery": "complete"},
            actual=payload,
            evidence=[files["pairs"], files["results"]],
        )


def _check_eye(rec: Recorder, root: Path, descriptor: dict[str, Any], expected: dict[str, Any]) -> None:
    files = descriptor["files"]
    for key in ("raw", "clean", "window_csv", "summary", "cleaning", "spectral", "ica"):
        if not _exists(rec, root, files[key], f"L1-EYE-{key.upper()}", f"Eye State {key} present", "eye_state"):
            continue
    _hash_compare(
        rec,
        root,
        files["raw"],
        expected["raw_sha256"],
        "L1-EYE-RAW-HASH",
        "Eye State raw ARFF matches pinned SHA-256",
        "eye_state",
    )
    _hash_compare(
        rec,
        root,
        files["clean"],
        expected["clean_sha256"],
        "L1-EYE-CLEAN-HASH",
        "Eye State cleaned NPZ matches pinned SHA-256",
        "eye_state",
    )
    try:
        cleaning = read_json(_path(root, files["cleaning"]))
        manifest = read_json(_path(root, files["manifest"]))
        summary = read_json(_path(root, files["summary"]))
    except (OSError, ValueError) as exc:
        rec.failed(
            "L1-EYE-STATUS",
            1,
            "eye_state",
            "Eye State cleaning and run metadata are consistent",
            expected={"bad_samples": 4, "windows": 58, "steps": 12},
            actual=None,
            message=f"cannot read evidence JSON: {exc}",
        )
        return
    steps = manifest.get("steps", [])
    problems = []
    if cleaning.get("source_sha256") != expected["raw_sha256"]:
        problems.append("cleaning source_sha256 does not match raw ARFF")
    if cleaning.get("bad_sample_indices") != expected["bad_indices"]:
        problems.append("bad sample indices differ from expected")
    if cleaning.get("bad_sample_count") != len(expected["bad_indices"]):
        problems.append("bad sample count differs")
    if summary.get("n_complete_windows") != expected["n_windows"]:
        problems.append("complete window count differs")
    if summary.get("tail_samples") != expected["tail_samples"]:
        problems.append("tail sample count differs")
    if len(steps) != 12 or not all(step.get("status") == "success" for step in steps):
        problems.append(f"steps={len(steps)}, all_success={all(step.get('status') == 'success' for step in steps)}")
    payload = {
        "bad_samples": cleaning.get("bad_sample_count"),
        "bad_indices": cleaning.get("bad_sample_indices"),
        "complete_windows": summary.get("n_complete_windows"),
        "tail_samples": summary.get("tail_samples"),
        "steps": len(steps),
        "all_steps_success": all(step.get("status") == "success" for step in steps),
    }
    if problems:
        rec.failed(
            "L1-EYE-STATUS",
            1,
            "eye_state",
            "Eye State cleaning and run metadata are consistent",
            expected={"bad_samples": 4, "windows": 58, "steps": 12},
            actual=payload,
            message="; ".join(problems),
            evidence=[files["cleaning"], files["summary"], files["manifest"]],
        )
    else:
        rec.passed(
            "L1-EYE-STATUS",
            1,
            "eye_state",
            "Eye State cleaning and run metadata are consistent",
            expected={"bad_samples": 4, "windows": 58, "steps": 12},
            actual=payload,
            evidence=[files["cleaning"], files["summary"], files["manifest"]],
        )


def _check_mitdb(rec: Recorder, root: Path, descriptor: dict[str, Any], expected: dict[str, Any]) -> None:
    files = descriptor["files"]
    for key in ("header", "signal", "annotations", "features", "results"):
        if not _exists(rec, root, files[key], f"L1-MITDB-{key.upper()}", f"MIT-BIH {key} present", "mitdb"):
            continue
    for key in ("header", "signal", "annotations"):
        relative = files[key]
        pinned = expected.get("raw_sha256", {}).get(Path(relative).name)
        if pinned:
            _hash_compare(
                rec,
                root,
                relative,
                pinned,
                f"L1-MITDB-{key.upper()}-HASH",
                f"MIT-BIH {Path(relative).name} matches pinned SHA-256",
                "mitdb",
            )
    try:
        results = read_json(_path(root, files["results"]))
        features = read_json(_path(root, files["features"]))
    except (OSError, ValueError) as exc:
        rec.failed(
            "L1-MITDB-STATUS",
            1,
            "mitdb",
            "MIT-BIH HRV run completed with saved RR and PSD evidence",
            expected={"steps": 8, "n_beats": 2250},
            actual=None,
            message=f"cannot read evidence JSON: {exc}",
        )
        return
    steps = results.get("steps", [])
    metadata = features.get("summary", {}).get("metadata", {})
    problems = []
    if results.get("status") != "success":
        problems.append(f"run status={results.get('status')!r}")
    if len(steps) != 8 or not all(step.get("status") == "success" for step in steps):
        problems.append(f"steps={len(steps)}")
    if len(metadata.get("rr_ms", [])) != 2249:
        problems.append(f"rr length={len(metadata.get('rr_ms', []))}")
    if len(metadata.get("r_peaks_s", [])) != 2250:
        problems.append(f"peak length={len(metadata.get('r_peaks_s', []))}")
    payload = {
        "run_status": results.get("status"),
        "steps": len(steps),
        "n_rr": len(metadata.get("rr_ms", [])),
        "n_peaks": len(metadata.get("r_peaks_s", [])),
    }
    if problems:
        rec.failed(
            "L1-MITDB-STATUS",
            1,
            "mitdb",
            "MIT-BIH HRV run completed with saved RR and PSD evidence",
            expected={"steps": 8, "n_peaks": 2250, "n_rr": 2249},
            actual=payload,
            message="; ".join(problems),
            evidence=[files["results"], files["features"]],
        )
    else:
        rec.passed(
            "L1-MITDB-STATUS",
            1,
            "mitdb",
            "MIT-BIH HRV run completed with saved RR and PSD evidence",
            expected={"steps": 8, "n_peaks": 2250, "n_rr": 2249},
            actual=payload,
            evidence=[files["results"], files["features"]],
        )


def _resolve_emg_source(root: Path, descriptor: dict[str, Any], explicit: str | None) -> Path | None:
    if explicit:
        candidate = Path(explicit).expanduser()
        return candidate if candidate.exists() else None
    manifest_path = _path(root, descriptor["files"]["manifest"])
    if not manifest_path.exists():
        return None
    try:
        manifest = read_json(manifest_path)
        records = manifest.get("request", {}).get("signals", [])
        if records:
            candidate = Path(str(records[0].get("path", "")))
            return candidate if candidate.exists() else None
    except (OSError, ValueError):
        return None
    return None


def _check_emg(
    rec: Recorder,
    root: Path,
    descriptor: dict[str, Any],
    expected: dict[str, Any],
    emg_source: str | None,
) -> None:
    files = descriptor["files"]
    for key in ("results", "manifest"):
        if not _exists(rec, root, files[key], f"L1-EMG-{key.upper()}", f"EMG {key} present", "emg_real"):
            continue
    try:
        results = read_json(_path(root, files["results"]))
    except (OSError, ValueError) as exc:
        rec.failed(
            "L1-EMG-STATUS",
            1,
            "emg_real",
            "EMG run recorded four tasks with 19 windows each",
            expected={"tasks": 4, "windows": 19},
            actual=None,
            message=f"cannot read evidence JSON: {exc}",
        )
        return
    feature_steps = [step for step in results.get("steps", []) if step.get("capability") == "feature.emg_fatigue"]
    windows = [step.get("metrics", {}).get("n_windows") for step in feature_steps]
    problems = []
    if results.get("status") != "success":
        problems.append(f"run status={results.get('status')!r}")
    if len(feature_steps) != 4:
        problems.append(f"feature steps={len(feature_steps)}")
    if windows != [19, 19, 19, 19]:
        problems.append(f"windows={windows}")
    payload = {"run_status": results.get("status"), "feature_steps": len(feature_steps), "windows": windows}
    if problems:
        rec.failed(
            "L1-EMG-STATUS",
            1,
            "emg_real",
            "EMG run recorded four tasks with 19 windows each",
            expected={"tasks": 4, "windows": [19, 19, 19, 19]},
            actual=payload,
            message="; ".join(problems),
            evidence=[files["results"]],
        )
    else:
        rec.passed(
            "L1-EMG-STATUS",
            1,
            "emg_real",
            "EMG run recorded four tasks with 19 windows each",
            expected={"tasks": 4, "windows": [19, 19, 19, 19]},
            actual=payload,
            evidence=[files["results"]],
        )
    source = _resolve_emg_source(root, descriptor, emg_source)
    if source is None:
        rec.skipped(
            "L1-EMG-SOURCE",
            1,
            "emg_real",
            "EMG external source workbook is available",
            expected={"source": "external CC0 workbook"},
            actual=None,
            message="source not found; pass --emg-source or set BIOSIG_VERIFICATION_EMG_SOURCE; saved evidence will still be checked",
        )
        return
    actual_hash = sha256_file(source)
    pinned = expected.get("source_sha256")
    if pinned and actual_hash != pinned:
        rec.failed(
            "L1-EMG-SOURCE",
            1,
            "emg_real",
            "EMG external source workbook matches pinned SHA-256",
            expected=pinned,
            actual=actual_hash,
            evidence=[str(source)],
        )
    else:
        rec.passed(
            "L1-EMG-SOURCE",
            1,
            "emg_real",
            "EMG external source workbook matches pinned SHA-256",
            expected=pinned or "not pinned",
            actual=actual_hash,
            evidence=[source.name],
        )


def _check_evidence_hashes(
    rec: Recorder,
    root: Path,
    expected_hashes: dict[str, str],
    skip_raw_hash: bool,
) -> None:
    if not expected_hashes:
        rec.skipped(
            "L1-EVIDENCE-HASH",
            1,
            "all",
            "Pinned evidence files match their SHA-256 baseline",
            message="no expected/evidence_sha256.json entries",
        )
        return
    mismatches: list[dict[str, str]] = []
    missing: list[str] = []
    checked = 0
    for relative, expected in expected_hashes.items():
        target = _path(root, relative)
        if not target.exists():
            missing.append(relative)
            continue
        if skip_raw_hash and target.suffix.lower() in RAW_SUFFIXES:
            continue
        actual = sha256_file(target)
        checked += 1
        if actual != expected:
            mismatches.append({"file": relative, "expected": expected, "actual": actual})
    if missing or mismatches:
        rec.failed(
            "L1-EVIDENCE-HASH",
            1,
            "all",
            "Pinned evidence files match their SHA-256 baseline",
            expected={"files": len(expected_hashes), "mismatches": 0, "missing": 0},
            actual={"checked": checked, "mismatches": len(mismatches), "missing": len(missing)},
            message="evidence changed or disappeared",
        )
    else:
        rec.passed(
            "L1-EVIDENCE-HASH",
            1,
            "all",
            "Pinned evidence files match their SHA-256 baseline",
            expected={"files": len(expected_hashes), "mismatches": 0, "missing": 0},
            actual={"checked": checked, "mismatches": 0, "missing": 0},
        )


def _check_repository_boundary(rec: Recorder, root: Path) -> None:
    verification = _path(root, "verification")
    offenders: list[dict[str, Any]] = []
    for path in verification.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {"__pycache__", "results", ".tmp"} for part in path.parts):
            continue
        suffix = path.suffix.lower()
        size = path.stat().st_size
        if suffix in RAW_SUFFIXES:
            offenders.append({"file": relpath(path, root), "reason": f"raw suffix {suffix}", "size": size})
        elif size > MAX_NON_RAW_FILE_BYTES:
            offenders.append({"file": relpath(path, root), "reason": "file larger than 5 MB", "size": size})
    if offenders:
        rec.failed(
            "L1-RAW-BOUNDARY",
            1,
            "all",
            "Verification directory contains no raw or large files",
            expected={"offenders": 0},
            actual={"offenders": len(offenders)},
            message="raw/large files must stay outside version control",
            metrics={"offenders": offenders},
        )
    else:
        rec.passed(
            "L1-RAW-BOUNDARY",
            1,
            "all",
            "Verification directory contains no raw or large files",
            expected={"offenders": 0},
            actual={"offenders": 0},
        )


def verify(
    root: Path,
    rec: Recorder,
    catalog: dict[str, Any],
    expected: dict[str, dict[str, Any]],
    expected_hashes: dict[str, str],
    *,
    emg_source: str | None = None,
    skip_raw_hash: bool = False,
) -> None:
    datasets = catalog.get("datasets", {})
    required = {"eegmat", "eye_state", "mitdb", "emg_real"}
    missing = sorted(required - set(datasets))
    if missing:
        rec.failed(
            "L1-CATALOG",
            1,
            "all",
            "Dataset catalog declares all four evidence domains",
            expected=sorted(required),
            actual=sorted(datasets),
            message=f"missing catalog entries: {missing}",
        )
    else:
        rec.passed(
            "L1-CATALOG",
            1,
            "all",
            "Dataset catalog declares all four evidence domains",
            expected=sorted(required),
            actual=sorted(datasets),
        )
    for name in ("eegmat", "eye_state", "mitdb", "emg_real"):
        if name not in datasets or name not in expected:
            continue
        descriptor = datasets[name]
        for field in ("title", "source", "version", "license", "url"):
            if not descriptor.get(field):
                rec.failed(
                    f"L1-META-{name.upper()}",
                    1,
                    name,
                    f"{name} provenance metadata is complete",
                    expected=field,
                    actual=None,
                    message=f"missing metadata field: {field}",
                )
                break
        else:
            rec.passed(
                f"L1-META-{name.upper()}",
                1,
                name,
                f"{name} provenance metadata is complete",
                expected=["title", "source", "version", "license", "url"],
                actual={"source": descriptor["source"], "version": descriptor["version"], "license": descriptor["license"]},
            )
    if "eegmat" in datasets:
        _check_eegmat_raw(rec, root, datasets["eegmat"], skip_raw_hash)
        _check_eegmat_evidence(rec, root, datasets["eegmat"])
    if "eye_state" in datasets and "eye_state" in expected:
        _check_eye(rec, root, datasets["eye_state"], expected["eye_state"])
    if "mitdb" in datasets and "mitdb" in expected:
        _check_mitdb(rec, root, datasets["mitdb"], expected["mitdb"])
    if "emg_real" in datasets and "emg_real" in expected:
        _check_emg(rec, root, datasets["emg_real"], expected["emg_real"], emg_source)
    _check_evidence_hashes(rec, root, expected_hashes, skip_raw_hash)
    _check_repository_boundary(rec, root)
