"""Fail if a Git candidate or tracked tree violates the repository safety policy.

This is intentionally stdlib-only so it can run before project dependencies
are installed.  It never stages or commits files.

Examples::

    python tools/check_repo_policy.py --mode candidate
    python tools/check_repo_policy.py --mode tracked
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 5 * 1024 * 1024
RAW_SUFFIXES = {
    ".edf",
    ".bdf",
    ".dat",
    ".atr",
    ".arff",
    ".xlsx",
    ".xls",
    ".xlsm",
    ".npz",
    ".npy",
    ".mat",
    ".set",
    ".fif",
    ".cnt",
    ".eeg",
    ".vhdr",
    ".vmrk",
}
MODEL_SUFFIXES = {
    ".joblib",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".onnx",
    ".h5",
    ".hdf5",
    ".keras",
    ".ckpt",
    ".safetensors",
}
ARCHIVE_SUFFIXES = {".zip", ".tar", ".tgz", ".7z", ".gz"}
SECRET_NAMES = {".env", ".netrc", "id_rsa", "id_ed25519"}
SECRET_SUFFIXES = {".key", ".pem", ".p12", ".pfx"}
APPROVED_RAW_FIXTURES = {
    "tests/fixtures/eeg/bci2000_s001r04.edf",
    "tests/fixtures/eeg/standard_s001r04.edf",
    "tests/fixtures/eeg/standard_s001r04.bdf",
    "tests/fixtures/eeg/bids/sub-01/eeg/sub-01_task-motor_eeg_eeg.edf",
}

TEXT_PATTERNS = (
    (
        "private Windows path",
        re.compile(r"(?i)\b[A-Z]:\\(?:Users|deepseek|workspace|subject|raw|data|path|repo)\b"),
    ),
    ("private Unix home path", re.compile(r"/(?:Users|home)/[^/\s]+")),
    ("local file URI", re.compile(r"(?i)file:///(?:Users|home)/")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    (
        "private key block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ),
)


def _git_paths(root: Path, mode: str) -> list[str]:
    if mode == "tracked":
        command = ["git", "-C", str(root), "ls-files", "-z"]
    else:
        command = [
            "git",
            "-C",
            str(root),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
    return [os.fsdecode(item) for item in result.stdout.split(b"\0") if item]


def _is_fixture_exception(relative: str) -> bool:
    return relative.replace("\\", "/") in APPROVED_RAW_FIXTURES


def _scan_text(path: Path) -> list[str]:
    try:
        payload = path.read_bytes()
    except OSError:
        return []
    if b"\0" in payload[:8192]:
        return []
    text = payload.decode("utf-8", errors="ignore")
    return [label for label, pattern in TEXT_PATTERNS if pattern.search(text)]


def check(root: Path, mode: str, max_bytes: int = MAX_BYTES) -> dict[str, Any]:
    paths = _git_paths(root, mode)
    violations: list[dict[str, str]] = []
    biggest: list[tuple[int, str]] = []
    total = 0
    for relative in paths:
        path = root / relative
        if path.is_symlink():
            violations.append({"path": relative, "reason": "symlink is not allowed"})
            continue
        if not path.is_file():
            continue
        size = path.stat().st_size
        total += size
        biggest.append((size, relative))
        normalized = relative.replace("\\", "/")
        suffix = path.suffix.lower()
        if normalized == "runs" or normalized.startswith("runs/"):
            violations.append({"path": relative, "reason": "runtime output under runs/"})
        if normalized.startswith("verification/results/"):
            violations.append({"path": relative, "reason": "generated verification results"})
        if size > max_bytes:
            violations.append(
                {
                    "path": relative,
                    "reason": f"{size} bytes exceeds {max_bytes}-byte limit",
                }
            )
        if suffix in MODEL_SUFFIXES:
            violations.append({"path": relative, "reason": f"model artifact {suffix}"})
        if suffix in ARCHIVE_SUFFIXES:
            violations.append({"path": relative, "reason": f"archive {suffix}"})
        if suffix in RAW_SUFFIXES and not _is_fixture_exception(normalized):
            violations.append(
                {
                    "path": relative,
                    "reason": "raw subject/recording data outside approved fixtures",
                }
            )
        if path.name in SECRET_NAMES or suffix in SECRET_SUFFIXES:
            violations.append({"path": relative, "reason": "secret-bearing file"})
        for label in _scan_text(path):
            violations.append({"path": relative, "reason": label})
    return {
        "mode": mode,
        "file_count": len(paths),
        "total_bytes": total,
        "largest": [
            {"path": relative, "bytes": size}
            for size, relative in sorted(biggest, reverse=True)[:10]
        ],
        "violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--mode", choices=("candidate", "tracked"), default="candidate")
    parser.add_argument("--max-mb", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--list", action="store_true", help="print candidate paths")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        report = check(root, args.mode, max_bytes=args.max_mb * 1024 * 1024)
    except RuntimeError as exc:
        print(f"policy check failed: {exc}", file=sys.stderr)
        return 2
    if args.list:
        for relative in _git_paths(root, args.mode):
            print(relative)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"{report['mode']}: {report['file_count']} files, "
            f"{report['total_bytes'] / (1024 * 1024):.2f} MiB"
        )
        if report["largest"]:
            size, relative = report["largest"][0]["bytes"], report["largest"][0]["path"]
            print(f"largest: {relative} ({size / (1024 * 1024):.2f} MiB)")
    if report["violations"]:
        print(f"violations: {len(report['violations'])}", file=sys.stderr)
        for item in report["violations"]:
            print(f"- {item['path']}: {item['reason']}", file=sys.stderr)
        return 1
    print("repository policy: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
