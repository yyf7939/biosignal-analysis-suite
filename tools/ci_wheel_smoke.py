"""Install a built wheel outside the source tree and exercise the public CLI.

The smoke test intentionally does not import the source checkout:

* it creates a fresh venv under ``--workdir``;
* installs the wheel plus ``jsonschema`` there;
* runs ``python -m biosig`` from that venv with ``PYTHONPATH`` removed;
* checks packaged resources, rule-store idempotence, schemas, license metadata
  inclusion, and a small report.

The working directory must be outside the source tree.  This script never
commits or pushes anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

GENERATE_DATA = r'''
import json
import sys
from pathlib import Path

import numpy as np

work = Path(sys.argv[1])
rng = np.random.default_rng(7)

sfreq = 250.0
duration = 60.0
t = np.arange(int(sfreq * duration)) / sfreq
ecg = 0.04 * np.sin(2 * np.pi * 0.05 * t) + rng.normal(scale=0.01, size=t.size)
for beat in np.arange(0.6, duration - 1.0, 0.85):
    ecg += 1.1 * np.exp(-0.5 * ((t - beat) / 0.008) ** 2)
    ecg -= 0.18 * np.exp(-0.5 * ((t - (beat - 0.02)) / 0.012) ** 2)
np.savez_compressed(
    work / "ecg_small.npz",
    data=ecg[None, :],
    sfreq=sfreq,
    ch_names=np.asarray(["ECG"]),
    units="mV",
)

eeg_sfreq = 100.0
eeg_duration = 20.0
te = np.arange(int(eeg_sfreq * eeg_duration)) / eeg_sfreq
channels = ["Fp1", "Fp2", "C3", "C4", "T7", "T8", "O1", "O2"]
eeg = np.stack(
    [
        3.0 * np.sin(2 * np.pi * 10.0 * te + index)
        + rng.normal(scale=0.5, size=te.size)
        for index in range(len(channels))
    ]
)
events = [
    {
        "onset": 2.0 + 2.0 * index,
        "label": "left" if index % 2 == 0 else "right",
        "duration": 1.0,
    }
    for index in range(6)
]
np.savez_compressed(
    work / "eeg_small.npz",
    data=eeg,
    sfreq=eeg_sfreq,
    ch_names=np.asarray(channels),
    units="uV",
    events=json.dumps(events, ensure_ascii=False),
)

plan_request = {
    "request_id": "ci_wheel_plan",
    "goal": "EEG motor imagery classification",
    "signals": [
        {"signal_id": "eeg01", "path": "eeg_small.npz", "modality_hint": "EEG"}
    ],
    "constraints": {"abort_on_ambiguous": False},
}
report_request = {
    "request_id": "ci_wheel_report",
    "goal": "ECG HRV analysis",
    "signals": [
        {"signal_id": "ecg01", "path": "ecg_small.npz", "modality_hint": "ECG"}
    ],
    "metadata": {"dataset_tags": ["ci-smoke"]},
    "constraints": {"abort_on_ambiguous": False},
}
for name, payload in (
    ("plan_request.json", plan_request),
    ("report_request.json", report_request),
):
    (work / name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
'''

VALIDATE = r'''
import hashlib
import importlib.metadata
import importlib.util
import json
import sys
from importlib.resources import files
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from biosig.contracts import checksum
from biosig.registry import get_registry

work = Path(sys.argv[1])
source_root = Path(sys.argv[2]).resolve()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(label, payload, schema_name, schema_dir):
    schema = load(schema_dir / schema_name)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda error: list(error.path))
    if errors:
        details = "; ".join(
            f"{list(error.path)}: {error.message}" for error in errors[:8]
        )
        raise AssertionError(f"{label} failed {schema_name}: {details}")
    return label


resources = files("biosig.resources")
schema_dir = Path(str(resources.joinpath("schemas")))
rule_dir = Path(str(resources.joinpath("rules")))
assets = files("biosig").joinpath("report_assets")
assert files("biosig").joinpath("py.typed").is_file(), "py.typed missing"

active = load(rule_dir / "active.json")
rules_payload = yaml.safe_load(
    (rule_dir / "versions" / active["ruleset_version"] / "rules.yaml").read_text(
        encoding="utf-8"
    )
)
request_schema = "analysis-request.schema.json"
validated = [
    validate("plan-request", load(work / "plan_request.json"), request_schema, schema_dir),
    validate("report-request", load(work / "report_request.json"), request_schema, schema_dir),
    validate("plan", load(work / "plan.json"), "analysis-plan.schema.json", schema_dir),
    validate(
        "run-manifest",
        load(work / "run-ecg" / "manifest.json"),
        "run-manifest.schema.json",
        schema_dir,
    ),
]
for rule in rules_payload["rules"]:
    validated.append(
        validate(
            f"rule:{rule['rule_id']}",
            rule,
            "rule.schema.json",
            schema_dir,
        )
    )
for spec in get_registry().catalog():
    validated.append(
        validate(
            f"capability:{spec['name']}",
            spec,
            "module-manifest.schema.json",
            schema_dir,
        )
    )

report = (work / "run-ecg" / "report.html").read_text(encoding="utf-8")
assert "<style>" in report and "<svg" in report, "report assets were not inlined"
assert "table-wrap" in report, "report CSS was not inlined"

metadata = importlib.metadata.metadata("biosignal-analysis-suite")
assert "excel" in (metadata.get_all("Provides-Extra") or []), "excel extra missing"
assert importlib.util.find_spec("openpyxl") is None, "openpyxl must remain optional"
license_expression = (
    metadata.get("License-Expression") or metadata.get("License") or ""
).strip()
assert license_expression.upper() == "MIT", f"unexpected wheel license: {license_expression!r}"
distribution = importlib.metadata.distribution("biosignal-analysis-suite")
license_files = [
    str(item)
    for item in (distribution.files or [])
    if Path(str(item)).name.upper().startswith(("LICENSE", "COPYING"))
]
source_license_files = [
    path.name
    for path in source_root.iterdir()
    if path.is_file() and path.name.upper().startswith(("LICENSE", "COPYING"))
]
if source_license_files:
    assert license_files, (
        "source has license file(s) "
        f"{source_license_files}, but the wheel includes none"
    )
else:
    assert not license_files, f"wheel has an unexpected license file: {license_files}"

manifest = load(work / "run-ecg" / "manifest.json")
assert manifest["status"] == "success", manifest["status"]
assert manifest["delivery_status"] == "complete", manifest["delivery_status"]
assert not [step for step in manifest["steps"] if step["status"] == "failed"]
provenance = manifest.get("provenance") or {}
provenance_sha256 = manifest.get("provenance_sha256") or ""
assert provenance_sha256.startswith("sha256:"), "missing provenance hash"
assert checksum(provenance) == provenance_sha256, "provenance hash is not reproducible"
assert provenance.get("schema_version") == "provenance/1", "bad provenance version"
code = provenance.get("code") or {}
assert code.get("source_kind") == "wheel", f"unexpected source kind: {code.get('source_kind')}"
assert code.get("release_id_available") is True, "wheel release id missing"
assert str(code.get("release_id", "")).startswith("wheel:"), code.get("release_id")
assert (code.get("git") or {}).get("available") is False, "wheel must not claim git provenance"
assert provenance.get("rules", {}).get("hash") == active["rules_hash"]
assert provenance.get("random_seed") == 42
assert provenance.get("inputs"), "input provenance is empty"
serialized = json.dumps(provenance, ensure_ascii=False)
assert str(work) not in serialized and str(source_root) not in serialized
assert all("path" not in item for item in provenance.get("inputs", []))

result = {
    "validated": validated,
    "ruleset_version": active["ruleset_version"],
    "report_steps": len(manifest["steps"]),
    "report_html_bytes": len(report.encode("utf-8")),
    "report_css_bytes": len(assets.joinpath("report.css").read_bytes()),
    "report_svg_bytes": len(assets.joinpath("wave.svg").read_bytes()),
    "openpyxl_installed": importlib.util.find_spec("openpyxl") is not None,
    "license_expression": license_expression,
    "license_files": license_files,
    "provenance_sha256": provenance_sha256,
}
print(json.dumps(result, ensure_ascii=False, indent=2))
'''


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _venv_python(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    capture: bool = False,
) -> subprocess.CompletedProcess:
    result = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=False,
        capture_output=capture,
        text=capture,
        encoding="utf-8" if capture else None,
    )
    if result.returncode != 0:
        if capture:
            print(result.stdout, file=sys.stderr)
            print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}")
    return result


def _rule_state(root: Path) -> dict[str, dict[str, Any]]:
    return {
        str(path.relative_to(root)): {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != ".lock"
    }


def _install_wheel(venv_python: Path, wheel: Path, env: dict[str, str]) -> None:
    pip_check = subprocess.run(
        [str(venv_python), "-m", "pip", "--version"],
        cwd=wheel.parent,
        env=env,
        capture_output=True,
        check=False,
    )
    if pip_check.returncode == 0:
        _run(
            [
                str(venv_python),
                "-m",
                "pip",
                "install",
                "--no-input",
                "--disable-pip-version-check",
                str(wheel),
                "jsonschema>=4",
            ],
            cwd=wheel.parent,
            env=env,
        )
        return
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("venv has no pip and uv is not available")
    _run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(venv_python),
            str(wheel),
            "jsonschema>=4",
        ],
        cwd=wheel.parent,
        env=env,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="wheel path; defaults to newest dist/*.whl")
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--venv",
        type=Path,
        help="use an existing venv (useful in sandboxes where ensurepip is blocked)",
    )
    args = parser.parse_args(argv)

    source_root = args.source_root.resolve()
    wheel = args.wheel or max(
        (source_root / "dist").glob("*.whl"), key=lambda path: path.stat().st_mtime, default=None
    )
    if wheel is None:
        parser.error("no wheel supplied and no dist/*.whl found")
    wheel = wheel.resolve()
    if not wheel.is_file():
        parser.error(f"wheel does not exist: {wheel}")

    base = (args.workdir or source_root.parent / "biosig-wheel-smoke").resolve()
    run_dir = base / f"run-{uuid.uuid4().hex[:10]}"
    try:
        run_dir.relative_to(source_root)
    except ValueError:
        pass
    else:
        parser.error("--workdir must be outside the source tree")
    run_dir.mkdir(parents=True)

    if args.venv:
        venv = args.venv.resolve()
    else:
        venv = run_dir / "venv"
        try:
            _run(
                [args.python, "-m", "venv", str(venv)],
                cwd=run_dir,
                env={**os.environ, "PYTHONNOUSERSITE": "1"},
            )
        except RuntimeError as exc:
            # Some restricted Windows sandboxes block ensurepip's temp
            # directory; use uv if it is available.  GitHub runners use the
            # standard venv path above.
            uv = shutil.which("uv")
            if not uv:
                raise exc
            shutil.rmtree(venv, ignore_errors=True)
            _run(
                [uv, "venv", "--python", args.python, str(venv)],
                cwd=run_dir,
                env={
                    **os.environ,
                    "PYTHONNOUSERSITE": "1",
                    "UV_CACHE_DIR": str(run_dir / "uv-cache"),
                },
            )
    venv_python = _venv_python(venv)
    if not venv_python.is_file():
        parser.error(f"venv Python does not exist: {venv_python}")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(
        {
            "PYTHONNOUSERSITE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(run_dir / "mplconfig"),
            "BIOSIG_RULES_DIR": str(run_dir / "rules"),
        }
    )
    env.setdefault("UV_CACHE_DIR", str(run_dir / "uv-cache"))
    _install_wheel(venv_python, wheel, env)

    generator = run_dir / "generate_data.py"
    generator.write_text(GENERATE_DATA, encoding="utf-8")
    _run([str(venv_python), str(generator), str(run_dir)], cwd=run_dir, env=env)

    import_check = (
        "import json, sys; from pathlib import Path; import biosig; "
        "print(json.dumps({'file': str(Path(biosig.__file__).resolve()), "
        "'prefix': str(Path(sys.prefix).resolve())}))"
    )
    install_info = _run(
        [str(venv_python), "-c", import_check],
        cwd=run_dir,
        env=env,
        capture=True,
    )
    installed = json.loads(install_info.stdout)
    installed_path = Path(installed["file"]).resolve()
    if Path(installed["prefix"]).resolve() != venv:
        raise AssertionError(
            f"biosig ran outside the requested venv: {installed['prefix']} != {venv}"
        )
    try:
        installed_path.relative_to(source_root)
    except ValueError:
        pass
    else:
        raise AssertionError(f"biosig was imported from the source tree: {installed_path}")

    plan_cmd = [
        str(venv_python),
        "-m",
        "biosig",
        "plan",
        "--request",
        "plan_request.json",
        "--json",
    ]
    plan_result = _run(plan_cmd, cwd=run_dir, env=env, capture=True)
    plan = json.loads(plan_result.stdout)
    (run_dir / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rules_dir = Path(env["BIOSIG_RULES_DIR"])
    state_before = _rule_state(rules_dir)
    _run(plan_cmd, cwd=run_dir, env=env, capture=True)
    state_after = _rule_state(rules_dir)
    if state_before != state_after:
        raise AssertionError("rule store was rewritten by a second plan invocation")

    audit = _run(
        [str(venv_python), "-m", "biosig", "rules", "verify-audit"],
        cwd=run_dir,
        env=env,
        capture=True,
    )
    audit_payload = json.loads(audit.stdout)
    if not audit_payload.get("ok"):
        raise AssertionError(f"rule audit failed: {audit_payload}")

    report_plan = _run(
        [str(venv_python), "-m", "biosig", "plan", "--request", "report_request.json", "--json"],
        cwd=run_dir, env=env, capture=True,
    )
    preview = json.loads(report_plan.stdout)["metadata"]["analysis_preview"]
    if not preview["requires_confirmation"] or not preview["methods"]:
        raise AssertionError("missing first-run review")
    confirm = preview["confirmation_token"]
    run_result = _run(
        [
            str(venv_python),
            "-m",
            "biosig",
            "run",
            "--request",
            "report_request.json",
            "--out",
            "run-ecg",
            "--confirm-plan", confirm,
            "--require-complete",
            "--json",
        ],
        cwd=run_dir,
        env=env,
        capture=True,
    )
    (run_dir / "run_summary.json").write_text(run_result.stdout, encoding="utf-8")
    first_manifest = json.loads((run_dir / "run-ecg" / "manifest.json").read_text(encoding="utf-8"))
    _run(
        [
            str(venv_python),
            "-m",
            "biosig",
            "run",
            "--request",
            "report_request.json",
            "--out",
            "run-ecg-2",
            "--confirm-plan", confirm,
            "--require-complete",
            "--json",
        ],
        cwd=run_dir,
        env=env,
        capture=True,
    )
    second_manifest = json.loads(
        (run_dir / "run-ecg-2" / "manifest.json").read_text(encoding="utf-8")
    )
    if first_manifest.get("provenance_sha256") != second_manifest.get("provenance_sha256"):
        raise AssertionError("provenance hash changed for identical input")

    validator = run_dir / "validate_wheel.py"
    validator.write_text(VALIDATE, encoding="utf-8")
    validation = _run(
        [str(venv_python), str(validator), str(run_dir), str(source_root)],
        cwd=run_dir,
        env=env,
        capture=True,
    )
    (run_dir / "validation.json").write_text(validation.stdout, encoding="utf-8")
    validation_payload = json.loads(validation.stdout)

    summary = {
        "wheel": str(wheel),
        "wheel_sha256": _sha256(wheel),
        "run_dir": str(run_dir),
        "installed_biosig": installed["file"],
        "virtualenv": installed["prefix"],
        "ruleset_version": plan["ruleset_version"],
        "ruleset_hash": plan["ruleset_hash"],
        "plan_steps": len(plan["steps"]),
        "report_steps": validation_payload["report_steps"],
        "rule_store_files": len(state_after),
        "rule_store_idempotent": True,
        "audit_ok": True,
        "provenance_stable": True,
        "provenance_sha256": first_manifest.get("provenance_sha256", ""),
        "schema_checks": len(validation_payload["validated"]),
        "report_html_bytes": validation_payload["report_html_bytes"],
        "license_expression": validation_payload["license_expression"],
        "license_files": validation_payload["license_files"],
    }
    (run_dir / "smoke_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
