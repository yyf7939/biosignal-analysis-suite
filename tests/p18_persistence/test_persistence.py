"""P2 safe persistence and resumable-run tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from biosig.artifacts import ArtifactStore
from biosig.contracts import (
    AnalysisPlan,
    AnalysisRequest,
    Event,
    IdentificationResult,
    IntentResolution,
    Signal,
    StepSpec,
)
from biosig.orchestrator import (
    MODEL_REGISTRY_KEY,
    Orchestrator,
    ResumeError,
    _model_registry_replay_index,
    _reset_steps_from,
)
from biosig.persistence import (
    BlobStore,
    LockError,
    PersistenceError,
    RunLock,
    atomic_write_json,
    create_run_directory,
    decode_checkpoint_value,
    encode_checkpoint_value,
)
from biosig.rules.store import RuleStore
from tests._temp import workspace_temp_dir

ROOT = Path(__file__).resolve().parents[2]


def _blob_arrays(root: Path) -> dict[str, tuple[str, tuple[int, ...], np.ndarray]]:
    """Read saved arrays without pickle so resume equality is on real values."""
    out: dict[str, tuple[str, tuple[int, ...], np.ndarray]] = {}
    for path in (root / "blobs").glob("*.npy"):
        array = np.load(path, allow_pickle=False)
        out[path.name] = (array.dtype.str, array.shape, np.asarray(array))
    return out


class ArrayAndCodecTests(unittest.TestCase):
    def test_blob_roundtrip_dedup_and_validation(self) -> None:
        with workspace_temp_dir("p18-blob-") as raw:
            root = Path(raw)
            blobs = BlobStore(root)
            array = np.arange(4096, dtype=np.float64).reshape(64, 64)
            first = blobs.write_array(array)
            second = blobs.write_array(array.copy())
            self.assertTrue(first["path"].startswith("blobs/"))
            self.assertEqual(first["path"], second["path"])
            self.assertEqual(first["dtype"], "<f8")
            self.assertEqual(first["shape"], [64, 64])
            self.assertTrue(first["sha256"].startswith("sha256:"))
            loaded = blobs.load_array(first)
            np.testing.assert_array_equal(loaded, array)

            path = root / first["path"]
            original = path.read_bytes()
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
            with self.assertRaises(PersistenceError):
                blobs.load_array(first)
            path.write_bytes(original)

            bad_path = dict(first, path="../escape.npy")
            with self.assertRaises(PersistenceError):
                blobs.load_array(bad_path)
            bad_shape = dict(first, shape=[1, 1])
            with self.assertRaises(PersistenceError):
                blobs.load_array(bad_shape)
            bad_hash = dict(first, sha256="sha256:" + "0" * 64)
            with self.assertRaises(PersistenceError):
                blobs.load_array(bad_hash)

    def test_object_arrays_are_never_pickled(self) -> None:
        with workspace_temp_dir("p18-object-") as raw:
            root = Path(raw)
            blobs = BlobStore(root)
            object_array = np.asarray(["left", "right", "left"], dtype=object)
            encoded = encode_checkpoint_value({"labels": object_array}, blobs)
            decoded = decode_checkpoint_value(encoded, blobs)
            self.assertEqual(decoded["labels"].dtype, object)
            self.assertEqual(decoded["labels"].tolist(), ["left", "right", "left"])
            with self.assertRaises(PersistenceError):
                blobs.write_array(object_array)

            # A hostile object NPY is rejected by allow_pickle=False.
            hostile = root / "blobs" / "hostile.npy"
            np.save(hostile, np.asarray([{"bad": object()}], dtype=object), allow_pickle=True)
            with self.assertRaises(PersistenceError):
                blobs.load_array(
                    {
                        "__array_ref__": True,
                        "path": "blobs/hostile.npy",
                        "dtype": "|O",
                        "shape": [1],
                        "sha256": "sha256:" + __import__("hashlib").sha256(hostile.read_bytes()).hexdigest(),
                    }
                )

    def test_checkpoint_typed_values_and_unknown_rejection(self) -> None:
        with workspace_temp_dir("p18-codec-") as raw:
            blobs = BlobStore(Path(raw))
            signal = Signal(
                data=np.arange(600, dtype=np.float64).reshape(2, 300),
                sfreq=100.0,
                ch_names=["a", "b"],
                events=[Event(1.2, "stim", 0.1)],
                metadata={"complex": np.asarray([1 + 2j]), "nan": float("nan")},
            )
            encoded = encode_checkpoint_value(
                {"signal": signal, "tuple": (1, 2), "path": Path("x"), "raw": b"abc"},
                blobs,
            )
            decoded = decode_checkpoint_value(encoded, blobs)
            self.assertIsInstance(decoded["signal"], Signal)
            self.assertEqual(decoded["signal"].events[0].label, "stim")
            self.assertEqual(decoded["signal"].metadata["complex"].dtype, np.complex128)
            self.assertTrue(np.isnan(decoded["signal"].metadata["nan"]))
            self.assertEqual(decoded["tuple"], (1, 2))
            self.assertEqual(decoded["path"], Path("x"))
            self.assertEqual(decoded["raw"], b"abc")

            @dataclass
            class Unknown:
                value: int

            with self.assertRaises(PersistenceError):
                encode_checkpoint_value(Unknown(3), blobs)

    def test_artifact_summary_uses_refs_not_inline_arrays(self) -> None:
        with workspace_temp_dir("p18-summary-") as raw:
            root = Path(raw)
            store = ArtifactStore(root)
            array = np.arange(3000, dtype=np.float64).reshape(3, 1000)
            store.put("large", {"array": array, "note": "keep"}, "s1", "out")
            artifact_path = next((root / "artifacts").glob("*.json"))
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            self.assertEqual(artifact["summary"]["note"], "keep")
            ref = artifact["summary"]["array"]
            self.assertTrue(ref.get("__array_ref__"))
            self.assertEqual(ref["shape"], [3, 1000])
            self.assertEqual(ref["dtype"], "<f8")
            self.assertNotIn("data", ref)
            self.assertEqual(len(list((root / "blobs").glob("*.npy"))), 1)

    def test_sanitized_artifact_names_do_not_collide(self) -> None:
        with workspace_temp_dir("p18-names-") as raw:
            root = Path(raw)
            store = ArtifactStore(root)
            store.put("step/a", {"value": 1}, "step/a", "out")
            store.put("step_a", {"value": 2}, "step_a", "out")
            self.assertEqual(len(list((root / "artifacts").glob("*.json"))), 2)


class RunDirectoryTests(unittest.TestCase):
    def test_exclusive_directory_and_empty_directory(self) -> None:
        with workspace_temp_dir("p18-dir-") as raw:
            root = Path(raw)
            empty = root / "empty"
            empty.mkdir()
            path, run_id = create_run_directory(workdir=empty)
            self.assertEqual(path, empty)
            self.assertEqual(run_id, "empty")
            (path / "occupied").write_text("x", encoding="utf-8")
            with self.assertRaises(Exception):
                create_run_directory(workdir=empty)
            first, first_id = create_run_directory(runs_dir=root / "runs")
            second, second_id = create_run_directory(runs_dir=root / "runs")
            self.assertNotEqual(first_id, second_id)
            self.assertTrue(first.is_dir() and second.is_dir())

    def test_lock_active_and_stale(self) -> None:
        with workspace_temp_dir("p18-lock-") as raw:
            root = Path(raw)
            lock = RunLock(root)
            lock.acquire()
            with self.assertRaises(LockError):
                RunLock(root).acquire()
            lock.release()
            # An abandoned valid lock file is recovered after a hard exit.
            atomic_write_json(
                root / "run.lock",
                {"token": "stale", "pid": 2_000_000_000, "started_at": "old"},
            )
            recovered = RunLock(root)
            recovered.acquire()
            recovered.release()
            # The OS lock is released; the small metadata file may remain.
            check = RunLock(root)
            check.acquire()
            check.release()


class _CliFixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.work = root / "work"
        self.work.mkdir()
        self.data = self.work / "ecg.npz"
        rng = np.random.default_rng(19)
        fs = 200.0
        n = int(10 * fs)
        t = np.arange(n) / fs
        ecg = 0.01 * np.sin(2 * np.pi * 1.2 * t) + 0.6 * np.exp(-0.5 * ((t % 0.8) / 0.02) ** 2)
        data = np.vstack([ecg, 0.6 * ecg]) + rng.normal(scale=0.004, size=(2, n))
        from biosig.demo import _safe_npz

        _safe_npz(self.data, data=data, sfreq=fs, ch_names=np.asarray(["II", "V5"]), units="mV", events="[]")
        self.request = self.work / "request.json"
        self.request.write_text(
            json.dumps(
                {
                    "request_id": "p18_cli_ecg",
                    "goal": "ECG 心率变异性分析",
                    "signals": [
                        {
                            "signal_id": "ecg",
                            "path": str(self.data),
                            "modality_hint": "ECG",
                        }
                    ],
                    "constraints": {"abort_on_ambiguous": False},
                    "seed": 23,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        env["MPLBACKEND"] = "Agg"
        env["MPLCONFIGDIR"] = str(self.work / "mpl")
        env["BIOSIG_RULES_DIR"] = str(self.work / "rules")
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def cli(self, *args: str, crash: str | None = None) -> subprocess.CompletedProcess[str]:
        if args[0] == "run" and "--resume" not in args:
            plan = self.cli("plan", "--request", args[args.index("--request") + 1], "--json")
            if plan.returncode:
                return plan
            args = (*args, "--confirm-plan", json.loads(plan.stdout)["metadata"]["analysis_preview"]["confirmation_token"])
        if crash:
            return subprocess.run(
                [sys.executable, "-c", _CRASH_INJECTION, crash, *args],
                cwd=self.work,
                env=self.env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=180,
            )
        return subprocess.run(
            [sys.executable, "-m", "biosig", *args],
            cwd=self.work,
            env=self.env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
        )


# Test-only fault injection: the child monkeypatches the store's JSON write
# after a committed step (or before final publication) and hard-exits.  There
# is no production environment-variable crash switch.
_CRASH_INJECTION = r'''
import os
import sys

marker = sys.argv[1]
from biosig.artifacts import ArtifactStore

_original = ArtifactStore.write_json

def _write_json_with_fault(self, name, payload):
    path = _original(self, name, payload)
    if name == "run_state.json":
        if marker.startswith("after_step:"):
            target = marker.split(":", 1)[1]
            step = (payload.get("steps") or {}).get(target) or {}
            if step.get("status") == "success":
                os._exit(86)
        elif marker == "ready_to_finalize" and payload.get("phase") == "ready_to_finalize":
            os._exit(86)
    return path

ArtifactStore.write_json = _write_json_with_fault
from biosig.cli import main

raise SystemExit(main(sys.argv[2:]))
'''


class InterruptResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._ctx = workspace_temp_dir("p18-cli-")
        cls.base = Path(cls._ctx.__enter__())
        cls.fixture = _CliFixture(cls.base)
        result = cls.fixture.cli(
            "run", "--request", "request.json", "--out", "full", "--require-complete", "--json"
        )
        if result.returncode != 0:
            raise AssertionError(result.stderr + "\n" + result.stdout)
        cls.full = json.loads(result.stdout)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)

    def test_completed_resume_is_lossless_and_read_only(self) -> None:
        manifest = self.fixture.work / "full" / "manifest.json"
        before = manifest.stat().st_mtime_ns
        result = self.fixture.cli("run", "--resume", "full", "--require-complete", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["resumed"])
        self.assertEqual(payload["status"], "success")
        self.assertEqual(manifest.stat().st_mtime_ns, before)

    def test_middle_step_hard_exit_then_resume(self) -> None:
        step_id = self.full["steps"][3]["step_id"]
        crashed = self.fixture.cli(
            "run",
            "--request",
            "request.json",
            "--out",
            "middle",
            "--require-complete",
            crash=f"after_step:{step_id}",
        )
        self.assertEqual(crashed.returncode, 86, crashed.stderr)
        state = json.loads(
            (self.fixture.work / "middle" / "run_state.json").read_text(encoding="utf-8")
        )
        self.assertEqual(state["phase"], "running")
        self.assertEqual(sum(1 for s in state["steps"].values() if s["status"] == "success"), 4)
        self.assertTrue((self.fixture.work / "middle" / "run.lock").is_file())
        committed = sum(1 for s in state["steps"].values() if s["status"] == "success")
        resumed = self.fixture.cli("run", "--resume", "middle", "--require-complete", "--json")
        self.assertEqual(resumed.returncode, 0, resumed.stderr + "\n" + resumed.stdout)
        payload = json.loads(resumed.stdout)
        self.assertTrue(payload["resumed"])
        self.assertEqual(payload["status"], "success")
        # A stale metadata file is harmless once the OS lock is released.
        lock = RunLock(self.fixture.work / "middle")
        lock.acquire()
        lock.release()
        resumed_steps = {s["step_id"]: s["metrics"] for s in payload["steps"]}
        full_steps = {s["step_id"]: s["metrics"] for s in self.full["steps"]}
        self.assertEqual(resumed_steps, full_steps)
        events = [
            json.loads(line)
            for line in (self.fixture.work / "middle" / "events.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        resumes = [event for event in events if event.get("event") == "run.resume"]
        self.assertEqual(len(resumes), 1)
        self.assertEqual(resumes[0]["completed_steps"], committed)
        full_arrays = _blob_arrays(self.fixture.work / "full")
        resumed_arrays = _blob_arrays(self.fixture.work / "middle")
        self.assertEqual(set(full_arrays), set(resumed_arrays))
        for name in full_arrays:
            full_dtype, full_shape, full_array = full_arrays[name]
            resumed_dtype, resumed_shape, resumed_array = resumed_arrays[name]
            self.assertEqual(full_dtype, resumed_dtype, name)
            self.assertEqual(full_shape, resumed_shape, name)
            np.testing.assert_array_equal(full_array, resumed_array, err_msg=name)

    def test_hard_exit_before_final_publish_then_resume(self) -> None:
        crashed = self.fixture.cli(
            "run",
            "--request",
            "request.json",
            "--out",
            "prefinal",
            "--require-complete",
            crash="ready_to_finalize",
        )
        self.assertEqual(crashed.returncode, 86, crashed.stderr)
        base = self.fixture.work / "prefinal"
        self.assertFalse((base / "manifest.json").exists())
        self.assertFalse((base / "results.json").exists())
        self.assertTrue((base / "report.html").exists())
        state = json.loads((base / "run_state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["phase"], "ready_to_finalize")
        resumed = self.fixture.cli("run", "--resume", "prefinal", "--require-complete", "--json")
        self.assertEqual(resumed.returncode, 0, resumed.stderr + "\n" + resumed.stdout)
        payload = json.loads(resumed.stdout)
        self.assertTrue(payload["resumed"])
        self.assertTrue((base / "manifest.json").is_file())
        self.assertTrue((base / "results.json").is_file())
        self.assertEqual(json.loads((base / "run_state.json").read_text(encoding="utf-8"))["phase"], "complete")
        full_arrays = _blob_arrays(self.fixture.work / "full")
        resumed_arrays = _blob_arrays(base)
        self.assertEqual(set(full_arrays), set(resumed_arrays))
        for name in full_arrays:
            np.testing.assert_array_equal(
                full_arrays[name][2], resumed_arrays[name][2], err_msg=name
            )

    def test_json_is_compact_and_arrays_are_validated(self) -> None:
        base = self.fixture.work / "full"
        manifest_bytes = (base / "manifest.json").stat().st_size
        results_bytes = (base / "results.json").stat().st_size
        self.assertLess(manifest_bytes, 200_000)
        self.assertLess(results_bytes, 100_000)
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        text = json.dumps(manifest, ensure_ascii=False)
        self.assertNotIn('"__ndarray__": true, "shape": [2, 2000]', text)
        self.assertTrue(list((base / "blobs").glob("*.npy")))
        for ref in manifest["artifacts"].values():
            summary = ref.get("summary", {})
            if isinstance(summary, dict) and summary.get("__array_ref__"):
                blobs = BlobStore(base)
                self.assertEqual(blobs.load_array(summary).shape, tuple(summary["shape"]))

    def test_overwrite_request_mismatch_and_corruption_are_rejected(self) -> None:
        full = self.fixture.work / "full"
        overwrite = self.fixture.cli(
            "run", "--request", "request.json", "--out", "full", "--require-complete"
        )
        self.assertEqual(overwrite.returncode, 1)
        self.assertIn("already exists", overwrite.stderr)

        alt = self.fixture.work / "alt.json"
        payload = json.loads((self.fixture.work / "request.json").read_text(encoding="utf-8"))
        payload["seed"] = 999
        alt.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        mismatch = self.fixture.cli("run", "--resume", "full", "--request", "alt.json")
        self.assertEqual(mismatch.returncode, 1)
        self.assertIn("request identity", mismatch.stderr)

        corrupted = self.fixture.work / "corrupted"
        shutil.copytree(full, corrupted)
        blob = next((corrupted / "blobs").glob("*.npy"))
        blob.write_bytes(blob.read_bytes() + b"x")
        rejected = self.fixture.cli("run", "--resume", "corrupted", "--require-complete")
        self.assertEqual(rejected.returncode, 1)
        self.assertIn("corrupted", (rejected.stderr + rejected.stdout).lower())

    def test_active_lock_is_rejected(self) -> None:
        base = self.fixture.work / "full"
        lock = RunLock(base)
        lock.acquire()
        try:
            with self.assertRaises(ResumeError):
                Orchestrator().resume(base)
        finally:
            lock.release()

    def test_legacy_layout_is_refused_but_files_remain(self) -> None:
        with workspace_temp_dir("p18-legacy-") as raw:
            legacy = Path(raw)
            (legacy / "manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ResumeError) as caught:
                Orchestrator().resume(legacy)
            self.assertIn("legacy run has no P2 checkpoint", str(caught.exception))
            self.assertTrue((legacy / "manifest.json").is_file())

    def test_damaged_checkpoint_is_rejected(self) -> None:
        full = self.fixture.work / "full"
        damaged = self.fixture.work / "damaged-checkpoint"
        shutil.copytree(full, damaged)
        checkpoint = next((damaged / "checkpoints").glob("*.json"))
        checkpoint.write_text(checkpoint.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        result = self.fixture.cli("run", "--resume", "damaged-checkpoint")
        self.assertEqual(result.returncode, 1)
        self.assertIn("checkpoint", (result.stderr + result.stdout).lower())

    def test_failed_run_retries_from_first_failure(self) -> None:
        full = self.fixture.work / "full"
        failed = self.fixture.work / "failed-retry"
        shutil.copytree(full, failed)
        state_path = failed / "run_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        failed_step = self.full["steps"][3]["step_id"]
        state["steps"][failed_step]["status"] = "failed"
        state["checkpoints"].pop(failed_step, None)
        state["phase"] = "complete"
        state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        manifest_path = failed / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "failed"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        result = self.fixture.cli("run", "--resume", "failed-retry", "--json")
        self.assertEqual(result.returncode, 0, result.stderr + "\n" + result.stdout)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["resumed"])
        self.assertEqual(payload["status"], "success")
        final_state = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(final_state["phase"], "complete")

    def test_plan_identity_mismatch_is_rejected(self) -> None:
        full = self.fixture.work / "full"
        damaged = self.fixture.work / "damaged-plan"
        shutil.copytree(full, damaged)
        state_path = damaged / "run_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["plan_sha256"] = "sha256:" + "0" * 64
        state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        result = self.fixture.cli("run", "--resume", "damaged-plan")
        self.assertEqual(result.returncode, 1)
        self.assertIn("analysis plan changed", result.stderr)

    def test_input_hash_mismatch_is_rejected(self) -> None:
        step_id = self.full["steps"][0]["step_id"]
        crashed = self.fixture.cli(
            "run",
            "--request",
            "request.json",
            "--out",
            "input-mismatch",
            crash=f"after_step:{step_id}",
        )
        self.assertEqual(crashed.returncode, 86, crashed.stderr)
        raw = self.fixture.data.read_bytes()
        from biosig.demo import _safe_npz

        with np.load(self.fixture.data, allow_pickle=False) as loaded:
            _safe_npz(
                self.fixture.data,
                data=loaded["data"] + 1.0,
                sfreq=loaded["sfreq"],
                ch_names=loaded["ch_names"],
                units=str(loaded["units"]),
                events="[]",
            )
        try:
            result = self.fixture.cli("run", "--resume", "input-mismatch")
        finally:
            self.fixture.data.write_bytes(raw)
        self.assertEqual(result.returncode, 1)
        self.assertIn("input/annotation hash", result.stderr)

    def _request_object(self) -> AnalysisRequest:
        return AnalysisRequest.from_dict(
            json.loads((self.fixture.work / "request.json").read_text(encoding="utf-8"))
        )

    def _orchestrator(self) -> Orchestrator:
        return Orchestrator(rule_store=RuleStore(self.fixture.work / "rules"))

    def _resumable_copy(self, source: Path, target: Path) -> Path:
        shutil.copytree(source, target)
        state_path = target / "run_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["phase"] = "failed"
        state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        return target

    def test_external_trust_requires_fresh_resume_confirmation_and_hash(self) -> None:
        external = self.fixture.work / "declared" / "external.joblib"
        external.parent.mkdir(parents=True, exist_ok=True)
        external.write_bytes(b"benign external model placeholder; joblib is mocked")
        source = self.fixture.work / "trusted-source"
        self._orchestrator().run(
            self._request_object(),
            workdir=source,
            trusted_model_paths=[str(external)],
        )
        resume_copy = self._resumable_copy(source, self.fixture.work / "trusted-resume")

        with patch("joblib.load") as loader:
            with self.assertRaises(ResumeError) as caught:
                self._orchestrator().resume(resume_copy)
            loader.assert_not_called()
        self.assertIn("--trust-model", str(caught.exception))
        self.assertIn("trusted external model", str(caught.exception))

        wrong = self.fixture.work / "declared" / "other.joblib"
        wrong.write_bytes(b"another harmless placeholder")
        with patch("joblib.load") as loader:
            with self.assertRaises(ResumeError):
                self._orchestrator().resume(
                    resume_copy, trusted_model_paths=[str(wrong)]
                )
            loader.assert_not_called()

        original = external.read_bytes()
        external.write_bytes(original + b"changed")
        try:
            with patch("joblib.load") as loader:
                with self.assertRaises(ResumeError) as changed:
                    self._orchestrator().resume(
                        resume_copy, trusted_model_paths=[str(external)]
                    )
                loader.assert_not_called()
            self.assertIn("hash", str(changed.exception).lower())
        finally:
            external.write_bytes(original)

        with patch("joblib.load") as loader:
            result = self._orchestrator().resume(
                resume_copy, trusted_model_paths=[str(external)]
            )
            loader.assert_not_called()
        self.assertTrue(result.resumed)
        self.assertEqual(result.manifest.status, "success")

    def test_completed_resume_does_not_require_or_load_trusted_models(self) -> None:
        external = self.fixture.work / "declared" / "complete.joblib"
        external.parent.mkdir(parents=True, exist_ok=True)
        external.write_bytes(b"benign completed-run placeholder")
        source = self.fixture.work / "trusted-complete"
        self._orchestrator().run(
            self._request_object(),
            workdir=source,
            trusted_model_paths=[str(external)],
        )
        external.unlink()
        with patch("joblib.load") as loader:
            result = self._orchestrator().resume(source)
            loader.assert_not_called()
        self.assertTrue(result.resumed)
        self.assertEqual(result.manifest.status, "success")

    def test_historical_registry_json_is_not_restored_as_trust(self) -> None:
        source = self.fixture.work / "historical-registry"
        self._orchestrator().run(self._request_object(), workdir=source)
        copy = self._resumable_copy(source, self.fixture.work / "historical-registry-copy")
        state_path = copy / "run_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        fake = self.fixture.work / "declared" / "historical.joblib"
        fake.parent.mkdir(parents=True, exist_ok=True)
        fake.write_bytes(b"must never be loaded from checkpoint JSON")
        state.setdefault("metadata", {})[MODEL_REGISTRY_KEY] = [
            {
                "path": str(fake),
                "run_id": state["run_id"],
                "source": "orchestrator",
                "step_id": "not-a-current-step",
                "sha256": "sha256:" + "0" * 64,
            }
        ]
        state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        with patch("joblib.load") as loader:
            result = self._orchestrator().resume(copy)
            loader.assert_not_called()
        self.assertTrue(result.resumed)
        final_state = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(final_state["metadata"].get(MODEL_REGISTRY_KEY), [])
        self.assertTrue(
            any("historical model registry" in note for note in final_state["notes"])
        )

    def test_historical_model_step_is_replayed_instead_of_trusted(self) -> None:
        plan = AnalysisPlan(
            plan_id="plan_p18_replay",
            request_id="request_p18_replay",
            identification=IdentificationResult(streams=[]),
            intents=IntentResolution(matches=[]),
            steps=[
                StepSpec("s0", "qc.signal_quality", {}),
                StepSpec("s1", "ml.train_eval", {}),
                StepSpec("s2", "report.export", {}),
            ],
            outputs={},
            ruleset_version="test",
            ruleset_hash="test",
        )
        state = {
            "phase": "running",
            "steps": {
                "s0": {"step_id": "s0", "capability": "qc.signal_quality", "status": "success"},
                "s1": {"step_id": "s1", "capability": "ml.train_eval", "status": "success"},
                "s2": {"step_id": "s2", "capability": "report.export", "status": "success"},
            },
            "checkpoints": {"s0": {}, "s1": {}, "s2": {}},
            "artifacts": {"s0.signal": {}, "s1.model": {}, "s2.report": {}},
        }
        self.assertEqual(
            _model_registry_replay_index(state, plan, [{"path": "historical.joblib"}]),
            1,
        )
        _reset_steps_from(state, plan, 1)
        self.assertEqual(state["steps"]["s0"]["status"], "success")
        self.assertEqual(state["steps"]["s1"]["status"], "pending")
        self.assertEqual(state["steps"]["s2"]["status"], "pending")
        self.assertEqual(state["checkpoints"], {"s0": {}})
        self.assertEqual(state["artifacts"], {"s0.signal": {}})
