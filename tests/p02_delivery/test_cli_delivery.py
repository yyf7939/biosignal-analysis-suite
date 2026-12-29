"""P0.2 acceptance tests: CLI delivery exit codes and artifact consistency.

The four required outcome classes are exercised end to end through
``biosig.cli.main``:

1. complete + successful  -> 0 (strict)
2. execution failure      -> 1 (both modes)
3. partial delivery       -> 2 (strict), legacy 1
4. requested AAMI without reference annotations -> 2 (strict), legacy 0

Each case also re-reads ``manifest.json``, ``results.json`` and ``report.md``
to prove the three artifacts agree with the exit code.
"""

from __future__ import annotations

import io
import json
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from uuid import uuid4

import numpy as np

from biosig.capabilities.emg_ecg_advanced import AAMIEvaluation
from biosig.cli import _strict_delivery, main as cli_main
from biosig.contracts import AnalysisRequest, FeatureSet, RunContext, SignalRecord, SkipStep
from biosig.orchestrator import Orchestrator


def _write_ecg(path: Path, sfreq: float = 250.0, duration: float = 60.0, seed: int = 3) -> None:
    rng = np.random.default_rng(seed)
    n = int(sfreq * duration)
    t = np.arange(n) / sfreq
    data = 0.04 * np.sin(2 * np.pi * 0.05 * t) + rng.normal(scale=0.01, size=n)
    for beat in np.arange(0.6, duration - 1.0, 0.85):
        data += 1.1 * np.exp(-0.5 * ((t - beat) / 0.008) ** 2)
        data -= 0.18 * np.exp(-0.5 * ((t - (beat - 0.02)) / 0.012) ** 2)
    np.savez_compressed(
        path,
        data=data[None, :],
        sfreq=sfreq,
        ch_names=np.asarray(["ECG"]),
        units="mV",
    )


def _write_eeg(
    path: Path,
    ch_names: list[str],
    sfreq: float = 100.0,
    duration: float = 40.0,
    events: list[dict] | None = None,
    seed: int = 5,
) -> None:
    rng = np.random.default_rng(seed)
    n = int(sfreq * duration)
    t = np.arange(n) / sfreq
    data = np.stack(
        [3.0 * np.sin(2 * np.pi * 10.0 * t + i) + rng.normal(scale=0.5, size=n) for i in range(len(ch_names))]
    )
    np.savez_compressed(
        path,
        data=data,
        sfreq=sfreq,
        ch_names=np.asarray(ch_names),
        units="uV",
        events=json.dumps(events or [], ensure_ascii=False),
    )


def _write_request(path: Path, request_id: str, goal: str, signals: list[dict], metadata: dict | None = None) -> None:
    payload = {
        "request_id": request_id,
        "goal": goal,
        "signals": signals,
        "metadata": metadata or {},
        "constraints": {"abort_on_ambiguous": False},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class DeliveryStatusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Sandbox-safe scratch space: keep it inside the checkout rather than
        # the platform temp directory, which this session cannot write to.
        cls.base = Path(__file__).resolve().parent / f".tmp-{uuid4().hex}"
        (cls.base / "data").mkdir(parents=True)
        data = cls.base / "data"
        _write_ecg(data / "ecg.npz")
        _write_eeg(
            data / "eeg_two_events.npz",
            ["C3", "C4"],
            events=[
                {"onset": 2.0, "label": "left", "duration": 1.0},
                {"onset": 4.0, "label": "right", "duration": 1.0},
            ],
        )
        _write_eeg(data / "eeg_a.npz", ["C3", "C4"])
        _write_eeg(data / "eeg_b.npz", ["C3", "C4"], seed=6)

        _write_request(
            cls.base / "complete.json",
            "p02_complete",
            "ECG 心率变异性分析",
            [{"signal_id": "ecg", "path": "data/ecg.npz", "modality_hint": "ECG"}],
        )
        _write_request(
            cls.base / "failure.json",
            "p02_failure",
            "EEG 左右手运动想象分类",
            [{"signal_id": "eeg", "path": "data/eeg_two_events.npz", "modality_hint": "EEG"}],
        )
        _write_request(
            cls.base / "partial.json",
            "p02_partial",
            "EEG 心算任务与背景的配对频谱分析",
            [
                {
                    "signal_id": "s1b",
                    "path": "data/eeg_a.npz",
                    "modality_hint": "EEG",
                    "metadata": {"subject_id": "S1", "task": "background"},
                },
                {
                    "signal_id": "s1a",
                    "path": "data/eeg_a.npz",
                    "modality_hint": "EEG",
                    "metadata": {"subject_id": "S1", "task": "arithmetic"},
                },
                {
                    "signal_id": "s2b",
                    "path": "data/eeg_b.npz",
                    "modality_hint": "EEG",
                    "metadata": {"subject_id": "S2", "task": "background"},
                },
            ],
            metadata={"paired_analysis": True},
        )
        _write_request(
            cls.base / "aami.json",
            "p02_aami",
            "ECG AAMI EC57 评价：输出 AAMI Se/PPV",
            [{"signal_id": "ecg", "path": "data/ecg.npz", "modality_hint": "ECG"}],
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.base, ignore_errors=True)

    def _run(self, case: str, *, strict: bool, extra: list[str] | None = None):
        out = self.base / "runs" / f"{case}-{'strict' if strict else 'legacy'}-{uuid4().hex[:8]}"
        argv = [
            "run",
            "--request",
            str(self.base / f"{case}.json"),
            "--out",
            str(out),
            *(extra or []),
        ]
        if strict:
            argv.append("--require-complete")
        preview = io.StringIO()
        with redirect_stdout(preview):
            self.assertEqual(cli_main(["plan", "--request", argv[2], "--json"]), 0)
        argv.extend(["--confirm-plan", json.loads(preview.getvalue())["metadata"]["analysis_preview"]["confirmation_token"]])
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli_main(argv)
        return code, out, stdout.getvalue(), stderr.getvalue()

    def _assert_consistent(self, workdir: Path, status: str, delivery: str) -> tuple[dict, dict, str]:
        manifest = json.loads((workdir / "manifest.json").read_text(encoding="utf-8"))
        results = json.loads((workdir / "results.json").read_text(encoding="utf-8"))
        report = (workdir / "report.md").read_text(encoding="utf-8")
        self.assertEqual(manifest["status"], status)
        self.assertEqual(results["status"], status)
        self.assertEqual(manifest["delivery_status"], delivery)
        self.assertEqual(results["delivery_status"], delivery)
        self.assertEqual(manifest["delivery_reasons"], results["delivery_reasons"])
        self.assertEqual(manifest["run_id"], results["run_id"])
        self.assertEqual(manifest["outputs"], results["outputs"])
        self.assertIn(f"| 目标交付 | {delivery} |", report)
        if delivery == "complete":
            self.assertTrue((workdir / "report.html").is_file())
            self.assertFalse(
                [step for step in manifest["steps"] if step["status"] == "failed"],
                "a complete delivery must not contain failed steps",
            )
        return manifest, results, report

    def test_complete_run_returns_zero_in_strict_mode(self):
        code, out, _, stderr = self._run("complete", strict=True)
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("delivery=complete exit=0", stderr)
        manifest, _, _ = self._assert_consistent(out, "success", "complete")
        self.assertEqual(manifest["delivery_reasons"], [])

    def test_execution_failure_returns_one_and_records_failure_reason(self):
        legacy_code, legacy_out, _, _ = self._run("failure", strict=False)
        strict_code, strict_out, _, stderr = self._run("failure", strict=True)
        self.assertEqual(legacy_code, 1)
        self.assertEqual(strict_code, 1, msg=stderr)
        self.assertIn("status=failed", stderr)

        manifest, _, _ = self._assert_consistent(strict_out, "failed", "incomplete")
        self.assertTrue(
            any("failed" in reason.lower() for reason in manifest["delivery_reasons"]),
            manifest["delivery_reasons"],
        )
        failed = {step["capability"] for step in manifest["steps"] if step["status"] == "failed"}
        self.assertIn("ml.train_eval", failed)
        self.assertEqual(
            [step["status"] for step in manifest["steps"] if step["capability"] == "ml.train_eval"],
            ["failed"],
        )
        self._assert_consistent(legacy_out, "failed", "incomplete")

    def test_partial_delivery_is_two_only_in_strict_mode(self):
        legacy_code, _, _, _ = self._run("partial", strict=False)
        strict_code, out, _, stderr = self._run("partial", strict=True)
        self.assertEqual(legacy_code, 1, "legacy semantics must not change")
        self.assertEqual(strict_code, 2, msg=stderr)
        self.assertIn("delivery=partial exit=2", stderr)
        manifest, results, _ = self._assert_consistent(out, "degraded", "partial")
        self.assertTrue(manifest["delivery_reasons"])
        self.assertEqual(manifest["delivery_reasons"], results["delivery_reasons"])

    def test_requested_aami_without_annotations_is_incomplete_and_two(self):
        legacy_code, legacy_out, _, _ = self._run("aami", strict=False)
        strict_code, out, _, stderr = self._run("aami", strict=True)
        self.assertEqual(legacy_code, 0, "legacy mode only checks execution status")
        self.assertEqual(strict_code, 2, msg=stderr)
        self.assertIn("delivery=incomplete exit=2", stderr)

        manifest, _, report = self._assert_consistent(out, "success", "incomplete")
        reasons = " ".join(manifest["delivery_reasons"])
        self.assertIn("AAMI", reasons)
        self.assertIn("AAMI 评价提示", report)
        self.assertIn("unplanned", report)
        self.assertNotIn("AAMI EC57 指标", report, "no AAMI metrics may be fabricated")
        self.assertIn("| 目标交付 | incomplete |", report)
        self._assert_consistent(legacy_out, "success", "incomplete")

    def test_aami_capability_requires_reference_annotations(self):
        ctx = RunContext(
            run_id="p02-aami-capability",
            request=AnalysisRequest(
                request_id="p02-aami-capability",
                goal="ECG AAMI EC57",
                signals=[SignalRecord("ecg", "ecg.npz", modality_hint="ECG")],
            ),
            workdir=str(self.base / "aami-capability"),
            seed=1,
            ruleset_version="test",
            ruleset_hash="test",
        )
        features = FeatureSet(
            X=np.zeros((2, 3)),
            feature_names=["a", "b", "c"],
            metadata={"r_peaks_s": [0.5, 0.9]},
            modality="ECG",
        )
        with self.assertRaises(SkipStep) as caught:
            AAMIEvaluation().run(ctx, {"features": features}, {})
        self.assertIn("reference_labels", str(caught.exception))

    def test_json_summary_reports_delivery_and_exit_code(self):
        code, out, stdout, _ = self._run("complete", strict=True, extra=["--json"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["delivery_status"], "complete")
        self.assertEqual(payload["require_complete"], True)
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["strict_problems"], [])
        self.assertEqual(Path(payload["workdir"]).resolve(), out.resolve())

    def test_strict_check_detects_report_and_artifact_inconsistency(self):
        request = json.loads((self.base / "complete.json").read_text(encoding="utf-8"))
        original = AnalysisRequest.from_dict(request)
        record = original.signals[0]
        record.path = str((self.base / record.path).resolve())
        workdir = self.base / "runs" / f"consistency-{uuid4().hex[:8]}"
        result = Orchestrator().run(original, workdir=workdir)
        self.assertEqual(_strict_delivery(result), (0, []))

        report_path = workdir / "report.md"
        text = report_path.read_text(encoding="utf-8")
        report_path.write_text(text.replace("| 目标交付 | complete |", "| 目标交付 | partial |"), encoding="utf-8")
        code, problems = _strict_delivery(result)
        self.assertEqual(code, 2)
        self.assertTrue(any("report.md" in problem for problem in problems), problems)

        (workdir / "results.json").unlink()
        code, problems = _strict_delivery(result)
        self.assertEqual(code, 2)
        self.assertTrue(any("missing results.json" in problem for problem in problems), problems)


if __name__ == "__main__":
    unittest.main()
