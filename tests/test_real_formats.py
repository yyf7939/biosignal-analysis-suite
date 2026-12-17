from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from biosig.capabilities.report import (
    ExportReport,
    ReportContext,
    _figure_allowed,
    _report_modality_matches,
    build_report_context,
)
from biosig.contracts import AnalysisRequest, Figure, RunContext, SignalRecord
from biosig.formats import read_bids, read_edf
from biosig.intents import resolve_intents

ROOT = Path(__file__).resolve().parent / "fixtures" / "eeg"


class RealFormatFixtureTests(unittest.TestCase):
    def test_bci2000_edf_header_tal_and_channels(self):
        signal, warnings = read_edf(ROOT / "bci2000_s001r04.edf")
        self.assertEqual(signal.data.shape, (64, 20000))
        self.assertAlmostEqual(signal.sfreq, 160.0)
        self.assertEqual(len(signal.events), 30)
        self.assertIn("Fc5", signal.ch_names)
        self.assertIn("Cz", signal.ch_names)
        self.assertNotIn("Fc5.", signal.ch_names)
        self.assertFalse(warnings)

    def test_standard_edf_bdf_and_bids_roundtrip(self):
        for name in ("standard_s001r04.edf", "standard_s001r04.bdf"):
            signal, _ = read_edf(ROOT / name)
            self.assertEqual(signal.data.shape, (64, 20000), name)
            self.assertAlmostEqual(signal.sfreq, 160.0, msg=name)
            self.assertEqual(len(signal.events), 30, name)
            self.assertEqual(signal.ch_names[0].upper(), "FC5", name)
        signals, _ = read_bids(ROOT / "bids")
        self.assertEqual(len(signals), 1)
        signal = signals[0]
        self.assertEqual(signal.data.shape, (64, 20000))
        self.assertAlmostEqual(signal.sfreq, 160.0)
        self.assertEqual(len(signal.events), 30)
        self.assertEqual(signal.ch_names[0].upper(), "FC5")
        self.assertEqual(signal.metadata.get("task"), "motor")


class IntentArbitrationTests(unittest.TestCase):
    def test_motor_execution_and_imagery_are_distinct(self):
        execution = resolve_intents("EEG 左右手运动执行与静息三分类", ["EEG"])
        ids = [m.intent_id for m in execution.matches]
        self.assertIn("eeg.motor_execution", ids)
        self.assertNotIn("eeg.motor_imagery", ids)
        self.assertNotIn("eeg.resting_power", ids)

        imagery = resolve_intents("EEG 运动想象左右手", ["EEG"])
        ids = [m.intent_id for m in imagery.matches]
        self.assertIn("eeg.motor_imagery", ids)
        self.assertNotIn("eeg.motor_execution", ids)


class ReportContextTests(unittest.TestCase):
    def test_emg_fatigue_figure_is_rejected_for_eeg(self):
        rc = ReportContext(
            modality="EEG",
            task="motor_execution",
            channels=64,
            sfreq=160.0,
            units="uV",
            events=30,
            plan={},
            analysis_type="运动执行分类",
        )
        emg = Figure(
            path="fig2_subject_fatigue.png",
            caption="EMG 疲劳趋势",
            kind="fig2_subject_fatigue",
            metadata={"modality": "EMG"},
        )
        self.assertFalse(_figure_allowed(emg, rc))
        signal = Figure(
            path="fig2_signal_processing.png",
            caption="EEG 信号处理链",
            kind="fig2_signal_processing",
            metadata={"modality": "EEG"},
        )
        self.assertTrue(_figure_allowed(signal, rc))
        wrong_signal = Figure(
            path="fig2_signal_processing.png",
            caption="EMG 信号处理链",
            kind="fig2_signal_processing",
            metadata={"modality": "EMG"},
        )
        self.assertFalse(_figure_allowed(wrong_signal, rc))
    def _ctx(self, modality="EEG"):
        request = AnalysisRequest(
            request_id="r",
            goal="test",
            signals=[SignalRecord(signal_id="s", path="x.edf", modality_hint=modality)],
        )
        plan = {
            "plan_id": "p",
            "steps": [],
            "identification": {"streams": []},
            "intents": {"matches": []},
            "warnings": [],
        }
        return RunContext(
            run_id="r",
            request=request,
            workdir=".",
            seed=1,
            ruleset_version="t",
            ruleset_hash="t",
            metadata={
                "plan": plan,
                "signals": [
                    {
                        "signal_id": "s",
                        "modality": modality,
                        "channels": 64,
                        "sfreq": 160.0,
                        "units": "uV",
                        "events": 30,
                    }
                ],
            },
        )

    def test_context_uses_signal_modality_and_plan(self):
        ctx = self._ctx("EEG")
        rc = build_report_context(ctx, {}, ctx.metadata["plan"])
        self.assertEqual(rc.modality, "EEG")
        self.assertEqual(rc.channels, 64)
        self.assertAlmostEqual(rc.sfreq, 160.0)
        self.assertEqual(rc.events, 30)
        self.assertTrue(_report_modality_matches(rc, ctx))

    def test_modality_mismatch_is_detected(self):
        ctx = self._ctx("EEG")
        wrong = ReportContext(
            modality="EMG",
            task="x",
            channels=1,
            sfreq=1000.0,
            units="uV",
            events=0,
            plan={},
            analysis_type="x",
        )
        self.assertFalse(_report_modality_matches(wrong, ctx))

    def test_export_fails_when_rendered_modality_differs(self):
        ctx = self._ctx("EEG")
        wrong = ReportContext(
            modality="EMG",
            task="x",
            channels=1,
            sfreq=1000.0,
            units="uV",
            events=0,
            plan={},
            analysis_type="x",
        )
        with mock.patch(
            "biosig.capabilities.report._render",
            return_value=("# x", "<h1>x</h1>", wrong, []),
        ):
            with self.assertRaisesRegex(ValueError, "modality"):
                ExportReport().run(
                    ctx,
                    {"bundle": {}},
                    {"include_figures": False, "title": "x"},
                )


if __name__ == "__main__":
    unittest.main()
