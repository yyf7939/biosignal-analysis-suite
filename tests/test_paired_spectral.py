from __future__ import annotations

import json
import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np

from biosig.capabilities.report import ExportReport
from biosig.contracts import AnalysisRequest, RunContext, SignalRecord, SpectralResult
from biosig.orchestrator import _delivery_state
from biosig.paired import paired_spectral

ROOT = Path("runs") / "test-paired-spectral"


def _record(signal_id: str, subject: str, task: str) -> SignalRecord:
    return SignalRecord(
        signal_id=signal_id,
        path=f"{signal_id}.npz",
        modality_hint="EEG",
        metadata={"subject_id": subject, "task": task},
    )


def _spectral(signal_id: str, alpha: float, unit: str = "uV") -> SpectralResult:
    return SpectralResult(
        freqs=np.array([1.0, 8.0, 13.0]),
        psd=np.ones((2, 3)),
        ch_names=["Cz", "Pz"],
        band_power={"alpha": np.array([alpha, alpha])},
        metadata={"signal_id": signal_id, "units": unit},
    )


class PairedSpectralTests(unittest.TestCase):
    def _context(self, records, executed=None):
        request = AnalysisRequest(request_id="paired-test", goal="paired", signals=records)
        return RunContext(
            run_id="r",
            request=request,
            workdir=str(ROOT / uuid4().hex),
            seed=1,
            ruleset_version="t",
            ruleset_hash="t",
            metadata={
                "plan": {"steps": [], "intents": {"matches": []}, "identification": {"streams": []}},
                "signals": [
                    {"signal_id": r.signal_id, "modality": "EEG", "channels": 2, "sfreq": 100.0, "units": "uV", "events": 0}
                    for r in records
                ],
                "executed_capabilities": executed or ["qc.signal_quality", "tf.welch"],
            },
        )

    def test_shuffled_pairs_and_json_report(self):
        records = [
            _record("s2", "S2", "arithmetic"),
            _record("s1b", "S1", "background"),
            _record("s1a", "S1", "arithmetic"),
            _record("s2b", "S2", "background"),
        ]
        bundle = {
            "s2": _spectral("s2", 2.0),
            "s1a": _spectral("s1a", 4.0),
            "s2b": _spectral("s2b", 1.0),
            "s1b": _spectral("s1b", 2.0),
        }
        ctx = self._context(records)
        result = ExportReport().run(
            ctx, {"bundle": bundle}, {"include_figures": False, "title": "paired"}
        ).outputs["report"]
        paired = json.loads((Path(ctx.workdir) / "paired_spectral.json").read_text(encoding="utf-8"))
        self.assertEqual(paired["valid_pairs"], 2)
        self.assertEqual(paired["status"], "complete")
        self.assertEqual(result.metadata["delivery_status"], "complete")
        self.assertIn("算术−背景", Path(result.markdown_path).read_text(encoding="utf-8"))
        self.assertIn(
            '<a href="paired_spectral.json">',
            Path(result.html_path).read_text(encoding="utf-8"),
        )
        # Shuffled bundle order must not matter.
        self.assertEqual(
            {p["subject_id"]: p["bands"]["alpha"]["difference"] for p in paired["pairs"]},
            {"S1": 2.0, "S2": 1.0},
        )

    def test_missing_and_duplicate_are_disclosed(self):
        records = [
            _record("s1b", "S1", "background"),
            _record("s1a1", "S1", "arithmetic"),
            _record("s1a2", "S1", "arithmetic"),
            _record("s2b", "S2", "background"),
        ]
        bundle = {
            "s1b": _spectral("s1b", 2.0),
            "s1a1": _spectral("s1a1", 4.0),
            "s1a2": _spectral("s1a2", 4.0),
            "s2b": _spectral("s2b", 2.0),
        }
        ctx = self._context(records)
        result = ExportReport().run(
            ctx, {"bundle": bundle}, {"include_figures": False, "title": "paired"}
        ).outputs["report"]
        paired = json.loads((Path(ctx.workdir) / "paired_spectral.json").read_text(encoding="utf-8"))
        self.assertEqual(paired["valid_pairs"], 0)
        self.assertEqual(paired["status"], "incomplete")
        self.assertTrue(paired["duplicates"])
        self.assertTrue(paired["missing"])
        self.assertEqual(result.metadata["delivery_status"], "incomplete")

    def test_expected_subjects_use_request_not_spectra(self):
        records = [
            _record("x1", "X", "background"),
            _record("x2", "X", "arithmetic"),
            _record("y1", "Y", "background"),
            _record("y2", "Y", "arithmetic"),
        ]
        ctx = self._context(records)
        result = ExportReport().run(
            ctx,
            {"bundle": {"x1": _spectral("x1", 1.0), "x2": _spectral("x2", 2.0)}},
            {"include_figures": False, "title": "missing-y"},
        ).outputs["report"]
        paired = json.loads((Path(ctx.workdir) / "paired_spectral.json").read_text(encoding="utf-8"))
        self.assertEqual(paired["expected_subjects"], 2)
        self.assertEqual(paired["valid_pairs"], 1)
        self.assertEqual(paired["status"], "partial")
        self.assertEqual(result.metadata["delivery_status"], "partial")

    def test_explicit_paired_mode_with_all_arithmetic_missing_is_incomplete(self):
        request = AnalysisRequest(
            request_id="paired-missing-task",
            goal="EEG 心算任务与背景的配对频谱分析",
            signals=[_record("b1", "X", "background")],
            metadata={"paired_analysis": True},
        )
        ctx = RunContext(
            run_id="r",
            request=request,
            workdir=str(ROOT / uuid4().hex),
            seed=1,
            ruleset_version="t",
            ruleset_hash="t",
            metadata={
                "plan": {"steps": [], "intents": {"matches": []}, "identification": {"streams": []}},
                "signals": [{"signal_id": "b1", "modality": "EEG", "channels": 2, "sfreq": 100.0, "units": "uV", "events": 0}],
                "executed_capabilities": ["qc.signal_quality", "tf.welch"],
            },
        )
        result = ExportReport().run(
            ctx, {"bundle": {"b1": _spectral("b1", 1.0)}}, {"include_figures": False, "title": "explicit-paired"}
        ).outputs["report"]
        paired = json.loads((Path(ctx.workdir) / "paired_spectral.json").read_text(encoding="utf-8"))
        self.assertEqual(paired["status"], "incomplete")
        self.assertEqual(paired["valid_pairs"], 0)
        self.assertEqual(result.metadata["delivery_status"], "incomplete")

    def test_null_subject_empty_bands_and_mixed_units_are_invalid(self):
        request = AnalysisRequest(
            request_id="invalid",
            goal="配对频谱",
            signals=[
                SignalRecord("a", "a.npz", modality_hint="EEG", metadata={"subject_id": None, "task": "background"}),
                SignalRecord("b", "b.npz", modality_hint="EEG", metadata={"subject_id": "X", "task": "arithmetic"}),
            ],
            metadata={"paired_analysis": True},
        )
        ctx = RunContext(
            run_id="r",
            request=request,
            workdir=str(ROOT / uuid4().hex),
            seed=1,
            ruleset_version="t",
            ruleset_hash="t",
            metadata={"plan": {"steps": [], "intents": {"matches": []}, "identification": {"streams": []}}, "signals": [], "executed_capabilities": []},
        )
        empty = SpectralResult(
            freqs=np.array([1.0]), psd=np.ones((2, 1)), ch_names=["Cz", "Pz"], band_power={}, metadata={"signal_id": "b", "units": "V"}
        )
        bad = SpectralResult(
            freqs=np.array([1.0]), psd=np.ones((1, 1)), ch_names=["Cz"], band_power={"alpha": np.array([np.nan])}, metadata={"signal_id": "a", "units": "uV"}
        )
        result = ExportReport().run(
            ctx, {"bundle": {"a": bad, "b": empty}}, {"include_figures": False, "title": "invalid"}
        ).outputs["report"]
        paired = json.loads((Path(ctx.workdir) / "paired_spectral.json").read_text(encoding="utf-8"))
        self.assertEqual(paired["status"], "incomplete")
        self.assertEqual(paired["valid_pairs"], 0)
        self.assertTrue(paired["invalid"])
        self.assertNotEqual(paired["unit"], "uV^2")
        self.assertEqual(result.metadata["delivery_status"], "incomplete")

    def test_tiny_v_squared_values_are_not_rounded_to_zero(self):
        records = [
            _record("b", "S", "background"),
            _record("a", "S", "arithmetic"),
        ]
        ctx = self._context(records)
        result = ExportReport().run(
            ctx,
            {"bundle": {"b": _spectral("b", 1e-12, "V"), "a": _spectral("a", 2e-12, "V")}},
            {"include_figures": False, "title": "tiny"},
        ).outputs["report"]
        paired = json.loads((Path(ctx.workdir) / "paired_spectral.json").read_text(encoding="utf-8"))
        value = paired["pairs"][0]["bands"]["alpha"]
        self.assertEqual(paired["status"], "complete")
        self.assertEqual(paired["unit"], "V^2")
        self.assertAlmostEqual(value["background"], 1e-12)
        self.assertAlmostEqual(value["arithmetic"], 2e-12)
        self.assertAlmostEqual(value["difference"], 1e-12)
        self.assertAlmostEqual(paired["group"]["alpha"]["difference_mean"], 1e-12)
        self.assertIn("e-12", Path(result.markdown_path).read_text(encoding="utf-8"))

    def test_mixed_units_do_not_cross_unit_aggregate(self):
        records = [
            _record("b1", "S1", "background"),
            _record("a1", "S1", "arithmetic"),
            _record("b2", "S2", "background"),
            _record("a2", "S2", "arithmetic"),
        ]
        bundle = {
            "b1": _spectral("b1", 1.0, "uV"),
            "a1": _spectral("a1", 2.0, "uV"),
            "b2": _spectral("b2", 1.0, "V"),
            "a2": _spectral("a2", 2.0, "V"),
        }
        ctx = self._context(records)
        result = ExportReport().run(
            ctx, {"bundle": bundle}, {"include_figures": False, "title": "mixed"}
        ).outputs["report"]
        paired = json.loads((Path(ctx.workdir) / "paired_spectral.json").read_text(encoding="utf-8"))
        self.assertEqual(paired["unit_status"], "mixed")
        self.assertEqual(paired["group_status"], "not_computed_mixed_or_missing_units")
        self.assertEqual(paired["group"], {})
        self.assertNotEqual(paired["status"], "complete")
        self.assertEqual(result.metadata["delivery_status"], "partial")

    def test_missing_units_cannot_claim_complete_comparison(self):
        records = [_record("b", "S", "background"), _record("a", "S", "arithmetic")]
        ctx = self._context(records)
        result = ExportReport().run(
            ctx,
            {"bundle": {"b": _spectral("b", 1.0, ""), "a": _spectral("a", 2.0, "")}},
            {"include_figures": False, "title": "missing-units"},
        ).outputs["report"]
        paired = json.loads((Path(ctx.workdir) / "paired_spectral.json").read_text(encoding="utf-8"))
        self.assertNotEqual(paired["status"], "complete")
        self.assertEqual(paired["unit"], "unknown")
        self.assertEqual(paired["group"], {})
        self.assertEqual(result.metadata["delivery_status"], "partial")

    def test_pairing_does_not_hijack_unlabelled_or_non_eeg_request(self):
        request = AnalysisRequest(
            request_id="not-paired",
            goal="配对分析一般性说明",
            signals=[_record("s1", "S1", "")],
        )
        self.assertIsNone(paired_spectral(request, {"s1": _spectral("s1", 1.0)}))
        non_eeg = AnalysisRequest(
            request_id="emg",
            goal="配对分析",
            signals=[SignalRecord("m", "m.npz", modality_hint="EMG", metadata={"subject_id": "S", "task": "background"})],
        )
        self.assertIsNone(paired_spectral(non_eeg, {"m": _spectral("m", 1.0)}))

    def test_failed_execution_forces_incomplete_delivery(self):
        ctx = self._context([_record("s1", "S1", "background")])
        ctx.metadata["delivery"] = {"status": "complete", "reasons": []}
        status, reasons = _delivery_state("failed", ctx)
        self.assertEqual(status, "incomplete")
        self.assertTrue(reasons)

    def test_normal_single_spectrum_path_has_no_paired_section(self):
        records = [_record("s1", "S1", "background")]
        ctx = self._context(records, executed=["qc.signal_quality", "tf.welch"])
        result = ExportReport().run(
            ctx, {"bundle": {"s1": _spectral("s1", 2.0)}}, {"include_figures": False, "title": "normal"}
        ).outputs["report"]
        text = Path(result.markdown_path).read_text(encoding="utf-8")
        self.assertNotIn("配对频谱描述", text)
        self.assertFalse((Path(ctx.workdir) / "paired_spectral.json").exists())

    def test_no_event_method_text_does_not_claim_epoching(self):
        records = [_record("s1", "S1", "background")]
        ctx = self._context(records, executed=["qc.signal_quality", "tf.welch"])
        result = ExportReport().run(
            ctx, {"bundle": {"s1": _spectral("s1", 2.0)}}, {"include_figures": False, "title": "no-event"}
        ).outputs["report"]
        text = Path(result.markdown_path).read_text(encoding="utf-8")
        self.assertNotIn("按事件锁时分段", text)
        self.assertIn("未执行事件锁时分段", text)

    def test_degraded_ordinary_run_is_partial_delivery(self):
        records = [_record("s1", "S1", "background")]
        ctx = self._context(records)
        ctx.metadata["degraded"] = True
        result = ExportReport().run(
            ctx, {"bundle": {"s1": _spectral("s1", 2.0)}}, {"include_figures": False, "title": "degraded"}
        ).outputs["report"]
        self.assertEqual(result.metadata["delivery_status"], "partial")
        self.assertIn("目标交付", Path(result.markdown_path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
