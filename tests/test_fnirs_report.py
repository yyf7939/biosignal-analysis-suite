"""Optical report boundaries with actual QC and feature outputs."""
import json
from pathlib import Path
import unittest

import numpy as np

from biosig.capabilities.fnirs import FnirsBasic, optical_quality
from biosig.capabilities.report import ExportReport
from biosig.contracts import AnalysisRequest, RunContext, Signal, SignalRecord
from tests._temp import workspace_temp_dir


def intensity(located=False):
    t = np.arange(200) / 10
    values = np.array([500 + np.sin(7 * t), 510 + np.cos(7 * t)])
    channels = [{"source": "S1", "detector": "D1", "wavelength_nm": w} for w in (760, 850)]
    if located:
        for row in channels:
            row.update(distance_mm=30, short=False, dpf=6, position_mm=[15, 0, 0],
                       source_position_mm=[0, 0, 0], detector_position_mm=[30, 0, 0])
    return Signal(values, 10, ["760", "850"], "a.u.", "FNIRS", "A",
                  metadata={"fnirs": {"kind": "intensity", "channels": channels}})


def hbo():
    return Signal(np.arange(100)[None, :], 5, ["only|O"], "nM", "FNIRS", "B",
                  metadata={"fnirs": {"kind": "hb", "channels": [{"chromophore": "HbO", "short": True}]}})


def export(folder, signals, figures=False, **params):
    records = [SignalRecord(sig.signal_id, "unused.npz", modality_hint="FNIRS") for sig in signals]
    req = AnalysisRequest(request_id="test", goal="fNIRS 基础分析", signals=records)
    steps, infos, bundle = [], [], {}
    for i, sig in enumerate(signals):
        qc = optical_quality(sig).outputs
        out = FnirsBasic().run(None, {"signal": qc["signal"]}, params).outputs
        for step, cap, outputs, ref in [
            (f"q{i}", "qc.signal_quality", qc, f"source:{sig.signal_id}"),
            (f"f{i}", "feature.fnirs_basic", out, f"q{i}.signal"),
        ]:
            steps.append({"step_id": step, "capability": cap, "inputs": {"signal": ref},
                          "params": params if cap == "feature.fnirs_basic" else {}})
            bundle.update({f"{step}_{key}": value for key, value in outputs.items()})
        infos.append({"signal_id": sig.signal_id, "modality": "FNIRS", "units": sig.units,
                      "channels": sig.n_channels, "sfreq": sig.sfreq})
    plan = {"steps": steps, "metadata": {"analysis_seed": {"code": "seed-abc", "version": 1}}}
    ctx = RunContext(run_id="optical", request=req, workdir=folder, seed=1, ruleset_version="1",
                     ruleset_hash="test", metadata={"plan": plan, "signals": infos,
                     "executed_step_ids": [s["step_id"] for s in steps]})
    report = ExportReport().run(ctx, {"bundle": bundle}, {"include_figures": figures}).outputs["report"]
    return report.metadata, Path(report.markdown_path).read_text("utf8"), Path(report.html_path).read_text("utf8")


class FnirsReportTests(unittest.TestCase):
    def test_missing_path_is_optional_until_requested(self):
        with workspace_temp_dir("fn-optional-") as folder:
            meta, md, html = export(folder, [intensity()])
            self.assertEqual(meta["delivery_status"], "complete")
            for text in [md, html]:
                self.assertIn("光密度变化 ΔOD", text)
                self.assertIn("seed-abc", text)
                self.assertIn("缺少有效源探距离", text)
                self.assertNotIn("μM", text)
                self.assertNotIn("uM", text)
                self.assertNotIn("HbO", text)
                self.assertNotIn("Welch", text)
        with workspace_temp_dir("fn-requested-") as folder:
            meta, md, html = export(folder, [intensity()], scope="hb")
            self.assertEqual(meta["delivery_status"], "partial")
            self.assertTrue(any("未交付" in msg for msg in meta["delivery_reasons"]))
            for text in [md, html]:
                self.assertIn("未交付", text)
                self.assertNotIn("seed-abc", text)
                self.assertNotIn("全程描述", text)

    def test_single_chromophore_has_no_inferred_layers(self):
        with workspace_temp_dir("fn-hbo-") as folder:
            meta, md, html = export(folder, [hbo()])
            self.assertEqual(meta["task"], "fnirs_basic")
            for text in [md, html]:
                for token in ["HbO", "only｜O", "nM", "短通道", "缺少可靠的通道坐标"]:
                    self.assertIn(token, text)
                for token in ["HbR", "HbT", "SCI", "MBLL", "ΔOD", "光强"]:
                    self.assertNotIn(token, text)

    def test_unavailable_sci_and_restricted_quality_scope(self):
        sig = intensity()
        sig.sfreq = 2
        with workspace_temp_dir("fn-quality-") as folder:
            _, md, _ = export(folder, [sig], scope="quality")
            self.assertIn("采样率不足", md)
            self.assertIn("| 760 | — | — |", md)
            for token in ["全程描述", "MBLL", "HbO"]:
                self.assertNotIn(token, md)

    def test_heterogeneous_records_provenance_and_no_spectral_appendix(self):
        with workspace_temp_dir("fn-figures-") as folder:
            meta, md, html = export(folder, [intensity(True), hbo()], figures=True)
            self.assertFalse(meta["qc_record_index"])
            for text in [md, html]:
                for token in ["三维坐标", "HbT", "DPF", "uM", "nM", "见逐记录表", "近红外分析"]:
                    self.assertIn(token, text)
                self.assertNotIn("Welch", text)
            figs = json.loads(Path(meta["figure_index"]).read_text("utf8"))["figures"]
            for i, sid in enumerate(["A", "B"]):
                entries = [f for f in figs if f["kind"].startswith("fnirs_") and f["signal_ids"] == [sid]]
                self.assertEqual([f["kind"] for f in entries], ["fnirs_wave", "fnirs_quality"])
                for entry in entries:
                    self.assertEqual(entry["source_steps"], [f"q{i}", f"f{i}"])
                    self.assertIn(entry["png"], md)
                svg = (Path(folder) / entries[0]["svg"]).read_text("utf8")
                self.assertEqual("中间层" in svg, sid == "A")
                self.assertEqual("三维坐标" in entries[1]["caption"], sid == "A")
