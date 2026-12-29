"""Default/abnormal/all QC figure behavior on a small paired dataset."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from biosig.contracts import AnalysisRequest, Signal
from biosig.cli import main as cli_main
from biosig.formats import write_edf
from biosig.orchestrator import Orchestrator
from biosig.qc_figures import QcFiguresError, generate_qc_figures
from biosig.render import render_run
from tests._temp import workspace_temp_dir


CHANNELS = ["Fp1", "Fp2", "C3", "C4", "T7", "T8", "O1", "O2"]


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return "sha256:" + digest.hexdigest()


def _write_pair_dataset(root: Path, *, flat: bool) -> list[dict]:
    from biosig.demo import _safe_npz

    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(51)
    fs, n = 100.0, 1000
    t = np.arange(n) / fs
    records = []
    for subject in ("S1", "S2"):
        for task in ("background", "arithmetic"):
            data = np.stack(
                [
                    3.0 * np.sin(2 * np.pi * (8 + i) * t + i)
                    + rng.normal(scale=0.5, size=n)
                    for i in range(len(CHANNELS))
                ]
            )
            if flat and subject == "S1" and task == "background":
                data[2] = 0.0
            sid = f"{subject.lower()}-{task[:4]}"
            path = root / f"{sid}.npz"
            _safe_npz(
                path,
                data=data,
                sfreq=fs,
                ch_names=np.asarray(CHANNELS),
                units="uV",
                events="[]",
            )
            records.append(
                {
                    "signal_id": sid,
                    "path": str(path),
                    "modality_hint": "EEG",
                    "metadata": {"subject_id": subject, "task": task},
                }
            )
    return records


def _request(records: list[dict]) -> AnalysisRequest:
    return AnalysisRequest.from_dict(
        {
            "request_id": "p19_qc_pair",
            "goal": "EEG 心算任务与背景的配对频谱分析",
            "signals": records,
            "metadata": {"paired_analysis": True},
            "constraints": {"abort_on_ambiguous": False},
            "seed": 7,
        }
    )


class QcFiguresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._ctx = workspace_temp_dir("p19-qc-")
        cls.base = Path(cls._ctx.__enter__())
        cls.old_rules = os.environ.get("BIOSIG_RULES_DIR")
        os.environ["BIOSIG_RULES_DIR"] = str(cls.base / "rules")
        cls.no_flat_data = cls.base / "data_no_flat"
        cls.flat_data = cls.base / "data_flat"
        cls.no_flat = cls.base / "no-flat-run"
        cls.flat = cls.base / "flat-run"
        Orchestrator().run(
            _request(_write_pair_dataset(cls.no_flat_data, flat=False)),
            workdir=cls.no_flat,
        )
        Orchestrator().run(
            _request(_write_pair_dataset(cls.flat_data, flat=True)),
            workdir=cls.flat,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.old_rules is None:
            os.environ.pop("BIOSIG_RULES_DIR", None)
        else:
            os.environ["BIOSIG_RULES_DIR"] = cls.old_rules
        cls._ctx.__exit__(None, None, None)

    def _index(self, run: Path) -> dict:
        return json.loads((run / "figure_index.json").read_text(encoding="utf-8"))

    def _qc(self, run: Path) -> dict:
        return json.loads((run / "qc_record_index.json").read_text(encoding="utf-8"))

    def _qc_figures(self, run: Path) -> dict:
        return json.loads((run / "qc_figure_index.json").read_text(encoding="utf-8"))

    def test_default_paired_has_seven_body_figures_and_no_anomaly_images(self) -> None:
        index = self._index(self.no_flat)
        self.assertEqual(len(index["figures"]), 7)
        self.assertEqual([f["kind"] for f in index["figures"]], [
            "fig1_framework", "quality", "pipeline", "ica", "spectrum", "electrodes", "differences"
        ])
        qc = self._qc(self.no_flat)
        self.assertEqual(qc["record_count"], 4)
        self.assertEqual(qc["review_count"], 0)
        figures = self._qc_figures(self.no_flat)
        self.assertEqual(figures["figure_count"], 0)
        self.assertEqual(list((self.no_flat / "qc_figures").glob("*.png")), [])
        report = (self.no_flat / "report.md").read_text(encoding="utf-8")
        self.assertIn("每记录 Welch", report)
        self.assertNotIn("每记录 DPSS", report)
        self.assertIn("QC 附录", report)
        self.assertNotIn("qc_psd_", report)

    def test_default_generates_only_flagged_record_images(self) -> None:
        index = self._index(self.flat)
        self.assertEqual(len(index["figures"]), 7)
        qc = self._qc(self.flat)
        flagged = [r for r in qc["records"] if r["needs_review"]]
        self.assertEqual(len(flagged), 1)
        self.assertTrue(flagged[0]["review_reasons"])
        figures = self._qc_figures(self.flat)
        self.assertEqual(figures["figure_count"], 2)
        self.assertEqual(figures["counts_by_kind"], {"psd": 1, "topomap": 1})
        self.assertEqual({f["record_id"] for f in figures["figures"]}, {flagged[0]["record_id"]})
        for entry in figures["figures"]:
            self.assertTrue((self.flat / entry["png"]).is_file())
            self.assertTrue((self.flat / entry["svg"]).is_file())
            self.assertTrue(entry["reasons"])
        report = (self.flat / "report.md").read_text(encoding="utf-8")
        self.assertIn("QC 附录", report)
        self.assertIn("qc_psd_", report)
        # Body chapter remains the seven-figure gallery, not mixed QC images.
        self.assertEqual(len(self._index(self.flat)["figures"]), 7)

    def test_all_mode_export_count_and_source_immutability(self) -> None:
        before = _tree_digest(self.flat)
        source_index = (self.flat / "qc_record_index.json").read_bytes()
        paired = (self.flat / "paired_spectral.json").read_bytes()
        out = self.base / "all-export"
        moved = self.base / "data-hidden"
        shutil.move(self.flat_data, moved)
        try:
            result = generate_qc_figures(self.flat, out, mode="all")
        finally:
            shutil.move(moved, self.flat_data)
        self.assertEqual(result["selected_records"], 4)
        self.assertEqual(result["figure_count"], 8)
        self.assertEqual(result["counts_by_kind"], {"psd": 4, "topomap": 4})
        self.assertEqual(len(list((out / "figures").glob("*.png"))), 8)
        self.assertEqual(len(list((out / "figures").glob("*.svg"))), 8)
        self.assertTrue((out / "qc_figure_index.json").is_file())
        topomaps = [f for f in result["figures"] if f["kind"] == "topomap"]
        s1_scales = {
            tuple(f["color_scale"])
            for f in topomaps
            if f["subject_id"] == "S1"
        }
        self.assertEqual(len(s1_scales), 1, "S1 pair must share one topomap color scale")
        self.assertEqual(_tree_digest(self.flat), before)
        self.assertEqual((self.flat / "qc_record_index.json").read_bytes(), source_index)
        self.assertEqual((self.flat / "paired_spectral.json").read_bytes(), paired)

    def test_signal_and_subject_selectors(self) -> None:
        one = self.base / "one-export"
        signal = generate_qc_figures(
            self.flat, one, mode="all", signal_ids=["s1-arit"]
        )
        self.assertEqual(signal["selected_records"], 1)
        self.assertEqual(signal["figure_count"], 2)
        subject = self.base / "subject-export"
        pair = generate_qc_figures(
            self.flat, subject, mode="all", subjects=["S1"]
        )
        self.assertEqual(pair["selected_records"], 2)
        self.assertEqual(pair["figure_count"], 4)
        with self.assertRaises(QcFiguresError):
            generate_qc_figures(
                self.flat, self.base / "bad-selector", mode="all", signal_ids=["missing"]
            )

    def test_missing_coordinates_omit_only_topomap(self) -> None:
        copied = self.base / "no-coordinates"
        shutil.copytree(self.flat, copied)
        index_path = copied / "qc_record_index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for record in index["records"]:
            record["positions"] = {}
            record["missing_positions"] = list(record.get("ch_names") or [])
        # Keep the source index internally consistent; this is a fixture-only
        # mutation to exercise the no-montage path.
        index_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
        out = self.base / "no-coordinates-export"
        result = generate_qc_figures(copied, out, mode="all")
        self.assertEqual(result["counts_by_kind"], {"psd": 4, "topomap": 0})
        self.assertEqual(result["figure_count"], 4)
        self.assertEqual(sum(1 for o in result["omissions"] if o["kind"] == "topomap"), 4)

    def test_missing_saved_blob_is_rejected(self) -> None:
        copied = self.base / "missing-blob"
        shutil.copytree(self.flat, copied)
        index = self._qc(copied)
        ref = index["records"][0]["psd"]
        blob = copied / ref["path"]
        blob.unlink()
        with self.assertRaises(QcFiguresError):
            generate_qc_figures(copied, self.base / "missing-blob-export", mode="all")

    def test_old_archive_without_index_is_explicitly_rejected(self) -> None:
        old = self.base / "legacy"
        old.mkdir()
        (old / "manifest.json").write_text('{"status": "success"}', encoding="utf-8")
        with self.assertRaises(QcFiguresError) as caught:
            generate_qc_figures(old, self.base / "legacy-export", mode="all")
        self.assertIn("qc_record_index.json", str(caught.exception))

    def test_completed_resume_then_offline_export(self) -> None:
        Orchestrator().resume(self.flat)
        result = generate_qc_figures(
            self.flat, self.base / "after-resume", mode="all", subjects=["S2"]
        )
        self.assertEqual(result["selected_records"], 2)
        self.assertEqual(result["figure_count"], 4)

    def test_cli_all_mode(self) -> None:
        out = self.base / "cli-all"
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli_main(
                [
                    "qc-figures",
                    "--from-run",
                    str(self.flat),
                    "--out",
                    str(out),
                    "--mode",
                    "all",
                    "--json",
                ]
            )
        self.assertEqual(code, 0, stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["figure_count"], 8)

    def test_paired_edf_input_reaches_same_qc_export(self) -> None:
        data = self.base / "edf-data"
        data.mkdir()
        rng = np.random.default_rng(8)
        t = np.arange(1000) / 100.0
        records = []
        for task in ("background", "arithmetic"):
            values = np.stack(
                [
                    3.0 * np.sin(2 * np.pi * (8 + i) * t + i)
                    + rng.normal(scale=0.5, size=t.size)
                    for i in range(len(CHANNELS))
                ]
            )
            sid = f"edf-{task[:4]}"
            path = data / f"{sid}.edf"
            write_edf(
                path,
                Signal(
                    data=values,
                    sfreq=100.0,
                    ch_names=CHANNELS,
                    units="uV",
                    modality="EEG",
                    signal_id=sid,
                ),
            )
            records.append(
                {
                    "signal_id": sid,
                    "path": str(path),
                    "modality_hint": "EEG",
                    "metadata": {"subject_id": "EDF1", "task": task},
                }
            )
        run = self.base / "edf-run"
        Orchestrator().run(_request(records), workdir=run)
        self.assertEqual(len(self._index(run)["figures"]), 7)
        self.assertEqual(self._qc(run)["record_count"], 2)
        result = generate_qc_figures(run, self.base / "edf-export", mode="all")
        self.assertEqual(result["figure_count"], 4)

    def test_render_ignores_qc_sidecars_and_keeps_body_gallery(self) -> None:
        out = self.base / "render-new-layout"
        rendered = render_run(self.flat, out)
        self.assertEqual(rendered.figures, 7)
        self.assertTrue((out / "report.html").is_file())
