"""Runtime provenance: deterministic hashes, sidecars, and privacy."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from biosig.contracts import AnalysisRequest, Event, Signal, SignalRecord, checksum
from biosig.formats import write_bids, write_edf, write_wfdb
from biosig.ingest import load_record, load_request
from biosig.provenance import collect_run_provenance
from tests._temp import workspace_temp_dir

RULES_HASH = "sha256:" + "1" * 64


def _write_npz(path: Path, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    sfreq = 100.0
    t = np.arange(int(sfreq * 2)) / sfreq
    data = np.vstack([np.sin(2 * np.pi * 8 * t) + rng.normal(0, 0.01, t.size) for _ in range(2)])
    np.savez_compressed(
        path,
        data=data,
        sfreq=sfreq,
        ch_names=np.asarray(["C3", "C4"]),
        units="uV",
    )


def _request(path: Path, events: list[Event] | None = None) -> AnalysisRequest:
    return AnalysisRequest(
        request_id="provenance_test",
        goal="provenance contract",
        signals=[
            SignalRecord(
                signal_id="s1",
                path=str(path),
                modality_hint="EEG",
                events=list(events or []),
            )
        ],
    )


def _collect(request: AnalysisRequest):
    return collect_run_provenance(request, load_request(request), "test-rules", RULES_HASH)


def _signal(tmp: str) -> Signal:
    sfreq = 100.0
    t = np.arange(int(sfreq * 2)) / sfreq
    return Signal(
        data=np.vstack([np.sin(2 * np.pi * 8 * t), np.cos(2 * np.pi * 8 * t)]),
        sfreq=sfreq,
        ch_names=["C3", "C4"],
        units="uV",
        modality="EEG",
        signal_id="s1",
        events=[Event(onset=0.5, label="left")],
    )


class DeterministicProvenanceTests(unittest.TestCase):
    def test_same_inputs_have_same_hash_and_no_paths(self):
        with workspace_temp_dir("prov-") as tmp:
            path = Path(tmp) / "input.npz"
            _write_npz(path)
            request = _request(path, [Event(onset=0.5, label="left")])
            first, first_hash = _collect(request)
            second, second_hash = _collect(request)
            self.assertEqual(first_hash, second_hash)
            self.assertEqual(first_hash, checksum(first))
            self.assertEqual(first["inputs_sha256"], second["inputs_sha256"])
            self.assertEqual(first["annotations_sha256"], second["annotations_sha256"])
            text = json.dumps(first, ensure_ascii=False)
            self.assertNotIn(tmp, text)
            self.assertNotIn("source_path", text)
            self.assertEqual(first["random_seed"], 42)
            self.assertEqual(first["rules"], {"version": "test-rules", "hash": RULES_HASH})
            self.assertEqual(first["inputs"][0]["annotations"]["sources"], ["request"])
            code = first["code"]
            self.assertIn(code["source_kind"], {"git", "source", "wheel", "unknown"})
            if not code["release_id_available"]:
                reasons = [
                    code.get("git", {}).get("reason", ""),
                    code.get("wheel", {}).get("reason", ""),
                ]
                self.assertTrue(any(reasons))

    def test_input_and_annotation_mutations_change_hash(self):
        with workspace_temp_dir("prov-mutate-") as tmp:
            path = Path(tmp) / "input.npz"
            _write_npz(path, seed=1)
            request = _request(path, [Event(onset=0.5, label="left")])
            first, first_hash = _collect(request)

            _write_npz(path, seed=2)
            changed_input, changed_input_hash = _collect(request)
            self.assertNotEqual(
                first["inputs"][0]["input_sha256"],
                changed_input["inputs"][0]["input_sha256"],
            )
            self.assertNotEqual(first_hash, changed_input_hash)

            changed_events = _request(path, [Event(onset=0.75, label="right")])
            changed_annotation, changed_annotation_hash = _collect(changed_events)
            self.assertNotEqual(
                changed_input["annotations_sha256"],
                changed_annotation["annotations_sha256"],
            )
            self.assertNotEqual(changed_input_hash, changed_annotation_hash)


class SidecarProvenanceTests(unittest.TestCase):
    def test_edf_events_sidecar_is_hashed(self):
        with workspace_temp_dir("prov-edf-") as tmp:
            path = Path(tmp) / "sample.edf"
            write_edf(path, _signal(tmp))
            request = _request(path)
            first, first_hash = _collect(request)
            roles = {entry["role"] for entry in first["inputs"][0]["files"]}
            self.assertIn("events_sidecar", roles)
            self.assertIn("edf_sidecar", first["inputs"][0]["annotations"]["sources"])
            self.assertEqual(first["inputs"][0]["annotations"]["count"], 1)

            sidecar = Path(str(path) + ".events.json")
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            payload[0]["label"] = "right"
            sidecar.write_text(json.dumps(payload), encoding="utf-8")
            second, second_hash = _collect(request)
            self.assertNotEqual(first_hash, second_hash)
            self.assertNotEqual(
                first["annotations_sha256"], second["annotations_sha256"]
            )

    def test_wfdb_header_data_and_annotations_are_hashed(self):
        with workspace_temp_dir("prov-wfdb-") as tmp:
            hea = write_wfdb(Path(tmp) / "record", _signal(tmp))
            atr = hea.with_suffix(".atr")
            atr.write_bytes(b"\x01\x04\x00\x00")
            request = _request(hea)
            first, first_hash = _collect(request)
            roles = {entry["role"] for entry in first["inputs"][0]["files"]}
            self.assertTrue({"header", "signal_data", "annotations"} <= roles)
            self.assertIn("wfdb_atr", first["inputs"][0]["annotations"]["sources"])

            atr.write_bytes(b"\x02\x08\x00\x00")
            second, second_hash = _collect(request)
            self.assertNotEqual(first_hash, second_hash)
            self.assertNotEqual(
                first["inputs"][0]["input_sha256"],
                second["inputs"][0]["input_sha256"],
            )

    def test_bids_sidecars_are_hashed_without_unrelated_files(self):
        with workspace_temp_dir("prov-bids-") as tmp:
            root = Path(tmp) / "bids"
            write_bids(root, [_signal(tmp)], subject="01", task="smoke")
            unrelated = root / "unrelated.bin"
            unrelated.write_bytes(b"x" * (1024 * 1024))
            unrelated_hash = "sha256:" + hashlib.sha256(unrelated.read_bytes()).hexdigest()
            request = _request(root)
            loaded = load_request(request)
            first, first_hash = collect_run_provenance(
                request, loaded, "test-rules", RULES_HASH
            )
            roles = {entry["role"] for entry in first["inputs"][0]["files"]}
            self.assertTrue(
                {
                    "eeg_sidecar",
                    "channels_tsv",
                    "events_tsv",
                    "participants_tsv",
                    "dataset_description",
                }
                <= roles
            )
            self.assertNotIn(unrelated_hash, json.dumps(first, ensure_ascii=False))

            events = sorted(root.rglob("*_events.tsv"))[0]
            text = events.read_text(encoding="utf-8")
            events.write_text(text + "1.5\t0\tright\t\n", encoding="utf-8")
            second, second_hash = collect_run_provenance(
                request, load_request(request), "test-rules", RULES_HASH
            )
            self.assertNotEqual(first_hash, second_hash)
            self.assertNotEqual(
                first["annotations_sha256"], second["annotations_sha256"]
            )
            self.assertGreater(
                second["inputs"][0]["annotations"]["count"],
                first["inputs"][0]["annotations"]["count"],
            )

    def test_signal_source_is_hashed_without_absolute_path(self):
        with workspace_temp_dir("prov-npz-") as tmp:
            path = Path(tmp) / "input.npz"
            _write_npz(path)
            request = _request(path)
            signal, _ = load_record(request.signals[0])
            provenance, _ = collect_run_provenance(
                request,
                type("Dataset", (), {"signals": [signal]})(),
                "test-rules",
                RULES_HASH,
            )
            self.assertEqual(provenance["inputs"][0]["format"], "npz")
            self.assertNotIn(str(path), json.dumps(provenance))


if __name__ == "__main__":
    unittest.main()
