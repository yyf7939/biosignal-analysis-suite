"""End-to-end ingestion checks. All fixtures are synthetic, with no pickle."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from biosig.contracts import AnalysisRequest, Event, Signal, SignalRecord
from biosig.fnirs_io import normalize_fnirs_signal
from biosig.ingest import IngestError, load_record, load_request
from tests._temp import workspace_temp_dir


def pair():
    return [
        {"name": "x", "source": "S1", "detector": "D1", "wavelength_nm": 760.},
        {"name": "y", "source": "S1", "detector": "D1", "wavelength_nm": 850.},
    ]


class FnirsInputTests(unittest.TestCase):
    def setUp(self):
        tmp = workspace_temp_dir("fnir-")
        self.base = Path(tmp.__enter__())
        self.addCleanup(tmp.__exit__, None, None, None)

    def read(self, filename, **kwargs):
        return load_record(SignalRecord("f", str(self.base / filename), **kwargs))

    def test_table_sidecar_order_and_subset(self):
        for ext, sep in (("csv", ","), ("tsv", "\t")):
            with self.subTest(ext=ext):
                table = self.base / f"optical.{ext}"
                table.write_text("time,x,y\n0,4,3\n100,2,1\n200,0,\n".replace(",", sep))
                info = dict(kind="intensity", units="a.u.", time_unit="ms",
                            channels=pair()[::-1], events=[{"onset": 0.1, "label": "cue"}])
                sidecar = table.with_suffix(".json")
                sidecar.write_text(json.dumps(info))
                signal, _ = self.read(table.name, metadata={"fnirs": {"dpf": 4}})
                self.assertEqual(signal.modality, "FNIRS")
                self.assertEqual(signal.units, "a.u.")
                self.assertAlmostEqual(signal.sfreq, 10)
                self.assertEqual(signal.metadata["fnirs_sidecar"], str(sidecar.resolve()))
                self.assertEqual(signal.metadata["fnirs"]["dpf"], 4)
                self.assertEqual(signal.metadata["fnirs"]["channels"][0]["wavelength_nm"], 760)
                self.assertTrue(np.isnan(signal.data[1, -1]))
                self.assertEqual(signal.events[0].onset, 0.1)
                request = AnalysisRequest("q", "basic", [SignalRecord("f", str(table), ch_names=["y"])])
                reduced = load_request(request).signals[0]
                self.assertEqual(reduced.ch_names, ["y"])
                self.assertEqual(reduced.metadata["fnirs"]["channels"], [pair()[1]])

    def test_npz_table_equivalence(self):
        info = {"kind": "od", "log_base": "10", "channels": pair(), "units": "OD"}
        (self.base / "a.csv").write_text("time,x,y\n0,4,3\n0.1,2,1\n0.2,0,6\n")
        (self.base / "a.json").write_text(json.dumps({"fnirs": info}))
        np.savez(self.base / "a.npz", data=[[4, 2, 0], [3, 1, 6]], sfreq=10.,
                 ch_names=["x", "y"], fnirs_json=json.dumps(info))
        csv_sig, _ = self.read("a.csv")
        npz_sig, _ = self.read("a.npz")
        np.testing.assert_equal(csv_sig.data, npz_sig.data)
        self.assertEqual(csv_sig.metadata["fnirs"]["channels"], npz_sig.metadata["fnirs"]["channels"])
        self.assertEqual(npz_sig.metadata["fnirs"]["log_base"], "10")
        self.assertEqual(npz_sig.units, "OD")
        with self.assertRaisesRegex(IngestError, "kind"):
            self.read("a.npz", metadata={"fnirs": {"kind": "intensity"}})
        with self.assertRaisesRegex(IngestError, "modality"):
            self.read("a.csv", modality_hint="EEG")

    def test_npz_no_pickle_or_silent_override(self):
        data = np.arange(20).reshape(2, 10)
        path = self.base / "f.npz"
        for key in ("fnirs_json", "events", "other"):
            payload = {"fnirs_json": '{"kind":"hb"}', key: np.array([{}], dtype=object)}
            np.savez(path, data=data, sfreq=10, **payload)
            with self.assertRaisesRegex(IngestError, "pickle"):
                self.read(path.name)
        np.savez(path, data=data, sfreq=10, event_onsets=[.1], event_labels=["A"],
                 event_durations=[.5], ch_names=["x", "y"], fnirs_json=json.dumps(
                     {"kind": "od", "channels": pair(), "units": "OD"}))
        s, _ = self.read(path.name)
        self.assertEqual(s.events, [Event(.1, "A", .5)])
        for extra in ({"sfreq": 20}, {"units": "uM"}, {"events": [Event(.3, "B")]}):
            with self.subTest(extra=extra), self.assertRaisesRegex(IngestError, "conflict"):
                self.read(path.name, **extra)

    def test_table_time_and_optical_metadata_validation(self):
        table = self.base / "bad.tsv"
        for time in ("0 1 1", "0 1 2.1", "0 nan 2"):
            table.write_text("t\tx\ty\n" + "".join(f"{t}\t1\t2\n" for t in time.split()))
            with self.assertRaisesRegex(IngestError, "time"):
                self.read("bad.tsv", modality_hint="fnir")
        table.write_text("x\ty\n0\t1\n1\t2\n")
        for invalid in ({"kind": "EEG"}, {"channels": pair()[:1]}, {"dpf": 0},
                        {"channels": [pair()[0], dict(pair()[1], chromophore="HbO")]},
                        {"channels": [{"short": "false"}, {}]}, {"history": "lowpass"},
                        {"events": [{"onset": .5, "duration": -1}]}):
            with self.subTest(info=invalid), self.assertRaises(IngestError):
                self.read("bad.tsv", sfreq=10, metadata={"fnirs": invalid})

    def test_non_optical_csv_unaffected(self):
        (self.base / "v.csv").write_text("time,C3\n0,1\n0.1,2\n0.2,3\n")
        (self.base / "v.json").write_text('{"unrelated":true}')
        s, _ = self.read("v.csv", modality_hint="EEG")
        self.assertEqual((s.modality, s.units), ("EEG", "uV"))
        self.assertNotIn("fnirs", s.metadata)

    def test_single_hbo_and_missing_unit(self):
        (self.base / "hb.csv").write_text("t,hbo\n0,0.000001\n0.1,0.000002\n")
        info = {"kind": "hb", "channels": [{"chromophore": "HbO", "reference": "rest"}]}
        s, notices = self.read("hb.csv", metadata={"fnirs": info})
        self.assertEqual(s.units, "unknown")
        self.assertTrue(notices)
        s, _ = self.read("hb.csv", metadata={"fnirs": info}, units="M")
        self.assertEqual(s.units, "uM")
        np.testing.assert_allclose(s.data, [[1., 2.]])
        self.assertEqual(s.n_channels, 1)
        self.assertEqual(s.metadata["fnirs"]["channels"][0]["reference"], "rest")

    def test_memory_record(self):
        sig = Signal(np.ones((2, 10)), 10., ["x", "y"], metadata={"fnirs": {
            "kind": "od", "channels": pair(), "reference": "before"}})
        s, notices = normalize_fnirs_signal(sig)
        self.assertEqual(s.units, "unknown")
        self.assertTrue(notices)
        rec = SignalRecord("f", "", units="OD", metadata={"fnirs": {"log_base": "e"}},
                           events=[Event(3., "outside")])
        s, notices = normalize_fnirs_signal(sig, rec)
        self.assertEqual(s.metadata["fnirs"]["reference"], "before")
        self.assertEqual(s.metadata["fnirs"]["log_base"], "e")
        self.assertEqual(s.units, "OD")
        self.assertIn("outside", notices[0])
        self.assertNotIn("log_base", sig.metadata["fnirs"])

    def test_snirf_missing_optional_dependency(self):
        (self.base / "f.snirf").touch()
        with patch.dict("sys.modules", {"h5py": None}), self.assertRaisesRegex(IngestError, "h5py"):
            self.read("f.snirf")


@unittest.skipUnless(importlib.util.find_spec("h5py"), "SNIRF reader needs h5py")
class SnirfTests(unittest.TestCase):
    def setUp(self):
        import h5py
        tmp = workspace_temp_dir("snirf-")
        self.base = Path(tmp.__enter__())
        self.addCleanup(tmp.__exit__, None, None, None)
        self.path = self.base / "f.snirf"
        self.record = SignalRecord("f", str(self.path), metadata={"fnirs": {"dpf": 5.}})
        self.h5 = h5py
        with h5py.File(self.path, "w") as f:
            f["formatVersion"] = "1.1"
            n = f.create_group("nirs")
            n["metaDataTags/LengthUnit"] = "cm"
            n["metaDataTags/TimeUnit"] = "ms"
            n["probe/wavelengths"] = [760., 850.]
            n["probe/sourcePos3D"] = [[0., 0., 0.]]
            n["probe/detectorPos3D"] = [[3., 0., 0.]]
            n["data1/time"] = [2000., 100.]
            n["data1/dataTimeSeries"] = np.arange(20).reshape(10, 2) + 1
            for i in (1, 2):
                ml = n.create_group(f"data1/measurementList{i}")
                ml["sourceIndex"] = ml["detectorIndex"] = 1
                ml["wavelengthIndex"] = i
                ml["dataType"] = 1
                ml["dataUnit"] = "a.u."
            n["stim1/name"] = "block"
            n["stim1/data"] = [[2.25, .2, 1.]]

    def test_cw_geometry_time_and_events(self):
        s, _ = load_record(self.record)
        self.assertEqual((s.modality, s.units, s.sfreq), ("FNIRS", "a.u.", 10.))
        np.testing.assert_array_equal(s.data, (np.arange(20).reshape(10, 2) + 1).T)
        self.assertEqual(s.events, [Event(.25, "block", .2, 1.)])
        info = s.metadata["fnirs"]
        self.assertEqual(info["kind"], "intensity")
        self.assertEqual(info["dpf"], 5.)
        self.assertEqual(info["channels"][0]["distance_mm"], 30.)
        self.assertEqual(info["channels"][0]["position_mm"], [15., 0., 0.])
        self.assertEqual(info["channels"][1]["wavelength_nm"], 850.)
        self.assertNotIn("log_base", info)

    def test_measurement_unit_alias_and_conflict(self):
        with self.h5.File(self.path, "a") as f:
            row = f["nirs/data1/measurementList1"]
            row.move("dataUnit", "dataTypeUnit")
        self.assertEqual(load_record(self.record)[0].units, "a.u.")
        with self.h5.File(self.path, "a") as f:
            f["nirs/data1/measurementList1/dataUnit"] = "mW"
        with self.assertRaises(IngestError):
            load_record(self.record)

    def test_processed_measurement_lists(self):
        with self.h5.File(self.path, "a") as f:
            block = f["nirs/data1"]
            del block["measurementList1"], block["measurementList2"], block["time"]
            block["time"] = np.arange(2000, 3000, 100)
            cols = block.create_group("measurementLists")
            cols["sourceIndex"] = cols["detectorIndex"] = [1, 1]
            cols["dataType"] = [99999, 99999]
            cols["dataTypeLabel"] = [b"HbO", b"HbR"]
            cols["dataUnit"] = [b"uM", b"uM"]
        s, _ = load_record(self.record)
        self.assertEqual(s.metadata["fnirs"]["kind"], "hb")
        self.assertEqual([c["chromophore"] for c in s.metadata["fnirs"]["channels"]], ["HbO", "HbR"])
        self.assertEqual(s.units, "uM")

    def test_mixed_layers_and_multiple_blocks_rejected(self):
        with self.h5.File(self.path, "a") as f:
            block = f["nirs/data1"]
            block["measurementList2/dataType"][()] = 99999
            block["measurementList2/dataTypeLabel"] = "dOD"
        with self.assertRaisesRegex(IngestError, "kind"):
            load_record(self.record)
        with self.h5.File(self.path, "a") as f:
            f.create_group("nirs/data2")
        with self.assertRaisesRegex(IngestError, "block"):
            load_record(self.record)

    def test_snirf_external_link_rejected_before_following(self):
        with self.h5.File(self.path, "a") as f:
            f["nirs/not_used"] = self.h5.ExternalLink("missing.h5", "/")
        with self.assertRaisesRegex(IngestError, "external"):
            load_record(self.record)

    def test_snirf_external_storage_rejected(self):
        with self.h5.File(self.path, "a") as f:
            f.create_dataset("remote", (1,), dtype="i4", external=[("unused.bin", 0, 4)])
        with self.assertRaisesRegex(IngestError, "external"):
            load_record(self.record)
