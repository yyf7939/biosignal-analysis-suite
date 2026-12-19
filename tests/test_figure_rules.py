import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from biosig.contracts import Figure, SpectralResult
from biosig.figure_rules import (
    _ica,
    _maps,
    _wave,
    _wave_chain,
    figure_index,
    main_spectral_step,
    paired_figures,
    trace_processing_chain,
)
from biosig.figstyle import save_figure
import matplotlib.pyplot as plt
from tests._temp import workspace_temp_dir


class FigureTests(unittest.TestCase):
    def test_missing_inputs_do_not_generate_examples(self):
        self.assertIsNone(_ica({}, ["s1", "s2"]))
        self.assertIsNone(_wave({}, "s1"))
        self.assertIsNone(_maps([], []))
        figs, notes = paired_figures(None, {}, {"pairs": [{}], "unit_status": "mixed"})
        self.assertFalse(figs)
        self.assertTrue(notes)

    def test_electrode_panels_share_limits_and_only_known_positions(self):
        specs = [SpectralResult(np.arange(3), np.ones((4,3)), ["C3","C4","Cz","other"],
                 band_power={"alpha":np.array([1.,2.,maximum,999.])}, metadata={"units":"uV"})
                 for maximum in (4.,7.)]
        fig = _maps(specs, ["s1","s2"])
        self.addCleanup(plt.close, fig)
        self.assertEqual(fig.omitted_electrodes, ["OTHER"])
        self.assertEqual([ax.collections[0].get_clim() for ax in fig.axes[:2]], [(0.,7.), (0.,7.)])
        self.assertEqual(len(fig.axes), 3)

    def test_no_reprocessing_for_waveform(self):
        raw = dict(channel="Cz",fs=10,units="uV",samples=np.arange(20),params={})
        ref = dict(raw,samples=np.arange(20)-5)
        fig = _wave({"qc.signal_quality":raw,"preprocess.reference":ref}, "s1")
        self.addCleanup(plt.close,fig)
        self.assertEqual(len(fig.axes),2)
        self.assertEqual(fig.axes[0].get_ylim(),fig.axes[1].get_ylim())
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(),ref["samples"])

    def test_wave_traces_main_spectrum_branch_not_dfa_branch(self):
        def step(step_id, capability, inputs, **params):
            return {
                "step_id": step_id,
                "capability": capability,
                "inputs": inputs,
                "params": params,
            }

        plan = [
            step("qc", "qc.signal_quality", {"signal": "source:s1"}),
            step("bp_main", "filter.bandpass", {"signal": "qc.signal"}, l_freq=0.5, h_freq=45.0),
            step("notch", "filter.notch", {"signal": "bp_main.signal"}, freq=50.0),
            step("ref", "preprocess.reference", {"signal": "notch.signal"}, method="average"),
            step("ica", "artifact.ica", {"signal": "ref.signal"}, n_components=7),
            step("spec", "tf.multitaper", {"signal": "ica.signal"}, nw=3, k=5),
            step("spec_alt", "tf.welch", {"signal": "ica.signal"}, nperseg=128),
            step("viz_psd", "viz.psd", {"spectral": "spec.spectral"}),
            step("bp_dfa", "filter.bandpass", {"signal": "ica.signal"}, l_freq=8.0, h_freq=13.0),
            step("hilbert", "tf.hilbert", {"signal": "bp_dfa.signal"}),
        ]
        records = {}
        for item in plan:
            if item["capability"] not in {
                "qc.signal_quality",
                "filter.bandpass",
                "filter.notch",
                "preprocess.reference",
                "artifact.ica",
            }:
                continue
            records[item["step_id"]] = {
                "step": item["step_id"],
                "capability": item["capability"],
                "signal_id": "s1",
                "channel": "Cz",
                "fs": 10.0,
                "units": "uV",
                "samples": np.arange(20, dtype=float) + len(records),
                "params": item["params"],
            }
        ctx = SimpleNamespace(
            metadata={
                "plan": {"steps": plan},
                "_figure_stage_records": records,
                "_welch_sources": {"s1": "spec_alt"},
                "_spectral_sources": {"s1": {"spec": True, "spec_alt": True}},
                "executed_step_ids": [item["step_id"] for item in plan],
                "signals": [{"signal_id": "s1", "events": 8}],
            }
        )
        chain, missing = trace_processing_chain(ctx, "s1")
        self.assertEqual(main_spectral_step(ctx, "s1"), "spec")
        self.assertEqual(missing, [])
        self.assertEqual(
            [item["step"] for item in chain],
            ["qc", "bp_main", "notch", "ref", "ica"],
        )
        fig = _wave_chain(chain, "s1")
        self.addCleanup(plt.close, fig)
        labels = [axis.get_ylabel() for axis in fig.axes]
        self.assertIn("0.5–45 Hz", labels[1])
        self.assertNotIn("8–13 Hz", "\n".join(labels))

        broken = SimpleNamespace(
            metadata={
                **ctx.metadata,
                "_figure_stage_records": {
                    key: value for key, value in records.items() if key != "notch"
                },
            }
        )
        broken_chain, broken_missing = trace_processing_chain(broken, "s1")
        self.assertTrue(broken_missing)
        self.assertNotIn("notch", [item["step"] for item in broken_chain])

    def test_output_contract_and_duplicates(self):
        with workspace_temp_dir("figure-") as folder:
            ctx=SimpleNamespace(run_id="audit", workdir=folder, path=lambda s:str(Path(folder)/s))
            fig,ax=plt.subplots()
            self.addCleanup(plt.close,fig)
            ax.plot([1,2])
            with self.assertRaises(ValueError):
                save_figure(fig,ctx.path("test"),dpi=120)
            paths=save_figure(fig,ctx.path("test"))
            art=Figure(paths["png"],"图","test",{"svg":paths["svg"]})
            figure_index(ctx,[art],[])
            obj=json.loads(Path(ctx.path("figure_index.json")).read_text(encoding="utf8"))
            self.assertEqual(len(obj["figures"][0]["sha256"]),64)
            with self.assertRaises(ValueError):
                figure_index(ctx,[art,art],[])
            Path(paths["svg"]).write_text("<svg/>",encoding="utf8")
            with self.assertRaises(ValueError):
                figure_index(ctx,[art],[])
