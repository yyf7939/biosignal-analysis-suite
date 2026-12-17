import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from biosig.contracts import Figure, SpectralResult
from biosig.figure_rules import _ica, _maps, _wave, figure_index, paired_figures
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

    def test_no_reprocessing_for_waveform(self):
        raw = dict(channel="Cz",fs=10,units="uV",samples=np.arange(20),params={})
        ref = dict(raw,samples=np.arange(20)-5)
        fig = _wave({"qc.signal_quality":raw,"preprocess.reference":ref}, "s1")
        self.addCleanup(plt.close,fig)
        self.assertEqual(len(fig.axes),2)
        self.assertEqual(fig.axes[0].get_ylim(),fig.axes[1].get_ylim())
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(),ref["samples"])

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
