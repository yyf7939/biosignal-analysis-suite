from __future__ import annotations

import unittest

from biosig.capabilities.report import ReportContext
from biosig.contracts import RunContext
from biosig.flow_steps import build_flow_graph, build_flow_spec, flow_source_steps, method_steps


def _ctx(plan_steps, signals, modality="EEG", executed=None, executed_step_ids=None):
    metadata = {
        "signals": signals,
        "executed_capabilities": sorted(executed or [s["capability"] for s in plan_steps]),
    }
    if executed_step_ids is not None:
        metadata["executed_step_ids"] = executed_step_ids
    return RunContext(
        run_id="r",
        request=None,
        workdir=".",
        seed=1,
        ruleset_version="t",
        ruleset_hash="t",
        metadata=metadata,
    )


def _rc(plan_steps, modality="EEG", executed=None, paired=False, paired_status=""):
    return ReportContext(
        modality=modality,
        task="spectral",
        channels=14,
        sfreq=128.0,
        units="a.u.",
        events=0,
        plan={"steps": plan_steps},
        analysis_type="测试",
        executed=frozenset(executed or [s["capability"] for s in plan_steps]),
        paired=paired,
        paired_status=paired_status,
    )


def _step(step_id, capability, inputs=None, params=None):
    return {"step_id": step_id, "capability": capability, "inputs": inputs or {}, "params": params or {}}


class FlowStepsTests(unittest.TestCase):
    def test_real_dag_branches_use_inputs_and_keep_parent_paths(self):
        steps = [
            _step("q", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("bp", "filter.bandpass", {"signal": "q.signal"}, {"l_freq": 0.5, "h_freq": 45.0}),
            _step("notch", "filter.notch", {"signal": "bp.signal"}, {"freq": 50.0}),
            _step("ref", "preprocess.reference", {"signal": "notch.signal"}),
            _step("ica", "artifact.ica", {"signal": "ref.signal"}),
            _step("spec", "tf.multitaper", {"signal": "ica.signal"}, {"nw": 3, "k": 5}),
            _step("epoch", "epoch.events", {"signal": "ica.signal"}),
            _step("itpc", "tf.itpc", {"epochs": "epoch.epochs"}),
            _step("dfa_bp", "filter.bandpass", {"signal": "ica.signal"}, {"l_freq": 8.0, "h_freq": 13.0}),
            _step("hilbert", "tf.hilbert", {"signal": "dfa_bp.signal"}),
            _step("dfa", "feature.dfa", {"signal": "hilbert.signal"}),
        ]
        ctx = _ctx(steps, [{"signal_id": "eeg", "modality": "EEG"}])
        rc = _rc(steps)
        _, lanes = build_flow_spec(ctx, rc)
        self.assertEqual(len(lanes), 3)
        labels = [label for label, _ in lanes]
        self.assertTrue(any("DPSS" in label for label in labels))
        self.assertTrue(any("ITPC" in label for label in labels))
        self.assertTrue(any("DFA" in label for label in labels))
        paths = [[name for name, _ in nodes] for _, nodes in lanes]
        self.assertTrue(all(path[:6] == ["EEG", "质量检查", "带通滤波", "工频陷波", "重参考", "ICA去伪迹"] for path in paths))
        self.assertIn("ITPC", [name for name, _ in lanes[1][1]])
        self.assertEqual(flow_source_steps(rc, ctx)[-3:], ["dfa_bp", "hilbert", "dfa"])

    def test_paired_flow_summary_and_max_t_are_parallel_after_dpss(self):
        base = [
            _step("q", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("bp", "filter.bandpass", {"signal": "q.signal"}, {"l_freq": 0.5, "h_freq": 45.0}),
            _step("notch", "filter.notch", {"signal": "bp.signal"}, {"freq": 50.0}),
            _step("ref", "preprocess.reference", {"signal": "notch.signal"}),
            _step("ica", "artifact.ica", {"signal": "ref.signal"}),
            _step("spec", "tf.multitaper", {"signal": "ica.signal"}, {"nw": 3, "k": 5}),
            _step("epoch", "epoch.events", {"signal": "ica.signal"}),
            _step("itpc", "tf.itpc", {"epochs": "epoch.epochs"}),
        ]
        ctx = _ctx(base, [{"signal_id": "eeg", "modality": "EEG"}])
        rc = _rc(base, paired=True, paired_status="complete")
        _, lanes = build_flow_spec(ctx, rc)
        labels = [label for label, _ in lanes]
        self.assertTrue(any("配对描述汇总" in label for label in labels))
        self.assertTrue(any("ITPC" in label for label in labels))
        self.assertFalse(any("max-T" in label for label in labels))
        summary_lane = next(nodes for label, nodes in lanes if "配对描述汇总" in label)
        self.assertEqual(summary_lane[-1][0], "配对描述汇总")
        self.assertIn("报告阶段派生", summary_lane[-1][1])
        graph = build_flow_graph(ctx, rc)
        self.assertIsNotNone(graph)
        self.assertEqual(graph["root"], "synthetic:input")
        self.assertEqual(
            len([node for node in graph["nodes"].values() if node["name"] == "质量检查"]),
            1,
        )
        self.assertTrue(
            any("配对描述汇总" in item["label"] for item in graph["terminals"])
        )

        with_max_t = base + [
            _step("maxt", "stats.max_t", {"bundle": "bundle.collect"}),
        ]
        ctx2 = _ctx(with_max_t, [{"signal_id": "eeg", "modality": "EEG"}])
        rc2 = _rc(with_max_t, paired=True, paired_status="complete")
        _, lanes2 = build_flow_spec(ctx2, rc2)
        max_lanes = [(label, nodes) for label, nodes in lanes2 if "max-T" in label]
        self.assertEqual(len(max_lanes), 1)
        self.assertEqual(max_lanes[0][1][-1][0], "max-T")
        self.assertNotIn("配对描述汇总", [name for name, _ in max_lanes[0][1]])
        summary_lanes2 = [
            (label, nodes) for label, nodes in lanes2 if "配对描述汇总" in label
        ]
        self.assertEqual(len(summary_lanes2), 1)
        self.assertEqual(summary_lanes2[0][1][-1][0], "配对描述汇总")
        self.assertEqual(flow_source_steps(rc2, ctx2)[-1], "maxt")
        graph2 = build_flow_graph(ctx2, rc2)
        self.assertIsNotNone(graph2)
        children = {
            parent: [child for source, child in graph2["edges"] if source == parent]
            for parent in graph2["nodes"]
        }
        self.assertIn("spec", children)
        self.assertEqual(
            {graph2["nodes"][child]["name"] for child in children["spec"]},
            {"max-T", "配对描述汇总"},
        )

    def test_single_lane_dedupes_and_skips_helpers(self):
        steps = [
            _step("q1", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("b1", "filter.bandpass", {"signal": "q1.signal"}, {"l_freq": 0.5, "h_freq": 45.0}),
            _step("n1", "filter.notch", {"signal": "b1.signal"}, {"freq": 50.0}),
            _step("w1", "tf.welch", {"signal": "n1.signal"}, {"nperseg": 1024, "window": "hann"}),
            _step("q2", "qc.signal_quality", {"signal": "source:eeg2"}),
            _step("w2", "tf.welch", {"signal": "q2.signal"}),
            _step("v1", "viz.psd", {"spectral": "w1.spectral"}),
            _step("r1", "report.export", {"bundle": "b1.bundle"}),
            _step("bundle", "bundle.collect", {"x": "w1.spectral"}),
        ]
        ctx = _ctx(steps, [{"signal_id": "eeg", "modality": "EEG"}, {"signal_id": "eeg2", "modality": "EEG"}])
        rc = _rc(steps)
        header, lanes = build_flow_spec(ctx, rc)
        self.assertIn("EEG", header)
        self.assertIn("14 通道", header)
        self.assertIn("128 Hz", header)
        self.assertEqual(len(lanes), 1)
        branch, nodes = lanes[0]
        self.assertEqual(branch, "")
        names = [name for name, _ in nodes]
        self.assertEqual(names[0], "EEG")
        self.assertEqual(names[-1], "Welch谱")  # last real method is the orange endpoint
        self.assertIn("带通滤波", names)
        self.assertIn("Welch谱", names)
        self.assertEqual(names.count("Welch谱"), 1)  # duplicate across signals
        self.assertNotIn("viz.psd", names)
        self.assertNotIn("report.export", names)
        self.assertNotIn("报告", names)
        params = dict(nodes)
        self.assertEqual(params["带通滤波"], "0.5–45 Hz")
        self.assertEqual(params["工频陷波"], "50 Hz")
        self.assertEqual(params["Welch谱"], "窗长 1024 点")
        # The figure and methods use the same actual step sequence.
        self.assertEqual(method_steps(rc, ctx), names[1:])

    def test_unexecuted_steps_are_absent(self):
        steps = [
            _step("q", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("i", "artifact.ica", {"signal": "q.signal"}, {"remove_kurtosis": 5.0}),
            _step("w", "tf.welch", {"signal": "i.signal"}),
        ]
        ctx = _ctx(steps, [{"signal_id": "eeg", "modality": "EEG"}], executed={"qc.signal_quality"})
        _, lanes = build_flow_spec(ctx, _rc(steps, executed={"qc.signal_quality"}))
        names = [n for n, _ in lanes[0][1]]
        self.assertIn("质量检查", names)
        self.assertNotIn("ICA去伪迹", names)
        self.assertNotIn("Welch谱", names)

    def test_paired_status_drives_summary_and_methods(self):
        steps = [
            _step("q", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("w", "tf.welch", {"signal": "q.signal"}),
        ]
        ctx = _ctx(steps, [{"signal_id": "eeg", "modality": "EEG"}])
        rc = _rc(steps, paired=True, paired_status="partial")
        _, lanes = build_flow_spec(ctx, rc)
        names = [n for n, _ in lanes[0][1]]
        self.assertEqual(names.count("配对检查"), 1)
        self.assertNotIn("配对汇总", names)
        self.assertEqual(names[-1], "配对检查")
        self.assertIn("配对检查", method_steps(rc, ctx))

    def test_typical_paired_flow_has_exactly_eight_nodes(self):
        steps = [
            _step("q", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("b", "filter.bandpass", {"signal": "q.signal"}, {"l_freq": 0.5, "h_freq": 45.0}),
            _step("n", "filter.notch", {"signal": "b.signal"}, {"freq": 50.0}),
            _step("r", "preprocess.reference", {"signal": "n.signal"}, {"method": "average"}),
            _step("i", "artifact.ica", {"signal": "r.signal"}, {"remove_kurtosis": 5.0}),
            _step("w", "tf.welch", {"signal": "i.signal"}, {"nperseg": 1024}),
        ]
        ctx = _ctx(steps, [{"signal_id": "eeg", "modality": "EEG"}])
        rc = _rc(steps, paired=True, paired_status="complete")
        _, lanes = build_flow_spec(ctx, rc)
        self.assertEqual(len(lanes[0][1]), 8)
        self.assertEqual(lanes[0][1][-1][0], "配对汇总")

    def test_parallel_lanes_only_for_distinct_modalities(self):
        steps = [
            _step("eq", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("eb", "filter.bandpass", {"signal": "eq.signal"}, {"l_freq": 0.5, "h_freq": 45.0}),
            _step("mq", "qc.signal_quality", {"signal": "source:emg"}),
            _step("mb", "filter.bandpass", {"signal": "mq.signal"}, {"l_freq": 20.0, "h_freq": 450.0}),
            _step("r", "report.export", {"bundle": "all"}),
        ]
        ctx = _ctx(
            steps,
            [{"signal_id": "eeg", "modality": "EEG"}, {"signal_id": "emg", "modality": "EMG"}],
            modality="MULTIMODAL",
        )
        rc = _rc(steps, modality="MULTIMODAL")
        header, lanes = build_flow_spec(ctx, rc)
        self.assertIn("MULTIMODAL", header)
        self.assertEqual([name for name, _ in lanes], ["EEG", "EMG"])
        self.assertEqual(lanes[0][1][0][0], "EEG")
        self.assertEqual(lanes[1][1][0][0], "EMG")
        self.assertEqual(lanes[0][1][-1][0], "带通滤波")
        self.assertIn("0.5–45 Hz", [param for _, param in lanes[0][1]])
        self.assertIn("20–450 Hz", [param for _, param in lanes[1][1]])

    def test_short_names_are_at_most_six_characters(self):
        steps = [
            _step("q", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("i", "artifact.ica", {"signal": "q.signal"}),
            _step("w", "tf.welch", {"signal": "i.signal"}),
        ]
        ctx = _ctx(steps, [{"signal_id": "eeg", "modality": "EEG"}])
        _, lanes = build_flow_spec(ctx, _rc(steps))
        for name, _ in lanes[0][1]:
            if name != "EEG":
                self.assertLessEqual(len(name), 6, name)

    def test_no_steps_has_only_input(self):
        ctx = _ctx([], [])
        rc = _rc([])
        _, lanes = build_flow_spec(ctx, rc)
        self.assertEqual([n for n, _ in lanes[0][1]], ["EEG"])

    def test_executed_step_ids_take_precedence_over_capabilities(self):
        steps = [
            _step("q", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("b1", "filter.bandpass", {"signal": "q.signal"}, {"l_freq": 0.5, "h_freq": 45.0}),
            _step("b2", "filter.bandpass", {"signal": "source:other"}, {"l_freq": 20.0, "h_freq": 450.0}),
        ]
        ctx = _ctx(
            steps,
            [{"signal_id": "eeg", "modality": "EEG"}, {"signal_id": "other", "modality": "EEG"}],
            executed={"qc.signal_quality", "filter.bandpass"},
            executed_step_ids=["q", "b1"],
        )
        _, lanes = build_flow_spec(ctx, _rc(steps, executed={"qc.signal_quality", "filter.bandpass"}))
        params = [param for _, param in lanes[0][1]]
        self.assertIn("0.5–45 Hz", params)
        self.assertNotIn("20–450 Hz", params)

    def test_executed_step_ids_do_not_add_failed_dependencies(self):
        steps = [
            _step("q", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("b", "filter.bandpass", {"signal": "q.signal"}, {"l_freq": 0.5, "h_freq": 45.0}),
            _step("w", "tf.welch", {"signal": "b.signal"}, {"nperseg": 1024, "window": "hann"}),
        ]
        ctx = _ctx(
            steps,
            [{"signal_id": "eeg", "modality": "EEG"}],
            executed={"filter.bandpass", "tf.welch"},
            executed_step_ids=["b", "w"],
        )
        _, lanes = build_flow_spec(ctx, _rc(steps, executed={"filter.bandpass", "tf.welch"}))
        names = [name for name, _ in lanes[0][1]]
        self.assertNotIn("质量检查", names)
        self.assertIn("带通滤波", names)
        self.assertIn("Welch谱", names)
        self.assertEqual(dict(lanes[0][1])["Welch谱"], "窗长 1024 点")

    def test_trend_and_ica_names(self):
        steps = [
            _step("q", "qc.signal_quality", {"signal": "source:eeg"}),
            _step("i", "artifact.ica", {"signal": "q.signal"}, {"remove_kurtosis": 5.0}),
            _step("s", "stats.trend", {"signal": "i.signal"}),
        ]
        ctx = _ctx(steps, [{"signal_id": "eeg", "modality": "EEG"}])
        _, lanes = build_flow_spec(ctx, _rc(steps))
        nodes = lanes[0][1]
        names = [name for name, _ in nodes]
        params = dict(nodes)
        self.assertIn("ICA去伪迹", names)
        self.assertEqual(params["ICA去伪迹"], "峰度阈值 5")
        self.assertIn("趋势检验", names)


if __name__ == "__main__":
    unittest.main()
