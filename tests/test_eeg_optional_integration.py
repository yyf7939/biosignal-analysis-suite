"""End-to-end integration for explicit ``metadata.eeg_optional`` analyses."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from biosig.contracts import AnalysisRequest, SignalRecord
from biosig.orchestrator import Orchestrator
from biosig.planner import PlanError
from tests._temp import workspace_temp_dir


REPO = Path(__file__).resolve().parents[1]
CHANNELS = ["C3", "C4", "Cz", "O1", "O2", "F3", "F4", "Pz"]


def _write_eeg(
    path: Path,
    *,
    sfreq: float = 128.0,
    seconds: float = 8.0,
    events: bool = True,
    seed: int = 17,
) -> None:
    rng = np.random.default_rng(seed)
    times = np.arange(int(round(sfreq * seconds))) / sfreq
    data = rng.normal(scale=2.0, size=(len(CHANNELS), times.size))
    data[CHANNELS.index("O1")] += 5.0 * np.sin(2.0 * np.pi * 10.0 * times)
    data[CHANNELS.index("O2")] += 4.0 * np.sin(2.0 * np.pi * 10.0 * times + 0.3)
    payload = {
        "data": data,
        "sfreq": sfreq,
        "ch_names": np.asarray(CHANNELS),
        "units": "uV",
    }
    if events:
        payload["events"] = json.dumps(
            [
                {"onset": 0.8 + index * 0.8, "label": "left" if index % 2 == 0 else "right", "duration": 0.4}
                for index in range(8)
            ]
        )
    np.savez_compressed(path, **payload)


def _request(
    request_id: str,
    records: list[SignalRecord],
    optional: dict,
    *,
    goal: str = "EEG 静息频谱与可选 ITPC/DFA/DPSS",
    paired: bool = False,
) -> AnalysisRequest:
    metadata = {"eeg_optional": optional}
    if paired:
        metadata["paired_analysis"] = True
    return AnalysisRequest(
        request_id=request_id,
        goal=goal,
        signals=records,
        intent_hints=["eeg.resting_power"],
        metadata=metadata,
    )


def _write_request(root: Path, request: AnalysisRequest, name: str = "request.json") -> Path:
    path = root / name
    path.write_text(
        json.dumps(request.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def _cli(*args: str) -> subprocess.CompletedProcess:
    if args[0] == "run" and "--resume" not in args:
        plan = _cli("plan", "--request", args[args.index("--request") + 1], "--json")
        if plan.returncode:
            return plan
        args = (*args, "--confirm-plan", json.loads(plan.stdout)["metadata"]["analysis_preview"]["confirmation_token"])
    return subprocess.run(
        [sys.executable, "-m", "biosig", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**dict(os.environ), "PYTHONIOENCODING": "utf-8"},
    )


class OptionalEegPlannerTests(unittest.TestCase):
    def test_old_dag_has_no_optional_steps_without_opt_in(self):
        with workspace_temp_dir("opt-plan-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz", events=False)
            request = _request(
                "old_dag",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {},
                goal="EEG 静息，历史做过 ITPC DFA max-T DPSS",
            )
            plan, _dataset, _effects = Orchestrator().plan_only(request)
            capabilities = {step.capability for step in plan.steps}
            self.assertFalse(
                capabilities & {"tf.itpc", "tf.multitaper", "feature.dfa", "stats.max_t", "tf.hilbert"}
            )
            self.assertNotIn("eeg_optional", plan.metadata)

            # The same list as a current request must require explicit parameters.
            request.goal = "EEG 静息 ITPC DFA max-T DPSS"
            with self.assertRaisesRegex(PlanError, r"eeg_optional\.(itpc|dfa|max_t)"):
                Orchestrator().plan_only(request)

    def test_explicit_configs_compose_optional_steps(self):
        with workspace_temp_dir("opt-plan-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz")
            request = _request(
                "opt_plan",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {
                    "itpc": {
                        "freqs_hz": [8.0, 10.0, 12.0],
                        "n_cycles": 5,
                        "n_resamples": 5,
                        "epoch_tmin_s": -0.2,
                        "epoch_tmax_s": 0.6,
                    },
                    "dfa": {"band_hz": [8.0, 13.0], "scales_s": [0.05, 0.1, 0.2]},
                    "multitaper": {"nw": 3, "k": 5, "nperseg": 256},
                },
            )
            plan, _dataset, _effects = Orchestrator().plan_only(request)
            capabilities = [step.capability for step in plan.steps]
            self.assertIn("tf.itpc", capabilities)
            self.assertIn("feature.dfa", capabilities)
            self.assertIn("tf.hilbert", capabilities)
            self.assertIn("tf.multitaper", capabilities)
            self.assertNotIn("tf.welch", capabilities)
            meta = plan.metadata["eeg_optional"]
            self.assertEqual(meta["requested"], ["dfa", "itpc", "multitaper"])
            itpc = next(step for step in plan.steps if step.capability == "tf.itpc")
            self.assertTrue(itpc.optional)
            self.assertEqual(itpc.params["freqs_hz"], [8.0, 10.0, 12.0])
            dfa = next(step for step in plan.steps if step.capability == "feature.dfa")
            self.assertEqual(dfa.params["band_hz"], [8.0, 13.0])
            self.assertEqual(dfa.params["scales_s"], [0.05, 0.1, 0.2])

    def test_invalid_config_is_usage_error_not_under_delivery(self):
        with workspace_temp_dir("opt-plan-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz", events=False)
            request = _request(
                "bad_config",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {"itpc": {"n_cycles": 5}},
            )
            with self.assertRaises(PlanError):
                Orchestrator().plan_only(request)

    def test_paired_dpss_refuses_mixed_sampling_axes(self):
        with workspace_temp_dir("opt-plan-") as folder:
            root = Path(folder)
            _write_eeg(root / "a.npz", sfreq=128.0)
            _write_eeg(root / "b.npz", sfreq=256.0)
            request = _request(
                "mixed_axes",
                [
                    SignalRecord(
                        signal_id="s01_background",
                        path=str(root / "a.npz"),
                        modality_hint="EEG",
                        metadata={"subject_id": "s01", "task": "background"},
                    ),
                    SignalRecord(
                        signal_id="s02_arithmetic",
                        path=str(root / "b.npz"),
                        modality_hint="EEG",
                        metadata={"subject_id": "s02", "task": "arithmetic"},
                    ),
                ],
                {
                    "multitaper": {"nw": 3, "k": 5},
                    "max_t": {
                        "contrast": ["background", "arithmetic"],
                        "bands": ["alpha"],
                        "n_permutations": 16,
                    },
                },
                paired=True,
            )
            plan, _dataset, _effects = Orchestrator().plan_only(request)
            self.assertFalse(any(step.capability == "tf.multitaper" for step in plan.steps))
            self.assertFalse(any(step.capability == "stats.max_t" for step in plan.steps))
            issues = plan.metadata["eeg_optional"]["issues"]
            self.assertTrue(any("different sampling rates" in issue for issue in issues))
            self.assertTrue(any("refusing to substitute Welch" in issue for issue in issues))

    def test_dpss_alias_normalizes_to_multitaper(self):
        with workspace_temp_dir("opt-plan-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz", events=False)
            request = _request(
                "dpss_alias",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {"dpss": {"nw": 3, "k": 5, "nperseg": 128}},
            )
            plan, _dataset, _effects = Orchestrator().plan_only(request)
            self.assertIn("tf.multitaper", [step.capability for step in plan.steps])
            self.assertEqual(plan.metadata["eeg_optional"]["requested"], ["multitaper"])


class OptionalEegCliTests(unittest.TestCase):
    def test_cli_positive_itpc_dfa_dpss_and_resume(self):
        with workspace_temp_dir("opt-cli-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz")
            request = _request(
                "opt_positive",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {
                    "itpc": {
                        "freqs_hz": [8.0, 10.0, 12.0],
                        "n_cycles": 5,
                        "n_resamples": 5,
                        "epoch_tmin_s": -0.2,
                        "epoch_tmax_s": 0.6,
                    },
                    "dfa": {"band_hz": [8.0, 13.0], "scales_s": [0.05, 0.1, 0.2]},
                    "multitaper": {"nw": 3, "k": 5, "nperseg": 256},
                },
            )
            request_path = _write_request(root, request)
            out = root / "run"
            process = _cli(
                "run",
                "--request",
                str(request_path),
                "--out",
                str(out),
                "--require-complete",
                "--json",
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "success")
            self.assertEqual(manifest["delivery_status"], "complete")
            reward = (out / "report.md").read_text(encoding="utf-8")
            for heading in (
                "ITPC 选用范围",
                "ITPC 各条件有效试次",
                "DFA 输入与实际频带",
                "DFA 每通道",
                "DPSS 静态谱配置（替换 tf.welch）",
            ):
                self.assertIn(heading, reward)
            self.assertIn("不作 p 值或条件推断", reward)
            self.assertIn("同一平衡子采样试次", reward)
            self.assertIn("erp=uV", reward)
            self.assertIn("ERP 上游基线", reward)
            self.assertIn("不做频率选择", reward)
            self.assertIn("仅解释有效掩膜内", reward)
            figure_index = json.loads((out / "figure_index.json").read_text(encoding="utf-8"))
            itpc_figures = [
                item
                for item in figure_index["figures"]
                if str(item.get("kind", "")).startswith("fig_itpc_reference")
            ]
            self.assertEqual(len(itpc_figures), 1)
            self.assertIn("Cz", itpc_figures[0]["caption"])
            self.assertIn("10 Hz", itpc_figures[0]["caption"])
            self.assertIn("ERP", itpc_figures[0]["caption"])
            self.assertIn("上游 epoch 基线", itpc_figures[0]["caption"])
            self.assertIn("未另做时频基线归一化", itpc_figures[0]["caption"])
            self.assertIn("仅解释有效掩膜内", itpc_figures[0]["caption"])
            self.assertIn("3σ", itpc_figures[0]["caption"])
            self.assertTrue((out / itpc_figures[0]["png"]).is_file())
            self.assertTrue((out / itpc_figures[0]["svg"]).is_file())
            itpc_svg = (out / itpc_figures[0]["svg"]).read_text(encoding="utf-8")
            self.assertIn("n=4", itpc_svg)
            self.assertIn("描述性", itpc_svg)
            self.assertIn("µV", itpc_svg)
            self.assertIn("µV²", itpc_svg)
            self.assertEqual(len(itpc_figures[0]["source_steps"]), 1)
            itpc_source = itpc_figures[0]["source_steps"][0]
            itpc_artifact = next(
                artifact
                for artifact in manifest["artifacts"].values()
                if artifact.get("step_id") == itpc_source
            )
            self.assertEqual(
                itpc_artifact["summary"]["signal_id"],
                itpc_figures[0]["signal_ids"][0],
            )
            wave_figures = [
                item for item in figure_index["figures"] if item.get("kind") == "wave"
            ]
            self.assertEqual(len(wave_figures), 1)
            main_bp = next(
                step
                for step in manifest["plan"]["steps"]
                if step.get("capability") == "filter.bandpass"
                and float(step.get("params", {}).get("h_freq", 0)) > 40
            )
            dfa_bp = next(
                step
                for step in manifest["plan"]["steps"]
                if step.get("capability") == "filter.bandpass"
                and step["step_id"] != main_bp["step_id"]
            )
            expected_wave = [
                main_bp["step_id"]
                if capability == "filter.bandpass"
                else next(
                    step["step_id"]
                    for step in manifest["plan"]["steps"]
                    if step.get("capability") == capability
                )
                for capability in (
                    "qc.signal_quality",
                    "filter.bandpass",
                    "filter.notch",
                    "preprocess.reference",
                    "artifact.ica",
                )
            ]
            self.assertEqual(wave_figures[0]["source_steps"], expected_wave)
            self.assertNotIn(dfa_bp["step_id"], wave_figures[0]["source_steps"])
            self.assertIn("8 个事件", wave_figures[0]["caption"])
            self.assertIn("图未叠加事件标记", wave_figures[0]["caption"])
            self.assertIn("ICA 实际剔除 0 个成分", wave_figures[0]["caption"])
            self.assertNotIn("无事件", wave_figures[0]["caption"])
            framework = next(
                item for item in figure_index["figures"] if item["kind"] == "fig1_framework"
            )
            self.assertIn(main_bp["step_id"], framework["source_steps"])
            self.assertIn(dfa_bp["step_id"], framework["source_steps"])
            framework_svg = (out / framework["svg"]).read_text(encoding="utf-8")
            self.assertEqual(framework_svg.count(">质量检查<"), 1)
            self.assertIn("共享前置", reward)
            self.assertIn("自 ICA", reward)
            producer = next(
                step["step_id"]
                for step in manifest["plan"]["steps"]
                if step.get("capability") in {"tf.multitaper", "tf.welch"}
            )
            psd_step = next(
                step["step_id"]
                for step in manifest["plan"]["steps"]
                if step.get("capability") == "viz.psd"
            )
            topomap_step = next(
                step["step_id"]
                for step in manifest["plan"]["steps"]
                if step.get("capability") == "viz.topomap"
            )
            psd_figure = next(
                item for item in figure_index["figures"] if item["kind"] == "psd"
            )
            topomap_figure = next(
                item for item in figure_index["figures"] if item["kind"] == "topomap"
            )
            self.assertEqual(psd_figure["signal_ids"], ["s1"])
            self.assertEqual(psd_figure["source_steps"], [producer, psd_step])
            self.assertIn("DPSS", psd_figure["caption"])
            self.assertIn("0–60 Hz", psd_figure["caption"])
            self.assertIn("64 Hz", psd_figure["caption"])
            self.assertIn("µV²/Hz", psd_figure["caption"])
            self.assertEqual(topomap_figure["signal_ids"], ["s1"])
            self.assertEqual(topomap_figure["source_steps"], [producer, topomap_step])
            self.assertIn("DPSS", topomap_figure["caption"])
            self.assertIn("alpha [8, 13) Hz", topomap_figure["caption"])
            self.assertIn("包含 8 Hz", topomap_figure["caption"])
            self.assertIn("不包含 13 Hz", topomap_figure["caption"])
            self.assertIn("示意图", topomap_figure["caption"])
            self.assertIn("未做空间插值", topomap_figure["caption"])
            self.assertIn("独立色标", topomap_figure["caption"])
            self.assertIn(
                "DPSS PSD",
                (out / psd_figure["svg"]).read_text(encoding="utf-8"),
            )
            self.assertIn(
                "alpha [8, 13) Hz · DPSS",
                (out / topomap_figure["svg"]).read_text(encoding="utf-8"),
            )
            self.assertIn("相对事件时间 (s)", (out / itpc_figures[0]["svg"]).read_text(encoding="utf-8"))
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn("DPSS 功率谱", html)
            self.assertIn("alpha [8, 13) Hz", html)
            self.assertIn("共享前置", html)
            # Large arrays must be blob references, not inline JSON.
            plan_steps = {step["step_id"]: step["capability"] for step in manifest["plan"]["steps"]}
            checked = False
            for artifact in manifest["artifacts"].values():
                step_id = artifact.get("step_id")
                if plan_steps.get(step_id) == "tf.itpc":
                    summary = artifact.get("summary", {})
                    condition = next(iter(summary["condition_results"].values()))
                    self.assertIn("__array_ref__", condition["itpc"])
                    checked = True
            self.assertTrue(checked)
            self.assertTrue(list((out / "blobs").glob("*.npy")))

            resumed = _cli(
                "run",
                "--resume",
                str(out),
                "--require-complete",
                "--json",
            )
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            resumed_payload = json.loads(resumed.stdout)
            self.assertTrue(resumed_payload["resumed"])
            self.assertEqual(resumed_payload["delivery_status"], "complete")
            resumed_index = json.loads(
                (out / "figure_index.json").read_text(encoding="utf-8")
            )
            resumed_waves = [
                item
                for item in resumed_index["figures"]
                if item.get("kind") == "wave"
            ]
            self.assertEqual(len(resumed_waves), 1)
            self.assertEqual(
                resumed_waves[0]["source_steps"], wave_figures[0]["source_steps"]
            )
            self.assertEqual(resumed_waves[0]["caption"], wave_figures[0]["caption"])

    def test_cli_valid_missing_events_is_explicit_under_delivery(self):
        with workspace_temp_dir("opt-missing-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz", events=False)
            request = _request(
                "opt_missing",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {"itpc": {"freqs_hz": [8.0, 10.0], "n_resamples": 3}},
            )
            request_path = _write_request(root, request)
            out = root / "run"
            process = _cli(
                "run",
                "--request",
                str(request_path),
                "--out",
                str(out),
                "--require-complete",
                "--json",
            )
            self.assertEqual(process.returncode, 2)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["delivery_status"], "partial")
            self.assertTrue(any("eeg_optional.itpc" in reason for reason in manifest["delivery_reasons"]))
            reward = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("欠交付说明", reward)
            self.assertNotIn("ITPC 各条件有效试次", reward)
            self.assertIn("未伪造结果", reward)
            no_event_index = json.loads(
                (out / "figure_index.json").read_text(encoding="utf-8")
            )
            no_event_waves = [
                item
                for item in no_event_index["figures"]
                if item.get("kind") == "wave"
            ]
            self.assertEqual(len(no_event_waves), 1)
            self.assertIn("无事件", no_event_waves[0]["caption"])

    def test_plain_eeg_wave_uses_actual_main_chain(self):
        with workspace_temp_dir("opt-plain-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz")
            request = _request(
                "plain_eeg",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {},
            )
            request_path = _write_request(root, request)
            out = root / "run"
            process = _cli(
                "run",
                "--request",
                str(request_path),
                "--out",
                str(out),
                "--require-complete",
                "--json",
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            index = json.loads((out / "figure_index.json").read_text(encoding="utf-8"))
            waves = [item for item in index["figures"] if item.get("kind") == "wave"]
            self.assertEqual(len(waves), 1)
            steps = {
                step["step_id"]: step for step in manifest["plan"]["steps"]
            }
            self.assertEqual(
                [steps[step_id]["capability"] for step_id in waves[0]["source_steps"]],
                [
                    "qc.signal_quality",
                    "filter.bandpass",
                    "filter.notch",
                    "preprocess.reference",
                    "artifact.ica",
                ],
            )
            self.assertIn("8 个事件", waves[0]["caption"])
            self.assertIn("图未叠加事件标记", waves[0]["caption"])
            psd = next(
                item for item in index["figures"] if item.get("kind") == "psd"
            )
            topomap = next(
                item for item in index["figures"] if item.get("kind") == "topomap"
            )
            self.assertIn("Welch", psd["caption"])
            self.assertNotIn("DPSS", psd["caption"])
            self.assertIn("Welch", topomap["caption"])
            self.assertNotIn("DPSS", topomap["caption"])
            self.assertIn("Welch PSD", (out / psd["svg"]).read_text(encoding="utf-8"))
            self.assertIn("Welch", (out / topomap["svg"]).read_text(encoding="utf-8"))
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn("Welch 功率谱", html)
            self.assertIn("alpha [8, 13) Hz", html)

    def test_paired_summary_without_max_t_keeps_report_derived_branch(self):
        with workspace_temp_dir("opt-paired-no-max-") as folder:
            root = Path(folder)
            records = []
            for subject_index, subject in enumerate(("s01", "s02")):
                for task_index, task in enumerate(("background", "arithmetic")):
                    path = root / f"{subject}_{task}.npz"
                    _write_eeg(
                        path,
                        seconds=8.0,
                        seed=500 + subject_index * 10 + task_index,
                    )
                    records.append(
                        SignalRecord(
                            signal_id=f"{subject}_{task}",
                            path=str(path),
                            modality_hint="EEG",
                            metadata={"subject_id": subject, "task": task},
                        )
                    )
            request = _request(
                "paired_no_max_t",
                records,
                {
                    "itpc": {
                        "freqs_hz": [10.0],
                        "n_resamples": 3,
                        "epoch_tmin_s": -0.2,
                        "epoch_tmax_s": 0.6,
                    },
                    "multitaper": {"nw": 3, "k": 5},
                },
                goal="EEG 配对 DPSS 频谱与 ITPC，不做 max-T",
                paired=True,
            )
            request_path = _write_request(root, request)
            out = root / "run"
            process = _cli(
                "run",
                "--request",
                str(request_path),
                "--out",
                str(out),
                "--require-complete",
                "--json",
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["delivery_status"], "complete")
            self.assertNotIn(
                "stats.max_t",
                [step.get("capability") for step in manifest["plan"]["steps"]],
            )
            index = json.loads((out / "figure_index.json").read_text(encoding="utf-8"))
            framework = next(
                item for item in index["figures"] if item["kind"] == "fig1_framework"
            )
            self.assertNotIn(
                "stats.max_t",
                [step.split(".")[-1] for step in framework["source_steps"]],
            )
            self.assertIn(
                "配对描述汇总", (out / framework["svg"]).read_text(encoding="utf-8")
            )
            self.assertNotIn(">max-T<", (out / framework["svg"]).read_text(encoding="utf-8"))
            reward = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("同一 DPSS 谱上于报告阶段派生", reward)
            self.assertIn("配对频谱描述", reward)

    def test_cli_invalid_structure_is_usage_error(self):
        with workspace_temp_dir("opt-bad-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz", events=False)
            request = _request(
                "opt_bad",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {"dfa": {"band_hz": [13.0, 8.0], "scales_s": [0.05, 0.1]}},
            )
            request_path = _write_request(root, request)
            process = _cli("plan", "--request", str(request_path), "--json")
            self.assertEqual(process.returncode, 1)
            self.assertIn("PlanError", process.stderr)

    def test_cli_paired_dpss_and_max_t_are_comparable(self):
        with workspace_temp_dir("opt-paired-") as folder:
            root = Path(folder)
            records = []
            for subject_index, subject in enumerate(("s01", "s02")):
                for task in ("background", "arithmetic"):
                    path = root / f"{subject}_{task}.npz"
                    _write_eeg(
                        path,
                        seconds=12.0,
                        seed=100 + subject_index * 10 + (task == "arithmetic"),
                    )
                    records.append(
                        SignalRecord(
                            signal_id=f"{subject}_{task}",
                            path=str(path),
                            modality_hint="EEG",
                            metadata={"subject_id": subject, "task": task},
                        )
                    )
            request = _request(
                "opt_paired",
                records,
                {
                    "itpc": {
                        "freqs_hz": [10.0],
                        "n_resamples": 3,
                        "epoch_tmin_s": -0.2,
                        "epoch_tmax_s": 0.6,
                    },
                    "multitaper": {"nw": 3, "k": 5},
                    "max_t": {
                        "contrast": ["background", "arithmetic"],
                        "bands": ["alpha", "beta"],
                        "n_permutations": 64,
                    },
                },
                goal="EEG 配对背景与心算频谱",
                paired=True,
            )
            request_path = _write_request(root, request)
            out = root / "run"
            process = _cli(
                "run",
                "--request",
                str(request_path),
                "--out",
                str(out),
                "--require-complete",
                "--json",
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["delivery_status"], "complete")
            reward = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("配对 max-T 实际结果", reward)
            self.assertIn("配对频谱描述", reward)
            self.assertIn("默认 `paired_spectral` 段落是描述性", reward)
            self.assertIn("所有 DPSS 谱共享一致", reward)
            self.assertIn("对比（目标−基线）", reward)
            self.assertIn("arithmetic − background", reward)
            self.assertNotIn("background − arithmetic", reward)
            self.assertIn("描述性心算−背景差值", reward)
            self.assertIn("心算−背景", reward)
            self.assertIn(
                "配对描述汇总在同一 DPSS 谱上于报告阶段派生，不消费 max-T 输出",
                reward,
            )
            figure_index = json.loads((out / "figure_index.json").read_text(encoding="utf-8"))
            paired_itpc = [
                item
                for item in figure_index["figures"]
                if str(item.get("kind", "")).startswith("fig_itpc_reference")
            ]
            self.assertEqual(len(paired_itpc), 1)
            self.assertIn("Cz", paired_itpc[0]["caption"])
            self.assertIn("上游 epoch 基线", paired_itpc[0]["caption"])
            self.assertIn("仅解释有效掩膜内", paired_itpc[0]["caption"])
            self.assertIn("该记录内部事件标签", paired_itpc[0]["caption"])
            self.assertEqual(len(paired_itpc[0]["source_steps"]), 1)
            source_step = paired_itpc[0]["source_steps"][0]
            source_artifact = next(
                artifact
                for artifact in manifest["artifacts"].values()
                if artifact.get("step_id") == source_step
            )
            self.assertEqual(
                source_artifact["summary"]["signal_id"],
                paired_itpc[0]["signal_ids"][0],
            )
            paired_itpc_svg = (out / paired_itpc[0]["svg"]).read_text(encoding="utf-8")
            self.assertIn("n=4", paired_itpc_svg)
            self.assertIn("描述性", paired_itpc_svg)
            self.assertIn("µV", paired_itpc_svg)
            self.assertIn("µV²", paired_itpc_svg)
            pipeline = [
                item for item in figure_index["figures"] if item.get("kind") == "pipeline"
            ]
            self.assertEqual(len(pipeline), 1)
            self.assertIn("8 个事件", pipeline[0]["caption"])
            self.assertIn("图未叠加事件标记", pipeline[0]["caption"])
            self.assertIn("ICA 实际剔除 0 个成分", pipeline[0]["caption"])
            plan_by_id = {
                step["step_id"]: step
                for step in manifest["plan"]["steps"]
                if isinstance(step, dict)
            }
            self.assertTrue(
                all(step_id in plan_by_id for step_id in pipeline[0]["source_steps"])
            )
            self.assertFalse(
                any(
                    plan_by_id[step_id].get("capability") == "filter.bandpass"
                    and float(plan_by_id[step_id].get("params", {}).get("h_freq", 0))
                    < 20
                    for step_id in pipeline[0]["source_steps"]
                )
            )
            method_text = reward.split("实际执行流程：", 1)[1].split("。", 1)[0]
            self.assertIn("max-T", method_text)
            self.assertIn("配对描述汇总", method_text)
            self.assertLess(
                method_text.index("max-T"), method_text.index("配对描述汇总")
            )
            spectrum = next(
                item for item in figure_index["figures"] if item.get("kind") == "spectrum"
            )
            electrodes = next(
                item for item in figure_index["figures"] if item.get("kind") == "electrodes"
            )
            self.assertIn("DPSS 功率谱", spectrum["caption"])
            self.assertIn("µV²/Hz", spectrum["caption"])
            self.assertIn("EEG 通道均值", spectrum["caption"])
            self.assertIn("DPSS Alpha [8, 13) Hz", electrodes["caption"])
            self.assertIn("包含 8 Hz", electrodes["caption"])
            self.assertIn("不包含 13 Hz", electrodes["caption"])
            self.assertIn("示意", electrodes["caption"])
            self.assertIn("未作空间插值", electrodes["caption"])
            self.assertIn("共用色标 0–", electrodes["caption"])
            self.assertEqual(len(spectrum["source_steps"]), 2)
            self.assertEqual(len(electrodes["source_steps"]), 2)
            quality = next(
                item for item in figure_index["figures"] if item.get("kind") == "quality"
            )
            ica = next(
                item for item in figure_index["figures"] if item.get("kind") == "ica"
            )
            differences = next(
                item for item in figure_index["figures"] if item.get("kind") == "differences"
            )
            self.assertIn("横向轻微错位", quality["caption"])
            self.assertIn("横向轻微错位", differences["caption"])
            # FastICA can hit its iteration limit on a different BLAS build.
            # Select the expected figure from the recorded fit, never its caption.
            fits = {
                step["outputs"]["signal"]["signal_id"]: step["metrics"]
                for step in manifest["steps"]
                if step["capability"] == "artifact.ica" and step["step_id"] in ica["source_steps"]
            }
            self.assertEqual(len(fits), 2)
            self.assertCountEqual(fits.keys(), ica["signal_ids"])
            fallback = []
            for sid in ica["signal_ids"]:
                self.assertEqual(fits[sid]["removed_components"], 0)
                if not fits[sid]["converged"]:
                    self.assertEqual(fits[sid]["fallback"], "passthrough")
                    fallback.append(sid)
            if fallback:
                self.assertIn("ICA 步骤输入与输出波形", ica["caption"])
                self.assertIn("、".join(fallback) + " 的 FastICA 未收敛，未剔除成分，输入与输出重合", ica["caption"])
                self.assertNotIn("超额峰度", ica["caption"])
            else:
                self.assertIn("实际剔除 0 个成分", ica["caption"])
                self.assertIn("未绘制剔除斜线", ica["caption"])

    def test_cli_missing_dpss_and_max_t_are_both_under_delivered(self):
        with workspace_temp_dir("opt-dpss-missing-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz", events=False)
            request = _request(
                "opt_dpss_missing",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {
                    "multitaper": {"nw": 3, "k": 5, "nperseg": 4096},
                    "max_t": {
                        "contrast": ["background", "arithmetic"],
                        "bands": ["alpha"],
                        "n_permutations": 16,
                    },
                },
            )
            request_path = _write_request(root, request)
            out = root / "run"
            process = _cli(
                "run",
                "--request",
                str(request_path),
                "--out",
                str(out),
                "--require-complete",
                "--json",
            )
            self.assertEqual(process.returncode, 2)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["delivery_status"], "partial")
            self.assertTrue(any("multitaper" in reason for reason in manifest["delivery_reasons"]))
            self.assertTrue(any("max_t" in reason for reason in manifest["delivery_reasons"]))
            reward = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("欠交付说明", reward)
            # Only the time-domain baseline succeeded. Missing requested
            # analyses belong to the delivery table, not the result heading.
            self.assertIn("## 3. 主要结果：EEG 基础分析", reward)
            self.assertIn("表 | EEG 全段时域特征", reward)
            self.assertIn("表 | 显式可选分析交付", reward)
            self.assertNotIn("DPSS 静态谱配置（替换 tf.welch）", reward)
            self.assertNotIn("配对 max-T 实际结果", reward)
            self.assertNotIn("fig_itpc_reference", reward)


    def test_cli_dfa_missing_scales_is_under_delivered(self):
        with workspace_temp_dir("opt-dfa-missing-") as folder:
            root = Path(folder)
            _write_eeg(root / "eeg.npz", events=False, seconds=4.0)
            request = _request(
                "opt_dfa_missing",
                [SignalRecord(signal_id="s1", path=str(root / "eeg.npz"), modality_hint="EEG")],
                {"dfa": {"band_hz": [8.0, 13.0], "scales_s": [3.0, 4.0]}},
            )
            request_path = _write_request(root, request)
            out = root / "run"
            process = _cli(
                "run",
                "--request",
                str(request_path),
                "--out",
                str(out),
                "--require-complete",
                "--json",
            )
            self.assertEqual(process.returncode, 2)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["delivery_status"], "partial")
            reward = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("欠交付说明", reward)
            self.assertNotIn("DFA 每通道", reward)


class PairedDemoExampleTests(unittest.TestCase):
    def test_demo_generates_reproducible_paired_max_t_request(self):
        with workspace_temp_dir("opt-demo-") as folder:
            out = Path(folder) / "demo"
            process = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "examples" / "eeg_optional_paired_demo.py"),
                    "--out",
                    str(out),
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            request_path = out / "request.json"
            request = json.loads(request_path.read_text(encoding="utf-8"))
            self.assertEqual(len(request["signals"]), 4)
            self.assertTrue(request["metadata"]["paired_analysis"])
            self.assertIn("max_t", request["metadata"]["eeg_optional"])
            self.assertEqual(
                {record["metadata"]["task"] for record in request["signals"]},
                {"background", "arithmetic"},
            )
            for record in request["signals"]:
                self.assertTrue((out / record["path"]).is_file())

            plan = _cli("plan", "--request", str(request_path), "--json")
            self.assertEqual(plan.returncode, 0, plan.stderr)
            payload = json.loads(plan.stdout)
            capabilities = {
                step["capability"]
                for step in payload["steps"]
                if isinstance(step, dict)
            }
            self.assertIn("tf.multitaper", capabilities)
            self.assertIn("stats.max_t", capabilities)


if __name__ == "__main__":
    unittest.main()
