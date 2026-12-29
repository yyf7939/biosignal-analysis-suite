from __future__ import annotations

import unittest
from pathlib import Path
from uuid import uuid4

from biosig.capabilities.report import ExportReport
from biosig.contracts import AAMIResult, AnalysisRequest, ComplianceResult, RunContext, SignalRecord, StatsResult
from biosig.report_layout import render_html


ROOT = Path("runs") / "test-report-sections"


def _ctx(
    modality: str,
    goal: str,
    *,
    steps: list[str] | None = None,
    executed: list[str] | None = None,
    skipped: list[str] | None = None,
    intent_hints: list[str] | None = None,
) -> RunContext:
    record = SignalRecord("s1", "s1.npz", modality_hint=modality, metadata={"dataset": "MIT-BIH record 100"})
    request = AnalysisRequest(
        request_id="report-test",
        goal=goal,
        signals=[record],
        intent_hints=intent_hints or [],
    )
    return RunContext(
        run_id="r",
        request=request,
        workdir=str(ROOT / uuid4().hex),
        seed=1,
        ruleset_version="t",
        ruleset_hash="t",
        metadata={
            "plan": {
                "steps": [{"capability": c} for c in (steps or ["qc.signal_quality"])],
                "intents": {"matches": []},
                "identification": {"streams": []},
            },
            "signals": [
                {
                    "signal_id": "s1",
                    "modality": modality,
                    "channels": 1,
                    "sfreq": 100.0,
                    "units": "uV",
                    "events": 0,
                }
            ],
            "executed_capabilities": executed or ["qc.signal_quality"],
            "skipped_capabilities": skipped or [],
            "failed_capabilities": [],
        },
    )


def _render(ctx: RunContext, bundle: dict | None = None):
    report = ExportReport().run(
        ctx,
        {"bundle": bundle or {}},
        {"include_figures": False, "title": "t"},
    ).outputs["report"]
    return report, Path(report.markdown_path).read_text(encoding="utf-8"), Path(report.html_path).read_text(encoding="utf-8")


class ReportSectionTests(unittest.TestCase):
    def test_mitdb_source_does_not_enable_aami(self):
        ctx = _ctx(
            "ECG",
            "ECG 心率变异性分析：基于 MIT-BIH 记录 100 的逐搏标注，输出 RR、HRV 与报告。",
            steps=["qc.signal_quality", "ecg.delineate", "feature.hrv"],
            executed=["qc.signal_quality", "ecg.delineate", "feature.hrv"],
        )
        report, md, _ = _render(ctx)
        self.assertNotIn("AAMI EC57", md)
        self.assertNotIn("MIT-BIH 评价", md)
        self.assertNotIn("COBIDAS", md)
        self.assertNotIn("TRIPOD", md)
        self.assertNotIn("aami", report.sections)
        self.assertNotIn("compliance", report.sections)
        self.assertNotIn("未进行模型", md)

    def test_explicit_aami_without_result_is_incomplete_and_explains_unplanned(self):
        ctx = _ctx("ECG", "ECG AAMI EC57 评价", steps=["qc.signal_quality"])
        report, md, _ = _render(ctx)
        self.assertIn("AAMI 评价提示", md)
        self.assertIn("未进入分析计划", md)
        self.assertNotIn("ECG AAMI EC57 / MIT-BIH 评价", md)
        self.assertIn("| 目标交付 | incomplete |", md)
        self.assertNotIn("aami", report.sections)
        self.assertEqual(report.metadata["delivery_status"], "incomplete")
        self.assertEqual(ctx.metadata["delivery"]["status"], "incomplete")

    def test_aami_skipped_step_reason_is_concrete(self):
        ctx = _ctx(
            "ECG",
            "ECG AAMI EC57 评价",
            steps=["qc.signal_quality", "ecg.aami_eval"],
            executed=["qc.signal_quality"],
            skipped=["ecg.aami_eval"],
        )
        report, md, _ = _render(ctx)
        self.assertIn("执行状态为 skipped", md)
        self.assertIn("AAMI 评价提示", md)
        self.assertNotIn("aami", report.sections)
        self.assertEqual(report.metadata["delivery_status"], "incomplete")

    def test_empty_aami_result_is_not_valid(self):
        ctx = _ctx("ECG", "ECG AAMI EC57 评价", steps=["qc.signal_quality", "ecg.aami_eval"], executed=["qc.signal_quality", "ecg.aami_eval"])
        empty = AAMIResult(per_class={}, overall={}, labels=[], predictions=[])
        report, md, _ = _render(ctx, {"aami": empty})
        self.assertIn("per_class/overall 为空", md)
        self.assertNotIn("AAMI EC57 指标", md)
        self.assertNotIn("aami", report.sections)
        self.assertEqual(report.metadata["delivery_status"], "incomplete")

    def test_valid_aami_result_is_shown(self):
        ctx = _ctx("ECG", "ECG AAMI EC57 评价", steps=["qc.signal_quality", "ecg.aami_eval"], executed=["qc.signal_quality", "ecg.aami_eval"])
        result = AAMIResult(
            per_class={"N": {"tp": 10, "fp": 1, "fn": 2, "se": 0.8333, "ppv": 0.9091, "fpr": 0.1}},
            overall={"se": 0.8333, "ppv": 0.9091, "fpr": 0.1},
            labels=["N"],
            predictions=["N"],
        )
        report, md, _ = _render(ctx, {"aami": result})
        self.assertIn("AAMI EC57 指标", md)
        self.assertIn("0.8333", md)
        self.assertEqual(report.metadata["delivery_status"], "complete")
        self.assertIn("aami", report.sections)

    def test_pure_eeg_has_cobidas_but_no_aami_or_tripod(self):
        ctx = _ctx("EEG", "EEG 频谱与质量检查", steps=["qc.signal_quality", "tf.welch"], executed=["qc.signal_quality", "tf.welch"])
        report, md, _ = _render(ctx)
        self.assertIn("COBIDAS MEEG", md)
        self.assertIn("没有可用的合规清单结果", md)
        self.assertNotIn("TRIPOD", md)
        self.assertNotIn("AAMI", md)
        self.assertNotIn("概率校准", md)
        self.assertIn("compliance", report.sections)
        self.assertNotIn("aami", report.sections)
        self.assertNotIn("explainability_calibration", report.sections)

    def test_actual_checklist_replaces_eeg_guidance(self):
        ctx = _ctx("EEG", "规范检查", executed=["qc.signal_quality", "report.compliance"])
        checklist = ComplianceResult("cobidas", [
            dict(id="ref", requirement="参考", status="missing", evidence="待复核")
        ], ["ref"])
        report, md, _ = _render(ctx, {"compliance": checklist})
        self.assertIn("compliance", report.sections)
        self.assertIn("待复核", md)
        self.assertNotIn("没有可用的合规清单结果", md)

    def test_pure_emg_omits_compliance_aami_and_model_filler(self):
        ctx = _ctx("EMG", "EMG 疲劳分析", steps=["qc.signal_quality", "feature.emg_fatigue"], executed=["qc.signal_quality", "feature.emg_fatigue"])
        report, md, _ = _render(ctx)
        self.assertNotIn("COBIDAS", md)
        self.assertNotIn("AAMI", md)
        self.assertNotIn("TRIPOD", md)
        self.assertNotIn("未进行模型", md)
        self.assertNotIn("compliance", report.sections)
        self.assertNotIn("aami", report.sections)

    def test_descriptive_stats_show_features_without_p_columns(self):
        ctx = _ctx("ECG", "ECG 心率变异性描述统计", steps=["qc.signal_quality", "stats.describe"], executed=["qc.signal_quality", "stats.describe"])
        stats = StatsResult(
            test="descriptive",
            statistic=772.7,
            pvalue=1.0,
            per_feature=[
                {"feature": "mean_nn_ms", "n": 1, "mean": 772.681, "sd": 0.0, "sem": 0.0, "ci_low": 772.681, "ci_high": 772.681},
                {"feature": "sdnn_ms", "n": 1, "mean": 182.237, "sd": 0.0, "sem": 0.0, "ci_low": 182.237, "ci_high": 182.237},
            ],
        )
        report, md, _ = _render(ctx, {"stats": stats})
        self.assertIn("主要结果：统计描述", md)
        self.assertNotIn("统计描述与推断", md)
        self.assertIn("mean_nn_ms", md)
        self.assertIn("sdnn_ms", md)
        self.assertIn("772.7", md)
        self.assertNotIn("最小 p", md)
        self.assertNotIn("| p |", md)
        self.assertNotIn("| 特征 | n | 均值 | SD | SEM | 95% CI |", md)
        self.assertNotIn("772.7–772.7", md)
        self.assertIn("描述统计（逐特征）", md)

    def test_true_inference_keeps_p_columns_and_title(self):
        ctx = _ctx("ECG", "ECG 统计检验", steps=["qc.signal_quality", "stats.test"], executed=["qc.signal_quality", "stats.test"])
        stats = StatsResult(
            test="wilcoxon",
            statistic=3.2,
            pvalue=0.01,
            corrected_pvalue=0.02,
            per_feature=[{"feature": "sdnn_ms", "p": 0.01, "p_corrected": 0.02}],
        )
        report, md, _ = _render(ctx, {"stats": stats})
        self.assertIn("主要结果：统计推断", md)
        self.assertIn("统计检验汇总", md)
        self.assertIn("最小 p", md)
        self.assertIn("p", md)

    def test_headings_are_sequential_and_toc_anchors_match(self):
        ctx = _ctx("ECG", "ECG 心率变异性分析", steps=["qc.signal_quality", "feature.hrv"], executed=["qc.signal_quality", "feature.hrv"])
        report, md, html = _render(ctx)
        numbers = [int(line.split(".")[0][3:]) for line in md.splitlines() if line.startswith("## ")]
        self.assertEqual(numbers, list(range(1, len(numbers) + 1)))
        self.assertIn('class="toc"', html)
        for number in numbers:
            self.assertIn(f'id="chapter-{number}"', html)
            self.assertIn(f'href="#chapter-{number}"', html)

    def test_topomap_uses_centered_limited_class_and_original_link(self):
        md = "# t\n\n## 1. 图\n\n![kind:topomap](figures/topomap.png)\n\n### 图 1 | topomap\n"
        html = render_html("t", md, {})
        self.assertIn('class="figure-topomap"', html)
        self.assertIn('href="figures/topomap.png"', html)
        self.assertIn('class="figure-link"', html)
        css = Path("biosig/report_assets/report.css").read_text(encoding="utf-8")
        self.assertIn("figure.figure-topomap {max-width:320px}", css)
        self.assertIn("figure.figure-electrodes {max-width:600px}", css)
        mobile = css.split("@media screen and (max-width:560px)", 1)[1].split("@media print", 1)[0]
        self.assertNotIn("max-width:100%", mobile)
        electrodes = render_html("t", "# t\n\n## 1. 图\n\n![kind:electrodes](figures/electrodes.png)\n\n### 图 1 | electrodes\n", {})
        self.assertIn('class="figure-electrodes"', electrodes)


if __name__ == "__main__":
    unittest.main()
