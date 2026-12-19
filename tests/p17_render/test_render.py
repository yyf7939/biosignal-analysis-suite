"""Independent re-render: happy path, refusals, provenance, and CLI."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from PIL import Image

from biosig.cli import main as cli_main
from biosig.render import RenderRefused, render_run


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _png(path: Path, size: tuple[int, int] = (1000, 500)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "white").save(path)


def _svg(path: Path, label: str = "synthetic") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">'
        f"<text x=\"5\" y=\"20\">{label}</text></svg>",
        encoding="utf-8",
    )


def _manifest(flow_steps: list[dict]) -> dict:
    return {
        "run_id": "run_synth",
        "status": "success",
        "delivery_status": "complete",
        "delivery_reasons": [],
        "request": {
            "request_id": "synth_request",
            "goal": "EEG 合成测试报告",
            "signals": [
                {
                    "signal_id": "s1",
                    "path": "raw/does-not-need-to-exist.npz",
                    "modality_hint": "EEG",
                }
            ],
        },
        "plan": {
            "plan_id": "plan_synth",
            "request_id": "synth_request",
            "steps": flow_steps,
            "outputs": {"report": "s1_report_03.report"},
        },
        "steps": [
            {
                "step_id": step["step_id"],
                "capability": step["capability"],
                "status": "success",
            }
            for step in flow_steps
        ],
        "artifacts": {
            "s1_qc_01.report": {
                "kind": "QualityReport",
                "summary": {
                    "signal_id": "s1",
                    "modality": "EEG",
                    "metrics": {},
                    "metadata": {
                        "n_channels": 2,
                        "sfreq": 100.0,
                        "units": "uV",
                        "n_events": 0,
                    },
                },
                "path": "artifacts/s1_qc_01.report.json",
            }
        },
    }


def _markdown(*, aami: bool) -> str:
    lines = [
        "# 合成报告",
        "",
        "- 运行 ID：`run_synth`",
        "- 目标：EEG 合成测试",
        "",
        "## 1. 数据与质量",
        "",
        "### 表 | 数据与质量",
        "",
        "| 信号 | 模态 | 通道数 | 采样率(Hz) | 单位 | 时长(s) | 事件数 | 质量标记 |",
        "|---|---|---|---|---|---|---|---|",
        "| s1 | EEG | 2 | 100 | uV | 10.0 | 0 | 无 |",
        "",
        "## 2. 方法与流程",
        "",
        "![kind:flow](figures/fig1_framework.png)",
        "",
        "### 图 1 | 研究流程与分析方法",
        "",
        "[查看 SVG / 原图（图 1）](figures/fig1_framework.svg)",
        "",
        "输入为 EEG，2 通道，100 Hz，0 个事件。",
        "",
    ]
    if aami:
        lines += [
            "## 3. 规范与合规",
            "",
            "**AAMI 评价提示**：请求未提供逐搏参考标注，未计算 AAMI 指标。",
            "",
        ]
    lines += [
        "## 4. 图表",
        "",
        "![kind:psd](figures/fig2_psd.png)",
        "",
        "### 图 2 | 功率谱",
        "",
        "[查看 SVG / 原图（图 2）](figures/fig2_psd.svg)",
        "",
    ]
    return "\n".join(lines)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Path(__file__).resolve().parent / f".tmp-render-{uuid4().hex}"
        cls.base.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.base, ignore_errors=True)

    def _source(self, name: str = "source", *, aami: bool = True, old_html: bool = False) -> Path:
        source = self.base / name
        source.mkdir()
        flow_steps = [
            {
                "step_id": "s1_qc_01",
                "capability": "qc.signal_quality",
                "inputs": {"signal": "source:s1"},
                "params": {"line_freq": 50.0},
            },
            {
                "step_id": "s1_tf_02",
                "capability": "tf.welch",
                "inputs": {"signal": "s1_qc_01.signal"},
                "params": {"nperseg": 256},
            },
            {
                "step_id": "s1_report_03",
                "capability": "report.export",
                "inputs": {"bundle": "s1_tf_02.spectral"},
                "params": {},
            },
        ]
        manifest = _manifest(flow_steps)
        results = {
            "run_id": "run_synth",
            "status": "success",
            "delivery_status": "complete",
            "delivery_reasons": [],
            "outputs": manifest["plan"]["outputs"],
        }
        (source / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (source / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        markdown = _markdown(aami=aami)
        (source / "report.md").write_text(markdown, encoding="utf-8")
        if old_html:
            (source / "report.html").write_text("<html>OLD REPORT</html>", encoding="utf-8")
        _png(source / "figures" / "fig1_framework.png")
        _svg(source / "figures" / "fig1_framework.svg", "old flow")
        _png(source / "figures" / "fig2_psd.png")
        _svg(source / "figures" / "fig2_psd.svg", "PSD")
        index = {
            "run_id": "run_synth",
            "policy_version": "1.0",
            "figures": [
                {
                    "kind": "fig1_framework",
                    "caption": "实际执行流程",
                    "png": "figures/fig1_framework.png",
                    "svg": "figures/fig1_framework.svg",
                    "size_px": [1000, 500],
                    "sha256": _sha(source / "figures" / "fig1_framework.png"),
                    "signal_ids": ["s1"],
                    "source_steps": ["s1_qc_01", "s1_tf_02"],
                },
                {
                    "kind": "psd",
                    "caption": "功率谱",
                    "png": "figures/fig2_psd.png",
                    "svg": "figures/fig2_psd.svg",
                    "size_px": [1000, 500],
                    "sha256": _sha(source / "figures" / "fig2_psd.png"),
                    "signal_ids": [],
                    "source_steps": ["s1_tf_02"],
                },
            ],
            "omissions": [],
        }
        (source / "figure_index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return source

    def _snapshot(self, root: Path) -> dict[str, str]:
        return {
            path.relative_to(root).as_posix(): _sha(path)
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }

    def _out(self, name: str) -> Path:
        return self.base / "output" / name

    def test_renders_isolated_self_contained_report(self):
        source = self._source("happy", old_html=True)
        self.assertFalse((source / "raw" / "does-not-need-to-exist.npz").exists())
        before = self._snapshot(source)
        out = self._out("happy")
        result = render_run(source, out)

        self.assertEqual(self._snapshot(source), before)
        self.assertTrue(result.flow_sha256)
        for name in ("report.md", "report.html", "figure_index.json", "render_info.json"):
            self.assertTrue((out / name).is_file(), name)
        for name in ("fig1_framework.png", "fig1_framework.svg", "fig2_psd.png", "fig2_psd.svg"):
            self.assertTrue((out / "figures" / name).is_file(), name)

        index = json.loads((out / "figure_index.json").read_text(encoding="utf-8"))
        self.assertEqual(
            [item["kind"] for item in index["figures"]],
            ["fig1_framework", "psd"],
        )
        flow = index["figures"][0]
        self.assertEqual(flow["kind"], "fig1_framework")
        self.assertEqual(flow["sha256"], _sha(out / "figures" / "fig1_framework.png"))
        self.assertEqual(flow["sha256"], result.flow_sha256)
        self.assertNotEqual(flow["sha256"], before["figures/fig1_framework.png"])
        self.assertEqual(index["render"]["source_flow_sha256"], before["figures/fig1_framework.png"])
        self.assertTrue(index["render"]["flow_changed"])

        info = json.loads((out / "render_info.json").read_text(encoding="utf-8"))
        self.assertTrue(info["input_unchanged"])
        self.assertEqual(info["flow"]["sha256"], result.flow_sha256)
        self.assertEqual(info["chapters"], result.chapters)

        html = (out / "report.html").read_text(encoding="utf-8")
        self.assertIn("flow-mobile", html)
        for number in "1234":
            self.assertIn(f'id="chapter-{number}"', html)
        self.assertIn("AAMI 评价提示", html)
        self.assertNotIn("OLD REPORT", html)

        markdown = (out / "report.md").read_text(encoding="utf-8")
        self.assertIn("## 1. 数据与质量", markdown)
        self.assertIn("## 4. 图表", markdown)
        self.assertIn("AAMI 评价提示", markdown)

    def test_chapter_numbers_and_flow_provenance_are_preserved(self):
        source = self._source("provenance")
        index = json.loads((source / "figure_index.json").read_text(encoding="utf-8"))
        psd_before = next(item for item in index["figures"] if item["kind"] == "psd")
        out = self._out("provenance")
        render_run(source, out)
        result_md = (out / "report.md").read_text(encoding="utf-8")
        source_md = (source / "report.md").read_text(encoding="utf-8")
        headings = lambda text: [line for line in text.splitlines() if line.startswith("## ")]
        self.assertEqual(headings(result_md), headings(source_md))
        rebuilt = json.loads((out / "figure_index.json").read_text(encoding="utf-8"))
        psd_after = next(item for item in rebuilt["figures"] if item["kind"] == "psd")
        self.assertEqual(psd_after["source_steps"], psd_before["source_steps"])
        self.assertEqual(psd_after["sha256"], psd_before["sha256"])
        flow = rebuilt["figures"][0]
        self.assertEqual(flow["source_steps"], ["s1_qc_01", "s1_tf_02"])
        self.assertEqual(flow["signal_ids"], ["s1"])

    def test_aami_visibility_is_preserved_in_both_directions(self):
        with_aami = self._source("with_aami", aami=True)
        without_aami = self._source("without_aami", aami=False)
        out_with = self._out("with_aami")
        out_without = self._out("without_aami")
        render_run(with_aami, out_with)
        render_run(without_aami, out_without)
        self.assertIn("AAMI 评价提示", (out_with / "report.md").read_text(encoding="utf-8"))
        self.assertNotIn("AAMI", (out_without / "report.md").read_text(encoding="utf-8"))
        self.assertNotIn("AAMI", (out_without / "report.html").read_text(encoding="utf-8"))

    def test_paired_status_is_in_flow_and_machine_artifact(self):
        source = self._source("paired")
        paired = {
            "status": "complete",
            "valid_pairs": 2,
            "expected_subjects": 2,
            "unit": "uV^2",
            "unit_status": "ok",
            "group_status": "ok",
            "bands": [],
            "pairs": [],
            "group": {},
        }
        (source / "paired_spectral.json").write_text(
            json.dumps(paired, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        out = self._out("paired")
        render_run(source, out)
        self.assertTrue((out / "paired_spectral.json").is_file())
        html = (out / "report.html").read_text(encoding="utf-8")
        self.assertIn("配对汇总", html)
        self.assertIn("flow-mobile", html)

    def test_refuses_missing_required_artifacts(self):
        for name in ("manifest.json", "results.json", "report.md", "figure_index.json"):
            with self.subTest(name=name):
                source = self._source(f"missing_{name.replace('.', '_')}")
                (source / name).unlink()
                out = self._out(f"missing_{name.replace('.', '_')}")
                with self.assertRaises(RenderRefused):
                    render_run(source, out)
                self.assertFalse(out.exists())

    def test_refuses_missing_figure_asset(self):
        source = self._source("missing_figure")
        (source / "figures" / "fig2_psd.png").unlink()
        out = self._out("missing_figure")
        with self.assertRaises(RenderRefused):
            render_run(source, out)
        self.assertFalse(out.exists())

    def test_refuses_path_traversal_in_markdown_and_index(self):
        source = self._source("traversal_md")
        markdown = (source / "report.md").read_text(encoding="utf-8")
        (source / "report.md").write_text(
            markdown.replace("figures/fig2_psd.png", "../escape.png"), encoding="utf-8"
        )
        with self.assertRaises(RenderRefused):
            render_run(source, self._out("traversal_md"))

        source = self._source("traversal_index")
        index = json.loads((source / "figure_index.json").read_text(encoding="utf-8"))
        index["figures"][1]["png"] = "../escape.png"
        (source / "figure_index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with self.assertRaises(RenderRefused):
            render_run(source, self._out("traversal_index"))

    def test_refuses_overlap_existing_output_and_parent_traversal(self):
        source = self._source("overlap")
        with self.assertRaises(RenderRefused):
            render_run(source, source)
        with self.assertRaises(RenderRefused):
            render_run(source, source / "nested")
        with self.assertRaises(RenderRefused):
            render_run(source, self.base)
        with self.assertRaises(RenderRefused):
            render_run(source, self.base / "nested" / ".." / "escaped")
        existing = self._out("existing")
        existing.mkdir(parents=True)
        sentinel = existing / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(RenderRefused):
            render_run(source, existing)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        with self.assertRaises(RenderRefused):
            render_run(str(source) + r"\..\overlap", self._out("traversal_parent"))

    def test_failure_after_staging_leaves_no_partial_output(self):
        source = self._source("partial")
        before = self._snapshot(source)
        out = self._out("partial")
        with patch("biosig.render.render_html", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                render_run(source, out)
        self.assertFalse(out.exists())
        self.assertEqual(list(out.parent.glob(f".{out.name}.partial-*")), [])
        self.assertEqual(self._snapshot(source), before)

    def test_cli_render_and_refusals(self):
        source = self._source("cli")
        out = self._out("cli")
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli_main(["render", "--run", str(source), "--out", str(out), "--json"])
        self.assertEqual(code, 0, stderr.getvalue())
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["renderer"], "biosig.render")
        self.assertTrue(payload["input_unchanged"])

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli_main(["render", "--run", str(source), "--out", str(out), "--json"])
        self.assertEqual(code, 2)
        self.assertIn("already exists", stderr.getvalue())

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli_main(
                ["render", "--run", str(source / "absent"), "--out", str(self._out("absent"))]
            )
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
