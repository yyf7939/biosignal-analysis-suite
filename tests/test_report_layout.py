from __future__ import annotations

import unittest
from pathlib import Path

from biosig.report_layout import render_html

MD = """# 测试报告

## 1. 方法与流程

![kind:flow](figures/fig1_framework.png)

### 图 1 | 实际执行流程

[查看 SVG / 原图（图 1）](figures/fig1_framework.svg)
"""

FLOW = (
    "EEG · 14 通道 · 128 Hz · 0 事件",
    [
        ("", [("EEG", ""), ("质量检查", ""), ("带通滤波", "0.5–45 Hz")]),
        ("EMG", [("EMG", ""), ("质量检查", "x < y"), ("Welch谱", "窗长 1024 点")]),
    ],
)


class FlowMobileLayoutTests(unittest.TestCase):
    def test_flow_mobile_rendered_from_raw_spec(self):
        html = render_html("测试报告", MD, flow_spec=FLOW)
        self.assertIn('class="figure-link flow-mobile"', html)
        self.assertIn('class="figure-link figure-desktop"', html)
        self.assertIn('href="figures/fig1_framework.png"', html)
        self.assertIn("EEG · 14 通道 · 128 Hz · 0 事件", html)
        self.assertIn("EMG", html)
        self.assertIn("质量检查", html)
        self.assertIn("0.5–45 Hz", html)
        self.assertIn("窗长 1024 点", html)
        self.assertIn("flow-node-number", html)
        self.assertIn("flow-node last", html)
        self.assertIn('aria-label="实际执行流程"', html)

    def test_no_flow_spec_keeps_old_output(self):
        html = render_html("测试报告", MD)
        self.assertNotIn("flow-mobile", html.split("<body", 1)[1])
        self.assertIn('<img src="figures/fig1_framework.png"', html)

    def test_non_flow_figure_is_not_converted(self):
        md = MD.replace("kind:flow", "kind:psd")
        html = render_html("测试报告", md, flow_spec=FLOW)
        self.assertNotIn("flow-mobile", html.split("<body", 1)[1])
        self.assertNotIn("figure-flow", html.split("<body", 1)[1])

    def test_dynamic_text_is_escaped(self):
        flow = ("<script>alert(1)</script>", [("", [("质量<检查>", "a&b"), ("末节点", "<x>")])])
        html = render_html("测试报告", MD, flow_spec=flow)
        mobile = html.split('class="figure-link flow-mobile"', 1)[1]
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", mobile)
        self.assertIn("质量&lt;检查&gt;", mobile)
        self.assertIn("a&amp;b", mobile)
        self.assertNotIn("<script>alert(1)</script>", mobile)
        self.assertNotIn("<x>", mobile)

    def test_css_breakpoints_and_touch_link(self):
        css = Path("biosig/report_assets/report.css").read_text(encoding="utf-8")
        self.assertIn("@media screen and (max-width:760px)", css)
        self.assertIn("grid-template-columns:repeat(3,minmax(0,1fr))", css)
        self.assertIn("@media screen and (max-width:480px)", css)
        self.assertIn("grid-template-columns:repeat(2,minmax(0,1fr))", css)
        self.assertIn("font-size:11px", css)
        self.assertIn("figure.figure-flow .figure-desktop {display:none}", css)
        self.assertIn("flow-node.last .flow-node-number {background:var(--amber)}", css)
        self.assertIn("figure.figure-flow .flow-mobile {display:none !important}", css)

    def test_mobile_anchor_wraps_all_nodes(self):
        html = render_html("测试报告", MD, flow_spec=FLOW)
        mobile = html.split('class="figure-link flow-mobile"', 1)[1].split("</a>", 1)[0]
        self.assertEqual(mobile.count("flow-mobile-grid"), 2)
        self.assertEqual(mobile.count('class="flow-node-number">1</span>'), 2)
        self.assertIn("EEG", mobile)
        self.assertIn("Welch谱", mobile)


if __name__ == "__main__":
    unittest.main()
