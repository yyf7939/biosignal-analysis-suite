"""Optional acceptance test over the four real saved reports.

The two external reports live outside the repository.  Point
``BIOSIG_RENDER_FIXTURE_ROOT`` at their parent directory to enable this test;
without it the test is skipped explicitly so CI never depends on private
fixtures.  Synthetic coverage lives in ``test_render.py`` and always runs.
"""

from __future__ import annotations

import json
import os
import shutil
import unittest
from pathlib import Path
from uuid import uuid4

from biosig.render import render_run


REPO = Path(__file__).resolve().parents[2]
LAYOUT_ROOT = REPO / "runs" / "layout-review"
FIXTURE_ROOT_ENV = "BIOSIG_RENDER_FIXTURE_ROOT"

# Relative paths from each data root, never absolute private paths in the file.
_LAYOUT_CASES = {"eye": Path("eye"), "hrv": Path("hrv")}
_EXTERNAL_CASES = {"paired36": Path("paired36"), "emg": Path("emg_run")}


def _sources() -> dict[str, Path]:
    sources = {name: LAYOUT_ROOT / relative for name, relative in _LAYOUT_CASES.items()}
    external = os.environ.get(FIXTURE_ROOT_ENV)
    if external:
        root = Path(external).expanduser()
        sources.update({name: root / relative for name, relative in _EXTERNAL_CASES.items()})
    return sources


@unittest.skipUnless(
    os.environ.get(FIXTURE_ROOT_ENV),
    f"{FIXTURE_ROOT_ENV} is not set; external render fixtures are unavailable",
)
class RealReportRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = Path(__file__).resolve().parent / f".tmp-real-{uuid4().hex}"
        cls.base.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.base, ignore_errors=True)

    def test_four_saved_reports_rerender_without_analysis(self):
        sources = _sources()
        missing = [
            name
            for name, source in sources.items()
            if not (source / "manifest.json").is_file()
        ]
        if missing:
            self.skipTest(
                "saved reports unavailable: "
                + ", ".join(missing)
                + f" (check {FIXTURE_ROOT_ENV})"
            )
        for name, source in sources.items():
            with self.subTest(report=name):
                out = self.base / name
                result = render_run(source, out)
                self.assertEqual(result.output, out.resolve())
                self.assertGreaterEqual(result.figures, 2)
                index = json.loads((out / "figure_index.json").read_text(encoding="utf-8"))
                flow = index["figures"][0]
                self.assertEqual(flow["kind"], "fig1_framework")
                self.assertEqual(flow["sha256"], result.flow_sha256)
                info = json.loads((out / "render_info.json").read_text(encoding="utf-8"))
                self.assertTrue(info["input_unchanged"])
                self.assertEqual(info["chapters"], result.chapters)
                html = (out / "report.html").read_text(encoding="utf-8")
                self.assertIn("flow-mobile", html)
                for number in range(1, len(result.chapters) + 1):
                    self.assertIn(f'id="chapter-{number}"', html)
                self.assertEqual(
                    "AAMI" in (out / "report.md").read_text(encoding="utf-8"),
                    info["aami_present"],
                )


if __name__ == "__main__":
    unittest.main()
