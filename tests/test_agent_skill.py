"""Project discovery metadata and black-box checks for both agent hosts."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
import unittest

import yaml

from examples.eeg_optional_paired_demo import _write_record
from tests._temp import ROOT, workspace_temp_dir


SKILL = ROOT / ".agents/skills/biosignal-analysis"
SCRIPT = Path("scripts/biosignal.py")


class AgentSkillTests(unittest.TestCase):
    def setUp(self):
        self.cwd = Path(self.enterContext(workspace_temp_dir("技能 测试-"))).resolve()
        self.env = dict(os.environ, BIOSIG_RULES_DIR=str(self.cwd / "rules"),
                        BIOSIG_SEEDS_DIR=str(self.cwd / "seeds"),
                        MPLCONFIGDIR=str(self.cwd / "mpl"), MPLBACKEND="Agg",
                        PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def cli(self, *args, expected=0, skill=SKILL):
        proc = subprocess.run(
            [sys.executable, "-B", skill / SCRIPT, *args], cwd=self.cwd, env=self.env,
            capture_output=True, encoding="utf-8", timeout=120,
        )
        self.assertEqual(proc.returncode, expected, proc.stderr[-1200:] + proc.stdout[:500])
        return proc.stdout

    def test_discovery_and_relative_files(self):
        start, header, body = (SKILL / "SKILL.md").read_text(encoding="utf-8").split("---", 2)
        self.assertFalse(start)
        meta = yaml.safe_load(header)
        self.assertEqual(meta["name"], SKILL.name)
        self.assertTrue(meta["description"])
        ui = yaml.safe_load((SKILL / "agents/openai.yaml").read_text(encoding="utf-8"))
        self.assertIn("$" + SKILL.name, ui["interface"]["default_prompt"])
        for target in (SCRIPT, Path("references/operations.md")):
            self.assertIn(f"]({target.as_posix()})", body)
            self.assertTrue((SKILL / target).is_file())

    def test_checkout_from_another_directory(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(self.cli("--version").strip(), "biosig " + project["project"]["version"])
        routes = json.loads(self.cli("catalog", "--routes"))
        self.assertIn("tf.welch", {item["name"] for item in routes})

    @unittest.skipUnless(find_spec("pandas") and find_spec("openpyxl"), "optional stats dependencies")
    def test_stats_catalog(self):
        methods = json.loads(self.cli("stats", "catalog"))
        self.assertTrue(methods)
        self.assertIn("missing_dependencies", next(iter(methods.values())))

    def test_copied_skill_uses_installed_package(self):
        # Simulate another project with an unrelated biosig module and an installed CLI.
        copied = self.cwd / ".agents/skills" / SKILL.name
        shutil.copytree(SKILL, copied)
        (self.cwd / "pyproject.toml").write_text('[project]\nname="other"\n', encoding="utf-8")
        (self.cwd / "biosig").mkdir()
        (self.cwd / "biosig/__init__.py").touch()
        (self.cwd / "biosig/cli.py").write_text("raise AssertionError\n", encoding="utf-8")
        lib = self.cwd / "site-packages"
        (lib / "biosig").mkdir(parents=True)
        (lib / "biosig/__init__.py").touch()
        (lib / "biosig/cli.py").write_text(
            "import sys\ndef main():\n    print(sys.argv[1])\n    return 2\n", encoding="utf-8")
        self.env["PYTHONPATH"] = str(lib)
        self.assertEqual(self.cli("含 空格", skill=copied, expected=2).strip(), "含 空格")

    def test_eeg_preview_and_confirmation(self):
        source = self.cwd / "脑电 01.npz"
        _write_record(source, "s01", "background", 921)
        decision = json.loads(self.cli("identify", "--file", source.name, "--json"))["streams"][0]
        self.assertEqual(decision["primary"], "EEG")
        request = self.cwd / "请求 01.json"
        request.write_text(json.dumps({
            "request_id": "agent_test", "goal": "分析这份脑电",
            "signals": [{"signal_id": "s01", "path": source.name, "modality_hint": "EEG"}],
        }, ensure_ascii=False), encoding="utf-8")
        args = ["--request", request.name, "--json"]
        plan = json.loads(self.cli("plan", *args))
        self.assertEqual(plan["identification"]["streams"][0]["primary"], "EEG")
        self.assertFalse(plan["metadata"]["effects"]["needs_review"])
        preview = plan["metadata"]["analysis_preview"]
        self.assertTrue(preview["requires_confirmation"])
        out = self.cwd / "结果 01"
        run = ["run", *args, "--out", out.name, "--require-complete"]
        pending = json.loads(self.cli(*run, expected=2))
        self.assertEqual(pending["status"], "needs_confirmation")
        self.assertFalse(out.exists())
        result = json.loads(self.cli(*run, "--confirm-plan", preview["confirmation_token"]))
        self.assertEqual(result["delivery_status"], "complete")
        self.assertEqual((self.cwd / result["workdir"]).resolve(), out)
        for name in ("report.html", "manifest.json", "results.json"):
            self.assertTrue((out / name).is_file(), name)
