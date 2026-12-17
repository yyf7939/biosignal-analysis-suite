"""P0.1 packaging tests: bundled resources and writable rule-store bootstrap.

These tests do not require a built wheel.  Set ``BIOSIG_P01_WHEEL`` to a wheel
path to additionally assert the actual archive contents and Excel extra.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import unittest
import uuid
import zipfile
from pathlib import Path
from unittest.mock import patch

from biosig.rules.store import (
    RuleStore,
    RuleStoreError,
    default_rules_root,
    packaged_rules_dir,
)

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "biosig" / "resources"
PACKAGED_RULES = RESOURCES / "rules"
SCHEMAS = RESOURCES / "schemas"
TEST_TMP = ROOT / "runs" / "p01-test-tmp"

RULE_FILES = (
    "active.json",
    "seed_rules.yaml",
    "benchmarks/cases.json",
    "versions/2026.12.14.1/rules.yaml",
    "versions/2026.12.14.1/manifest.json",
    "versions/2026.12.14.2/rules.yaml",
    "versions/2026.12.14.2/manifest.json",
)
SCHEMA_FILES = (
    "analysis-plan.schema.json",
    "analysis-request.schema.json",
    "module-manifest.schema.json",
    "rule.schema.json",
    "run-manifest.schema.json",
)


def _state(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != ".lock"
    }


class PackagedResourceTests(unittest.TestCase):
    def test_versioned_rules_and_schemas_are_present_and_match_source_history(self):
        for relative in RULE_FILES:
            with self.subTest(resource=relative):
                packaged = PACKAGED_RULES / relative
                self.assertTrue(packaged.is_file(), packaged)
                self.assertEqual(
                    packaged.read_bytes(),
                    (ROOT / "rules" / relative).read_bytes(),
                    f"packaged baseline drifted from source rules/{relative}",
                )
        for name in SCHEMA_FILES:
            with self.subTest(schema=name):
                packaged = SCHEMAS / name
                self.assertTrue(packaged.is_file(), packaged)
                self.assertEqual(
                    packaged.read_bytes(),
                    (ROOT / "schemas" / name).read_bytes(),
                    f"packaged schema drifted from schemas/{name}",
                )

    def test_active_pointer_and_version_manifests_are_internally_consistent(self):
        active = json.loads((PACKAGED_RULES / "active.json").read_text(encoding="utf-8"))
        version = active["ruleset_version"]
        version_dir = PACKAGED_RULES / active["path"]
        manifest = json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(version, "2026.12.14.2")
        self.assertEqual(manifest["ruleset_version"], version)
        self.assertEqual(manifest["rules_hash"], active["rules_hash"])
        self.assertEqual(manifest["rule_count"], 10)
        self.assertTrue((PACKAGED_RULES / "versions" / "2026.12.14.1" / "rules.yaml").is_file())

    def test_report_assets_are_available_as_package_files(self):
        assets = ROOT / "biosig" / "report_assets"
        self.assertIn("table-wrap", (assets / "report.css").read_text(encoding="utf-8"))
        self.assertIn("--paper", (assets / "theme.css").read_text(encoding="utf-8"))
        self.assertIn("<svg", (assets / "wave.svg").read_text(encoding="utf-8")[:500])

    def test_source_checkout_keeps_its_historical_rule_store(self):
        if (ROOT / "rules" / "active.json").is_file():
            self.assertEqual(default_rules_root().resolve(), (ROOT / "rules").resolve())


class RuleStoreBootstrapTests(unittest.TestCase):
    def setUp(self):
        TEST_TMP.mkdir(parents=True, exist_ok=True)
        self.base = TEST_TMP / f"case_{uuid.uuid4().hex[:12]}"
        self.base.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.base, ignore_errors=True)

    def test_empty_store_installs_packaged_baseline_idempotently(self):
        root = self.base / "rules"
        first = RuleStore(root=root)
        snapshot = first.load_active()
        self.assertEqual(snapshot.version, "2026.12.14.2")
        self.assertEqual(len(snapshot.rules), 10)
        self.assertTrue(first.bootstrapped_from_package)
        self.assertEqual(first.root_origin, "explicit")
        self.assertEqual(
            {item["ruleset_version"] for item in first.list_versions()},
            {"2026.12.14.1", "2026.12.14.2"},
        )
        self.assertEqual(first.verify_audit(), (True, "ok"))

        before = _state(root)
        second = RuleStore(root=root)
        after = _state(root)
        self.assertFalse(second.bootstrapped_from_package)
        self.assertEqual(second.load_active().version, "2026.12.14.2")
        self.assertEqual(before, after, "second initialization must not rewrite the rule store")
        self.assertEqual(len(second.read_audit()), 1)
        self.assertFalse(list(root.rglob("*.tmp.*")))

    def test_existing_legacy_store_is_used_without_overwrite(self):
        root = self.base / "legacy"
        root.mkdir()
        shutil.copy(PACKAGED_RULES / "seed_rules.yaml", root / "seed_rules.yaml")
        legacy = RuleStore(root=root)
        self.assertFalse(legacy.bootstrapped_from_package)
        self.assertEqual(legacy.load_active().version, "2026.12.14.1")
        active_before = (root / "active.json").read_bytes()
        versions_before = _state(root / "versions")
        (root / "keep.txt").write_text("user data", encoding="utf-8")

        reopened = RuleStore(root=root)
        self.assertEqual(reopened.load_active().version, "2026.12.14.1")
        self.assertEqual((root / "active.json").read_bytes(), active_before)
        self.assertEqual(_state(root / "versions"), versions_before)
        self.assertEqual((root / "keep.txt").read_text(encoding="utf-8"), "user data")
        self.assertFalse((root / "versions" / "2026.12.14.2").exists())

    def test_nonempty_store_without_active_pointer_is_not_clobbered(self):
        root = self.base / "incomplete"
        (root / "versions").mkdir(parents=True)
        sentinel = root / "versions" / "keep.txt"
        sentinel.write_text("do not replace", encoding="utf-8")
        with self.assertRaises(RuleStoreError):
            RuleStore(root=root)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "do not replace")
        self.assertFalse((root / "active.json").exists())

    def test_biosig_rules_dir_still_overrides_the_default(self):
        target = self.base / "override"
        with patch.dict(os.environ, {"BIOSIG_RULES_DIR": str(target)}, clear=False):
            store = RuleStore()
        self.assertEqual(store.root, target.resolve())
        self.assertEqual(store.root_origin, "BIOSIG_RULES_DIR")
        self.assertEqual(store.load_active().version, "2026.12.14.2")


class WheelContentTests(unittest.TestCase):
    def test_built_wheel_contains_resources_and_excel_extra(self):
        wheel = os.environ.get("BIOSIG_P01_WHEEL")
        if not wheel:
            self.skipTest("set BIOSIG_P01_WHEEL to a built wheel path")
        path = Path(wheel)
        self.assertTrue(path.is_file(), path)
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            required = {
                "biosig/resources/__init__.py",
                "biosig/resources/rules/active.json",
                "biosig/resources/rules/seed_rules.yaml",
                "biosig/resources/rules/benchmarks/cases.json",
                "biosig/resources/rules/versions/2026.12.14.1/rules.yaml",
                "biosig/resources/rules/versions/2026.12.14.1/manifest.json",
                "biosig/resources/rules/versions/2026.12.14.2/rules.yaml",
                "biosig/resources/rules/versions/2026.12.14.2/manifest.json",
                "biosig/resources/schemas/analysis-plan.schema.json",
                "biosig/resources/schemas/analysis-request.schema.json",
                "biosig/resources/schemas/module-manifest.schema.json",
                "biosig/resources/schemas/rule.schema.json",
                "biosig/resources/schemas/run-manifest.schema.json",
                "biosig/report_assets/report.css",
                "biosig/report_assets/theme.css",
                "biosig/report_assets/wave.svg",
            }
            self.assertFalse(required - names, f"missing wheel files: {sorted(required - names)}")
            metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
            metadata = archive.read(metadata_name).decode("utf-8")
        self.assertIn("Provides-Extra: excel", metadata)
        excel_requirement = next(
            (line for line in metadata.splitlines() if "openpyxl" in line), ""
        )
        self.assertIn("extra ==", excel_requirement)
        self.assertIn("excel", excel_requirement)


if __name__ == "__main__":
    unittest.main()
