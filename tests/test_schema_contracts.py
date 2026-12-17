"""Schema contracts for requests, plans, rules, capabilities, and run manifests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from biosig.contracts import (
    AnalysisPlan,
    AnalysisRequest,
    IdentificationResult,
    IntentResolution,
    RunManifest,
    SignalRecord,
    StepRecord,
    StepSpec,
    utc_now,
)
from biosig.registry import get_registry
from biosig.rules.store import packaged_rules_dir

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _schema(name: str) -> dict:
    return _load_json(SCHEMAS / name)


class SchemaContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = {
            path.name: _load_json(path) for path in SCHEMAS.glob("*.schema.json")
        }
        cls.validators = {
            name: Draft202012Validator(schema) for name, schema in cls.schemas.items()
        }

    def assert_valid(self, instance, schema_name: str, label: str = ""):
        errors = sorted(
            self.validators[schema_name].iter_errors(instance),
            key=lambda error: list(error.path),
        )
        self.assertFalse(
            errors,
            f"{label or schema_name}: "
            + "; ".join(f"{list(error.path)}: {error.message}" for error in errors[:8]),
        )

    def test_all_schemas_are_valid_draft_2020_12(self):
        self.assertEqual(
            set(self.schemas),
            {
                "analysis-plan.schema.json",
                "analysis-request.schema.json",
                "module-manifest.schema.json",
                "rule.schema.json",
                "run-manifest.schema.json",
            },
        )
        for name, schema in self.schemas.items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)

    def test_packaged_schemas_match_canonical_schemas(self):
        packaged = ROOT / "biosig" / "resources" / "schemas"
        for name in self.schemas:
            with self.subTest(schema=name):
                self.assertEqual((packaged / name).read_bytes(), (SCHEMAS / name).read_bytes())

    def test_example_requests_validate(self):
        for relative in (
            "examples/e2e_request.json",
            "skills/biosignal-analysis/assets/request.example.json",
        ):
            with self.subTest(request=relative):
                self.assert_valid(
                    _load_json(ROOT / relative),
                    "analysis-request.schema.json",
                    relative,
                )

    def test_active_and_archived_rules_validate(self):
        for root in (ROOT / "rules" / "versions", packaged_rules_dir() / "versions"):
            for rules_path in sorted(root.glob("*/rules.yaml")):
                payload = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
                for rule in payload.get("rules", []):
                    with self.subTest(rules=str(rules_path), rule=rule.get("rule_id")):
                        self.assert_valid(
                            rule, "rule.schema.json", f"{rules_path.name}:{rule.get('rule_id')}"
                        )

    def test_registered_capability_catalog_validates(self):
        catalog = get_registry().catalog()
        self.assertGreater(len(catalog), 0)
        for spec in catalog:
            with self.subTest(capability=spec.get("name")):
                self.assert_valid(spec, "module-manifest.schema.json", spec.get("name", ""))

    def test_serialized_plan_and_run_manifest_validate(self):
        request = AnalysisRequest(
            request_id="schema_request",
            goal="schema contract",
            signals=[SignalRecord(signal_id="s1", path="input.npz")],
        )
        plan = AnalysisPlan(
            plan_id="schema_plan",
            request_id=request.request_id,
            identification=IdentificationResult(streams=[]),
            intents=IntentResolution(matches=[]),
            steps=[
                StepSpec(
                    step_id="qc_01",
                    capability="qc.signal_quality",
                    inputs={"signal": "source:s1"},
                )
            ],
            outputs={"report": "qc_01.report"},
            ruleset_version="test",
            ruleset_hash="sha256:" + "0" * 64,
        )
        self.assert_valid(plan.to_dict(), "analysis-plan.schema.json", "plan")
        manifest = RunManifest(
            run_id="schema_run",
            request=request,
            plan=plan,
            steps=[
                StepRecord(
                    step_id="qc_01",
                    capability="qc.signal_quality",
                    status="success",
                )
            ],
            artifacts={},
            status="success",
            outputs={"report": "qc_01.report"},
            environment={},
            started_at=utc_now(),
            delivery_status="complete",
            delivery_reasons=[],
            provenance={
                "schema_version": "provenance/1",
                "code": {"source_kind": "unknown"},
                "runtime": {"python": "3.13"},
                "rules": {"version": "test", "hash": "sha256:" + "0" * 64},
                "random_seed": 42,
                "inputs": [],
                "inputs_sha256": "sha256:" + "0" * 64,
                "annotations_sha256": "sha256:" + "0" * 64,
            },
            provenance_sha256="sha256:" + "0" * 64,
        )
        self.assert_valid(manifest.to_dict(), "run-manifest.schema.json", "run manifest")


if __name__ == "__main__":
    unittest.main()
