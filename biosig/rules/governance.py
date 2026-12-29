"""Rule lifecycle service: propose -> validate -> evaluate -> approve -> activate.

Every transition is audited.  Activation is a compare-and-swap on
``active.json``; a stale writer fails instead of overwriting a newer ruleset.
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..contracts import new_id, utc_now
from ..registry import CapabilityRegistry
from .engine import RuleEffectSet, RuleEngine, SelectionContext
from .models import (
    PROTECTED_CAPABILITIES,
    RuleProposal,
    RuleRecord,
    RuleValidationError,
    validate_rule,
)
from .store import RuleStore, RuleStoreError, RulesetSnapshot


class RuleService:
    def __init__(
        self,
        store: RuleStore,
        registry: CapabilityRegistry,
        intent_ids: Iterable[str] | None = None,
        allow_auto_activation: bool = False,
    ) -> None:
        self.store = store
        self.registry = registry
        self.intent_ids = set(intent_ids or [])
        self.allow_auto_activation = allow_auto_activation

    # -------------------------------------------------------------- propose
    def propose(
        self,
        rule_payload: Mapping[str, Any],
        proposer: str,
        rationale: str,
        evidence: Mapping[str, Any] | None = None,
    ) -> RuleProposal:
        payload = dict(rule_payload)
        payload.setdefault("status", "draft")
        payload.setdefault("version", "1")
        payload.setdefault("provenance", {})
        payload["provenance"] = {
            **dict(payload["provenance"]),
            "proposed_by": proposer,
            "proposed_at": utc_now(),
        }
        rule = RuleRecord.from_dict(payload)
        proposal = RuleProposal(
            proposal_id=new_id("prop"),
            rule=rule,
            proposed_by=proposer,
            rationale=rationale,
            evidence=dict(evidence or {}),
        )
        self.store.save_proposal(proposal)
        self.store.append_audit(
            "rule.propose",
            {"proposal_id": proposal.proposal_id, "rule_id": rule.rule_id, "proposed_by": proposer},
        )
        return proposal

    # ------------------------------------------------------------- validate
    def validate(self, proposal_id: str) -> RuleProposal:
        proposal = self.store.load_proposal(proposal_id)
        errors = list(validate_rule(proposal.rule))
        rule = proposal.rule
        if rule.scope.modalities and any(m not in {"EEG", "EMG", "ECG", "FNIRS", "UNKNOWN"} for m in rule.scope.modalities):
            errors.append(f"unknown modality in scope: {rule.scope.modalities}")
        for effect in rule.then:
            cap = effect.get("capability")
            if cap and not self.registry.has(cap):
                errors.append(f"unknown capability: {cap}")
            if effect.get("effect") == "route_hint" and self.intent_ids:
                if effect.get("intent") not in self.intent_ids:
                    errors.append(f"unknown route_hint intent: {effect.get('intent')}")
        active = self.store.load_active()
        for existing in active.rules:
            if existing.rule_id == rule.rule_id and not rule.supersedes:
                errors.append(
                    f"rule_id already exists in active ruleset ({existing.rule_id}); "
                    "set supersedes to replace it"
                )
        if rule.supersedes:
            if rule.supersedes not in {r.rule_id for r in active.rules}:
                errors.append(f"supersedes target not found: {rule.supersedes}")
            if rule.supersedes != rule.rule_id:
                errors.append("supersedes must name the same rule_id for an in-place revision")
        if errors:
            proposal.status = "rejected"
            proposal.evaluation = {"validation_errors": errors}
            self.store.save_proposal(proposal)
            self.store.append_audit(
                "rule.validate_failed",
                {"proposal_id": proposal_id, "rule_id": rule.rule_id, "errors": errors},
            )
            raise RuleValidationError("; ".join(errors))
        proposal.status = "validated"
        proposal.evaluation = {"validation_errors": []}
        self.store.save_proposal(proposal)
        self.store.append_audit(
            "rule.validate",
            {"proposal_id": proposal_id, "rule_id": rule.rule_id, "status": "validated"},
        )
        return proposal

    # ------------------------------------------------------------- evaluate
    def evaluate(
        self,
        proposal_id: str,
        cases_path: str | Path | None = None,
    ) -> RuleProposal:
        proposal = self.store.load_proposal(proposal_id)
        if proposal.status not in {"validated", "evaluated"}:
            raise RuleValidationError("proposal must be validated before evaluation")
        cases = load_cases(cases_path or self.store.root / "benchmarks" / "cases.json")
        active = self.store.load_active()
        candidate_rule = dataclasses.replace(
            proposal.rule,
            status="active",
            version="candidate",
            checksum="",
        )
        candidate_rules = [r for r in active.rules if r.rule_id != candidate_rule.rule_id]
        candidate_rules.append(candidate_rule)
        candidate = RulesetSnapshot(
            version="candidate",
            hash="candidate",
            rules=candidate_rules,
            activation={"stage": "active", "percent": 100, "salt": "biosig"},
            manifest={},
            path=active.path,
        )
        active_engine = RuleEngine(active, self.store)
        candidate_engine = RuleEngine(candidate, self.store)
        details = []
        matches = 0
        baseline_matches = 0
        safety_violations = 0
        unexpected = 0
        for case in cases:
            context = SelectionContext(**case["context"])
            before = active_engine.evaluate(context)
            after = candidate_engine.evaluate(context)
            expected = case.get("expected", [])
            hit = all(effect_present(after, item) for item in expected)
            baseline_hit = all(effect_present(before, item) for item in expected)
            matches += int(hit)
            baseline_matches += int(baseline_hit)
            unexpected += sum(
                1
                for effect in flatten_effects(after)
                if effect not in flatten_effects(before)
                and not any(effect_matches(effect, item) for item in expected)
            )
            if any(
                effect.get("effect") in {"forbid_step", "avoid_capability"}
                and effect.get("capability") in PROTECTED_CAPABILITIES
                for effect in flatten_effects(after)
            ):
                safety_violations += 1
            details.append(
                {
                    "case_id": case.get("case_id", "?"),
                    "expected": expected,
                    "hit": hit,
                    "baseline_hit": baseline_hit,
                    "new_effects": [
                        effect
                        for effect in flatten_effects(after)
                        if effect not in flatten_effects(before)
                    ],
                    "conflicts": after.conflicts,
                }
            )
        total = max(1, len(cases))
        accuracy = matches / total
        baseline_accuracy = baseline_matches / total
        passed = safety_violations == 0 and accuracy >= baseline_accuracy and accuracy >= 0.8
        proposal.evaluation = {
            "cases": len(cases),
            "routing_accuracy": round(accuracy, 4),
            "baseline_accuracy": round(baseline_accuracy, 4),
            "unexpected_effects": unexpected,
            "safety_violations": safety_violations,
            "passed": passed,
            "details": details,
            "evaluated_at": utc_now(),
        }
        proposal.status = "evaluated" if passed else "rejected"
        self.store.save_proposal(proposal)
        self.store.append_audit(
            "rule.evaluate",
            {
                "proposal_id": proposal_id,
                "rule_id": proposal.rule.rule_id,
                "passed": passed,
                "accuracy": accuracy,
                "baseline": baseline_accuracy,
                "safety_violations": safety_violations,
            },
        )
        return proposal

    # --------------------------------------------------------------- approve
    def approve(self, proposal_id: str, approver: str, note: str = "") -> RuleProposal:
        proposal = self.store.load_proposal(proposal_id)
        if proposal.status != "evaluated":
            raise RuleValidationError("proposal must pass evaluation before approval")
        if not proposal.evaluation.get("passed"):
            raise RuleValidationError("proposal evaluation did not pass")
        proposal.approvals.append({"approver": approver, "at": utc_now(), "note": note})
        required = 2 if proposal.rule.risk == "high" else 1
        if len({a["approver"] for a in proposal.approvals}) >= required:
            proposal.status = "approved"
        self.store.save_proposal(proposal)
        self.store.append_audit(
            "rule.approve",
            {
                "proposal_id": proposal_id,
                "approver": approver,
                "approvals": len(proposal.approvals),
                "status": proposal.status,
            },
        )
        return proposal

    # -------------------------------------------------------------- activate
    def activate(
        self,
        proposal_id: str,
        approver: str,
        stage: str = "shadow",
        percent: int | None = None,
        note: str = "",
        expected_current: str | None = None,
    ) -> RulesetSnapshot:
        proposal = self.store.load_proposal(proposal_id)
        auto = (
            self.allow_auto_activation
            and proposal.rule.risk == "low"
            and proposal.evaluation.get("passed")
        )
        if proposal.status != "approved" and not auto:
            raise RuleValidationError("proposal must be approved (or eligible for low-risk auto-activation)")
        active = self.store.load_active()
        version = self.store.next_version()
        rule = dataclasses.replace(
            proposal.rule,
            status="active",
            version=version,
            checksum="",
            provenance={
                **proposal.rule.provenance,
                "proposal_id": proposal.proposal_id,
                "approved_by": approver,
                "approved_at": utc_now(),
            },
        )
        candidate = self.store.add_rules_as_version(
            [rule],
            base_version=active.version,
            author=approver,
            note=note or f"activate {proposal.proposal_id}",
            activate=False,
        )
        snapshot = self.store.activate_version(
            candidate.version,
            stage=stage,
            approved_by=approver,
            note=note or f"activate {proposal.proposal_id}",
            percent=percent,
            expected_current=expected_current or active.version,
        )
        proposal.status = "active"
        proposal.evaluation["activated_version"] = snapshot.version
        self.store.save_proposal(proposal)
        self.store.append_audit(
            "rule.activate",
            {
                "proposal_id": proposal_id,
                "rule_id": rule.rule_id,
                "ruleset_version": snapshot.version,
                "stage": stage,
                "percent": snapshot.activation.get("percent"),
                "approver": approver,
                "auto": auto,
            },
        )
        return snapshot

    # -------------------------------------------------------------- rollback
    def rollback(
        self, to_version: str, approver: str, note: str, expected_current: str | None = None
    ) -> RulesetSnapshot:
        snapshot = self.store.rollback(
            to_version, approved_by=approver, note=note, expected_current=expected_current
        )
        self.store.append_audit(
            "rule.rollback",
            {"to_version": to_version, "approver": approver, "note": note},
        )
        return snapshot

    # ---------------------------------------------------------------- status
    def promote(
        self, stage: str, approver: str, note: str = "", percent: int | None = None
    ) -> RulesetSnapshot:
        snapshot = self.store.promote(stage, approved_by=approver, note=note, percent=percent)
        self.store.append_audit(
            "rule.promote",
            {"stage": stage, "version": snapshot.version, "approver": approver},
        )
        return snapshot

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        active = self.store.load_active()
        result = []
        for rule in active.rules:
            if status and rule.status != status:
                continue
            result.append(rule.to_dict())
        return result

    def diff(self, version_a: str, version_b: str) -> dict[str, Any]:
        return self.store.diff(version_a, version_b)


def effect_present(effects: RuleEffectSet, expected: Mapping[str, Any]) -> bool:
    return any(effect_matches(effect, expected) for effect in flatten_effects(effects))


def effect_matches(effect: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    kind = expected.get("effect")
    if effect.get("effect") != kind:
        return False
    for key, value in expected.items():
        if key == "effect":
            continue
        if key == "params" and isinstance(value, Mapping):
            actual = effect.get("params", {})
            if not all(actual.get(k) == v for k, v in value.items()):
                return False
        elif effect.get(key) != value:
            return False
    return True


def flatten_effects(effects: RuleEffectSet) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for stage, caps in effects.prefer.items():
        flat.extend({"effect": "prefer_capability", "capability": cap, "stage": stage} for cap in caps)
    flat.extend({"effect": "avoid_capability", "capability": cap} for cap in effects.avoid)
    flat.extend({"effect": "require_step", **item} for item in effects.require)
    flat.extend({"effect": "forbid_step", "capability": cap} for cap in effects.forbid)
    for target, params in effects.params.items():
        for key, value in params.items():
            flat.append({"effect": "set_param", "target": target, "params": {key: value}})
    flat.extend({"effect": "route_hint", "intent": intent} for intent in effects.route_hints)
    flat.extend({"effect": "add_qc_check", "check": check} for check in effects.qc_checks)
    flat.extend(
        {"effect": "set_threshold", "name": name, "value": value}
        for name, value in effects.thresholds.items()
    )
    flat.extend({"effect": "note", "text": note} for note in effects.notes)
    return flat


def load_cases(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("cases", [])
    return list(payload)