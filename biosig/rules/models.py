"""Rule models and the effect allow-list.

A rule is declarative data, never code.  It may influence *selection inputs*
(candidate preferences, parameters, required checks) but it cannot emit an
AnalysisPlan, replace the selector, or disable a hard safety check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from ..contracts import checksum, jsonable, utc_now

RULE_STATUSES = (
    "draft",
    "validated",
    "evaluated",
    "approved",
    "shadow",
    "canary",
    "active",
    "retired",
    "rejected",
    "rolled_back",
)

EVIDENCE_LEVELS = {"A": 4, "B": 3, "C": 2, "D": 1}
RISK_LEVELS = ("low", "medium", "high")

ALLOWED_EFFECTS = {
    "prefer_capability",
    "avoid_capability",
    "set_param",
    "require_step",
    "forbid_step",
    "route_hint",
    "add_qc_check",
    "set_threshold",
    "note",
}

FORBIDDEN_EFFECTS = {
    "replace_pipeline",
    "skip_selector",
    "disable_qc",
    "set_code",
    "direct_plan",
    "override_safety",
    "write_file",
}

# Capabilities that may never be removed by a rule.  This is enforced both at
# rule-validation time and again by the selector.
PROTECTED_CAPABILITIES = {"qc.signal_quality"}


class RuleValidationError(ValueError):
    pass


@dataclass
class RuleScope:
    modalities: list[str] = field(default_factory=list)
    intents: list[str] = field(default_factory=list)
    stages: list[str] = field(default_factory=list)
    dataset_tags: list[str] = field(default_factory=list)

    def matches(self, context: Mapping[str, Any]) -> bool:
        if self.modalities and context.get("modality") not in self.modalities:
            return False
        if self.intents:
            intents = set(context.get("intent_ids", []))
            if not intents.intersection(self.intents):
                return False
        if self.dataset_tags:
            tags = set(context.get("dataset_tags", []))
            if not tags.intersection(self.dataset_tags):
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class RuleRecord:
    rule_id: str
    version: str
    title: str
    description: str
    status: str
    scope: RuleScope
    when: dict[str, Any]
    then: list[dict[str, Any]]
    priority: int = 50
    evidence_level: str = "C"
    evidence: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    supersedes: str | None = None
    effective_from: str | None = None
    expires_at: str | None = None
    risk: str = "low"
    checksum: str = ""
    created_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        self.status = self.status.lower()
        self.evidence_level = self.evidence_level.upper()
        self.risk = self.risk.lower()
        if not self.checksum:
            self.checksum = self.compute_checksum()

    def compute_checksum(self) -> str:
        payload = self.to_dict()
        payload.pop("checksum", None)
        return checksum(payload)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "version": self.version,
            "title": self.title,
            "description": self.description,
            "status": self.status,
            "scope": self.scope.to_dict(),
            "when": jsonable(self.when),
            "then": jsonable(self.then),
            "priority": self.priority,
            "evidence_level": self.evidence_level,
            "evidence": jsonable(self.evidence),
            "provenance": jsonable(self.provenance),
            "supersedes": self.supersedes,
            "effective_from": self.effective_from,
            "expires_at": self.expires_at,
            "risk": self.risk,
            "checksum": self.checksum,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RuleRecord":
        return cls(
            rule_id=payload["rule_id"],
            version=str(payload.get("version", "1")),
            title=payload.get("title", ""),
            description=payload.get("description", ""),
            status=payload.get("status", "draft"),
            scope=RuleScope(**payload.get("scope", {})),
            when=payload.get("when", {}),
            then=list(payload.get("then", [])),
            priority=int(payload.get("priority", 50)),
            evidence_level=payload.get("evidence_level", "C"),
            evidence=payload.get("evidence", {}),
            provenance=payload.get("provenance", {}),
            supersedes=payload.get("supersedes"),
            effective_from=payload.get("effective_from"),
            expires_at=payload.get("expires_at"),
            risk=payload.get("risk", "low"),
            checksum=payload.get("checksum", ""),
            created_at=payload.get("created_at", utc_now()),
        )

    def specificity(self) -> int:
        return count_conditions(self.when)

    def precedence(self) -> tuple[int, int, int, str]:
        return (
            EVIDENCE_LEVELS.get(self.evidence_level, 0),
            self.specificity(),
            self.priority,
            self.created_at,
        )


@dataclass
class RuleProposal:
    proposal_id: str
    rule: RuleRecord
    proposed_by: str
    rationale: str
    evidence: dict[str, Any] = field(default_factory=dict)
    status: str = "draft"
    evaluation: dict[str, Any] = field(default_factory=dict)
    approvals: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "rule": self.rule.to_dict(),
            "proposed_by": self.proposed_by,
            "rationale": self.rationale,
            "evidence": jsonable(self.evidence),
            "status": self.status,
            "evaluation": jsonable(self.evaluation),
            "approvals": jsonable(self.approvals),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RuleProposal":
        return cls(
            proposal_id=payload["proposal_id"],
            rule=RuleRecord.from_dict(payload["rule"]),
            proposed_by=payload.get("proposed_by", "unknown"),
            rationale=payload.get("rationale", ""),
            evidence=payload.get("evidence", {}),
            status=payload.get("status", "draft"),
            evaluation=payload.get("evaluation", {}),
            approvals=payload.get("approvals", []),
            created_at=payload.get("created_at", utc_now()),
            updated_at=payload.get("updated_at", utc_now()),
        )


def count_conditions(condition: Mapping[str, Any] | Any) -> int:
    if not isinstance(condition, Mapping):
        return 1
    total = 0
    for key, value in condition.items():
        if key in {"all", "any"} and isinstance(value, list):
            total += sum(count_conditions(v) for v in value)
        elif key == "not":
            total += count_conditions(value)
        else:
            total += 1
    return total


def validate_rule(rule: RuleRecord) -> list[str]:
    errors: list[str] = []
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9_.-]{2,63}", rule.rule_id):
        errors.append("rule_id must match [A-Z0-9][A-Z0-9_.-]{2,63}")
    if rule.status not in RULE_STATUSES:
        errors.append(f"invalid status: {rule.status}")
    if rule.risk not in RISK_LEVELS:
        errors.append(f"invalid risk: {rule.risk}")
    if rule.evidence_level not in EVIDENCE_LEVELS:
        errors.append(f"invalid evidence_level: {rule.evidence_level}")
    if not rule.scope.modalities:
        errors.append("scope.modalities must not be empty")
    if not rule.when:
        errors.append("when must not be empty")
    if not rule.then:
        errors.append("then must not be empty")
    errors.extend(validate_condition(rule.when))
    for effect in rule.then:
        errors.extend(validate_effect(effect))
    if rule.status not in {"draft", "rejected"} and rule.checksum != rule.compute_checksum():
        errors.append("checksum mismatch; rule was modified outside the rule store")
    return errors


def validate_condition(condition: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    allowed = {
        "all",
        "any",
        "not",
        "modality",
        "intent",
        "goal_contains",
        "sfreq_gte",
        "sfreq_lte",
        "n_channels_gte",
        "n_channels_lte",
        "labels_present",
        "channel_regex",
        "dataset_tag",
    }
    for key, value in condition.items():
        if key in {"all", "any"}:
            if not isinstance(value, list) or not value:
                errors.append(f"'{key}' must be a non-empty list")
            else:
                for item in value:
                    if not isinstance(item, Mapping):
                        errors.append(f"'{key}' items must be objects")
                    else:
                        errors.extend(validate_condition(item))
        elif key == "not":
            if not isinstance(value, Mapping):
                errors.append("'not' must be an object")
            else:
                errors.extend(validate_condition(value))
        elif key.startswith("quality."):
            if not key.endswith(("_gte", "_lte")):
                errors.append(f"quality condition must end with _gte or _lte: {key}")
            elif not isinstance(value, (int, float)):
                errors.append(f"quality condition '{key}' must be numeric")
        elif key not in allowed:
            errors.append(f"unknown condition key: {key}")
        elif key in {"sfreq_gte", "sfreq_lte", "n_channels_gte", "n_channels_lte"}:
            if not isinstance(value, (int, float)):
                errors.append(f"condition '{key}' must be numeric")
        elif key == "labels_present" and not isinstance(value, bool):
            errors.append("labels_present must be boolean")
        elif key in {"goal_contains", "intent"}:
            values = value if isinstance(value, list) else [value]
            if not all(isinstance(v, str) for v in values):
                errors.append(f"condition '{key}' must be a string or list of strings")
        elif key == "channel_regex":
            try:
                re.compile(str(value))
            except re.error as exc:
                errors.append(f"invalid channel_regex: {exc}")
    return errors


def validate_effect(effect: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(effect, Mapping):
        return ["each effect must be an object"]
    kind = effect.get("effect")
    if kind in FORBIDDEN_EFFECTS:
        errors.append(f"forbidden effect: {kind}")
        return errors
    if kind not in ALLOWED_EFFECTS:
        errors.append(f"unknown effect: {kind}")
        return errors
    if kind in {"prefer_capability", "avoid_capability", "require_step", "forbid_step"}:
        cap = effect.get("capability")
        if not cap:
            errors.append(f"{kind} requires capability")
        if cap in PROTECTED_CAPABILITIES and kind in {"avoid_capability", "forbid_step"}:
            errors.append(f"protected capability cannot be removed: {cap}")
    elif kind == "set_param":
        if not effect.get("capability") and not effect.get("step"):
            errors.append("set_param requires capability or step")
        if not isinstance(effect.get("params"), Mapping):
            errors.append("set_param requires params object")
    elif kind == "route_hint":
        if not effect.get("intent"):
            errors.append("route_hint requires intent")
    elif kind == "add_qc_check":
        if not effect.get("check"):
            errors.append("add_qc_check requires check")
    elif kind == "set_threshold":
        if "name" not in effect or "value" not in effect:
            errors.append("set_threshold requires name and value")
    elif kind == "note":
        if not effect.get("text"):
            errors.append("note requires text")
    return errors


def scope_specificity(scope: RuleScope) -> int:
    return len(scope.modalities) + len(scope.intents) + len(scope.stages) + len(scope.dataset_tags)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")