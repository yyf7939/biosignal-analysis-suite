"""Deterministic rule evaluation.

The engine turns rules into a *selection context*: preferences, parameters,
required/forbidden capabilities, route hints and thresholds.  It never produces
an AnalysisPlan.  The selector consumes this context and remains the only
component allowed to build a plan.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..contracts import RuleTraceEntry, jsonable, utc_now
from .models import RuleRecord
from .store import RuleStore, RulesetSnapshot


@dataclass
class SelectionContext:
    run_id: str
    signal_id: str
    modality: str
    sfreq: float
    n_channels: int
    ch_names: list[str]
    goal: str
    intent_ids: list[str] = field(default_factory=list)
    labels_present: bool = False
    quality: dict[str, float] = field(default_factory=dict)
    dataset_tags: list[str] = field(default_factory=list)
    user_constraints: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)


@dataclass
class RuleEffectSet:
    prefer: dict[str, list[str]] = field(default_factory=dict)
    avoid: list[str] = field(default_factory=list)
    require: list[dict[str, Any]] = field(default_factory=list)
    forbid: list[str] = field(default_factory=list)
    params: dict[str, dict[str, Any]] = field(default_factory=dict)
    route_hints: list[str] = field(default_factory=list)
    qc_checks: list[str] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    trace: list[RuleTraceEntry] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    needs_review: bool = False
    ruleset_version: str = ""
    ruleset_hash: str = ""
    shadow_trace: list[RuleTraceEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def is_empty(self) -> bool:
        return not (
            self.prefer
            or self.avoid
            or self.require
            or self.forbid
            or self.params
            or self.route_hints
            or self.qc_checks
            or self.thresholds
        )


class RuleEngine:
    def __init__(self, snapshot: RulesetSnapshot, store: RuleStore | None = None) -> None:
        self.snapshot = snapshot
        self.store = store

    def evaluate(self, context: SelectionContext) -> RuleEffectSet:
        first = self._evaluate_once(context)
        if not first.route_hints:
            return first
        # A route hint may unlock rules that are scoped to the hinted intent.
        # Run one feedback pass so those effects are visible to the selector.
        expanded = dataclasses.replace(
            context, intent_ids=sorted(set(context.intent_ids) | set(first.route_hints))
        )
        second = self._evaluate_once(expanded)
        second.notes.append(
            "route feedback applied for: " + ", ".join(sorted(set(first.route_hints)))
        )
        return second

    def _evaluate_once(self, context: SelectionContext) -> RuleEffectSet:
        effects = RuleEffectSet(
            ruleset_version=self.snapshot.version, ruleset_hash=self.snapshot.hash
        )
        activation = self.snapshot.activation or {}
        stage = str(activation.get("stage", "active"))
        percent = int(activation.get("percent", 100))
        salt = str(activation.get("salt", "biosig"))
        bucket = int(
            hashlib.sha256(f"{context.run_id}:{salt}".encode("utf-8")).hexdigest()[:8], 16
        ) % 100
        applied_here = stage == "active" or (stage == "canary" and bucket < percent)
        is_shadow = stage == "shadow" or (stage == "canary" and not applied_here)

        candidates: list[tuple[RuleRecord, dict[str, Any]]] = []
        for rule in self.snapshot.effective_rules():
            if not rule.scope.matches(context.to_dict()):
                continue
            if not conditions_match(rule.when, context):
                continue
            if is_shadow:
                effects.shadow_trace.append(
                    RuleTraceEntry(
                        rule_id=rule.rule_id,
                        version=rule.version,
                        action="shadow",
                        effects=[jsonable(e) for e in rule.then],
                        detail=f"activation={stage}; bucket={bucket}; percent={percent}",
                    )
                )
                continue
            for effect in expand_effects(rule.then):
                candidates.append((rule, effect))

        # Highest precedence first; ties are conflicts, not silent last-wins.
        candidates.sort(key=lambda pair: pair[0].precedence(), reverse=True)

        # effect key -> (rule, effect, value)
        accepted: dict[str, tuple[RuleRecord, dict[str, Any]]] = {}
        blocked_keys: set[str] = set()
        conflicted_rules: set[str] = set()
        applied_rules: dict[str, list[dict[str, Any]]] = {}
        skipped: dict[str, list[str]] = {}

        for rule, effect in candidates:
            key, value, conflict_value = effect_signature(effect)
            if key is None:
                continue
            if key in blocked_keys:
                skipped.setdefault(rule.rule_id, []).append(
                    f"{key}: blocked by an unresolved same-precedence conflict"
                )
                continue
            if key in accepted:
                prev_rule, prev_effect = accepted[key]
                prev_key, prev_value, _ = effect_signature(prev_effect)
                if values_conflict(prev_value, value):
                    if rule.precedence() > prev_rule.precedence():
                        # Higher-precedence rule replaces the old one; old is recorded, not hidden.
                        accepted[key] = (rule, effect)
                        skipped.setdefault(prev_rule.rule_id, []).append(
                            f"{key}: superseded by {rule.rule_id}"
                        )
                        applied_rules.setdefault(rule.rule_id, []).append(effect)
                    elif rule.precedence() == prev_rule.precedence():
                        # Same precedence and contradictory: apply neither, block the key.
                        accepted.pop(key, None)
                        blocked_keys.add(key)
                        conflicted_rules.update({prev_rule.rule_id, rule.rule_id})
                        conflict = {
                            "conflict_id": f"conflict_{context.run_id}_{len(effects.conflicts) + 1}",
                            "run_id": context.run_id,
                            "signal_id": context.signal_id,
                            "modality": context.modality,
                            "key": key,
                            "rule_a": prev_rule.rule_id,
                            "rule_b": rule.rule_id,
                            "value_a": prev_value,
                            "value_b": value,
                            "resolution": "same_precedence_conflict_apply_neither",
                            "at": utc_now(),
                        }
                        effects.conflicts.append(conflict)
                        if self.store:
                            self.store.save_conflict(conflict)
                    else:
                        skipped.setdefault(rule.rule_id, []).append(
                            f"{key}: lower precedence than {prev_rule.rule_id}"
                        )
                    continue
                # Compatible duplicate: merge (e.g. same preference from two rules).
                applied_rules.setdefault(rule.rule_id, []).append(effect)
                continue
            accepted[key] = (rule, effect)
            applied_rules.setdefault(rule.rule_id, []).append(effect)

        for key, (rule, effect) in accepted.items():
            apply_effect(effects, effect)

        for rule_id, applied in applied_rules.items():
            if rule_id in conflicted_rules:
                effects.trace.append(
                    RuleTraceEntry(
                        rule_id=rule_id,
                        version=next(
                            (r.version for r in self.snapshot.rules if r.rule_id == rule_id), ""
                        ),
                        action="conflicted",
                        effects=[jsonable(e) for e in applied],
                        detail="partially applied; conflict recorded for review",
                    )
                )
            else:
                effects.trace.append(
                    RuleTraceEntry(
                        rule_id=rule_id,
                        version=next(
                            (r.version for r in self.snapshot.rules if r.rule_id == rule_id), ""
                        ),
                        action="applied",
                        effects=[jsonable(e) for e in applied],
                        detail="",
                    )
                )
        for rule_id, details in skipped.items():
            effects.trace.append(
                RuleTraceEntry(
                    rule_id=rule_id,
                    version=next(
                        (r.version for r in self.snapshot.rules if r.rule_id == rule_id), ""
                    ),
                    action="skipped",
                    detail="; ".join(details),
                )
            )
        effects.needs_review = bool(effects.conflicts)
        return effects


def expand_effects(effects: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Split multi-key set_param effects so each key can conflict independently."""
    expanded: list[dict[str, Any]] = []
    for effect in effects:
        if effect.get("effect") == "set_param" and len(effect.get("params", {})) > 1:
            for key, value in effect["params"].items():
                clone = dict(effect)
                clone["params"] = {key: value}
                expanded.append(clone)
        else:
            expanded.append(dict(effect))
    return expanded


def effect_signature(effect: Mapping[str, Any]) -> tuple[str | None, Any, Any]:
    kind = effect.get("effect")
    if kind in {"prefer_capability", "avoid_capability"}:
        return f"prefer_avoid:{effect.get('capability')}", kind, None
    if kind in {"require_step", "forbid_step"}:
        return f"require_forbid:{effect.get('capability')}", kind, None
    if kind == "set_param":
        target = effect.get("capability") or effect.get("step")
        params = effect.get("params", {})
        if len(params) != 1:
            # Split handled by caller; keep a stable composite key.
            return f"param:{target}:{json.dumps(params, sort_keys=True)}", params, None
        key, value = next(iter(params.items()))
        return f"param:{target}:{key}", value, None
    if kind == "route_hint":
        return "route", effect.get("intent"), None
    if kind == "set_threshold":
        return f"threshold:{effect.get('name')}", effect.get("value"), None
    if kind == "add_qc_check":
        return f"qc:{effect.get('check')}", effect.get("check"), None
    if kind == "note":
        return f"note:{effect.get('text')}", effect.get("text"), None
    return None, None, None


def values_conflict(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if a == b:
        return False
    # prefer vs avoid, require vs forbid, differing values all conflict.
    return True


def apply_effect(effects: RuleEffectSet, effect: Mapping[str, Any]) -> None:
    kind = effect["effect"]
    if kind == "prefer_capability":
        stage = effect.get("stage", "any")
        effects.prefer.setdefault(stage, []).append(effect["capability"])
    elif kind == "avoid_capability":
        effects.avoid.append(effect["capability"])
    elif kind == "require_step":
        effects.require.append(
            {
                "capability": effect["capability"],
                "params": effect.get("params", {}),
                "reason": effect.get("reason", "required by rule"),
            }
        )
    elif kind == "forbid_step":
        effects.forbid.append(effect["capability"])
    elif kind == "set_param":
        target = effect.get("capability") or effect.get("step")
        effects.params.setdefault(target, {}).update(effect.get("params", {}))
    elif kind == "route_hint":
        effects.route_hints.append(effect["intent"])
    elif kind == "add_qc_check":
        effects.qc_checks.append(effect["check"])
    elif kind == "set_threshold":
        effects.thresholds[effect["name"]] = float(effect["value"])
    elif kind == "note":
        effects.notes.append(effect["text"])


def conditions_match(condition: Mapping[str, Any], context: SelectionContext) -> bool:
    for key, expected in condition.items():
        if key == "all":
            if not all(conditions_match(item, context) for item in expected):
                return False
        elif key == "any":
            if not any(conditions_match(item, context) for item in expected):
                return False
        elif key == "not":
            if conditions_match(expected, context):
                return False
        elif key == "modality":
            values = expected if isinstance(expected, list) else [expected]
            if context.modality not in values:
                return False
        elif key == "intent":
            values = expected if isinstance(expected, list) else [expected]
            if not set(values).intersection(context.intent_ids):
                return False
        elif key == "goal_contains":
            values = expected if isinstance(expected, list) else [expected]
            goal = context.goal.lower()
            if not any(str(v).lower() in goal for v in values):
                return False
        elif key == "sfreq_gte":
            if context.sfreq < float(expected):
                return False
        elif key == "sfreq_lte":
            if context.sfreq > float(expected):
                return False
        elif key == "n_channels_gte":
            if context.n_channels < int(expected):
                return False
        elif key == "n_channels_lte":
            if context.n_channels > int(expected):
                return False
        elif key == "labels_present":
            if bool(context.labels_present) != bool(expected):
                return False
        elif key == "channel_regex":
            pattern = re.compile(str(expected), re.IGNORECASE)
            if not any(pattern.search(name) for name in context.ch_names):
                return False
        elif key == "dataset_tag":
            values = expected if isinstance(expected, list) else [expected]
            if not set(values).intersection(context.dataset_tags):
                return False
        elif key.startswith("quality."):
            metric_key = key[len("quality.") :]
            if metric_key.endswith("_gte"):
                metric = metric_key[: -len("_gte")]
                if float(context.quality.get(metric, float("-inf"))) < float(expected):
                    return False
            elif metric_key.endswith("_lte"):
                metric = metric_key[: -len("_lte")]
                if float(context.quality.get(metric, float("inf"))) > float(expected):
                    return False
            else:
                return False
        else:
            return False
    return True