"""End-to-end orchestration: ingest -> identify -> select -> execute -> report."""

from __future__ import annotations

import json
import platform
import sys
import time
import traceback
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .figure_rules import capture
from . import seeds
from .extension import bind_extension, restore_extension
from .artifacts import ArtifactStore, EventLogger
from .contracts import (
    AnalysisRequest,
    AnalysisPlan,
    IdentificationResult,
    IntentMatch,
    IntentResolution,
    ModuleResult,
    ModelResult,
    RunContext,
    RunManifest,
    RuleTraceEntry,
    SkipStep,
    StepSpec,
    StepRecord,
    StreamDecision,
    checksum,
    new_id,
    jsonable,
    utc_now,
)
from .identification import identify, split_signal_by_group
from .ingest import LoadedDataset, load_request
from .intents import INTENT_MAP, resolve_intents
from .planner import MethodSelector
from .persistence import (
    LockError,
    PersistenceError,
    RunDirectoryError,
    RunLock,
    STATE_SCHEMA_VERSION,
    atomic_write_json,
    create_run_directory,
    file_sha256,
    open_resume_directory,
)
from .provenance import collect_run_provenance
from .reproduction import execution_identity, freeze_run, replay_settings, verify_settings
from .registry import CapabilityRegistry, get_registry
from .rules.engine import RuleEngine, RuleEffectSet, SelectionContext
from .rules.store import RuleStore, RulesetSnapshot


class OrchestrationError(RuntimeError):
    pass


class AmbiguousModalityError(OrchestrationError):
    pass


class MissingArtifact(OrchestrationError):
    pass


class ResumeError(OrchestrationError):
    pass


# Internal run-context keys.  Request metadata is external input and is never
# consulted for model trust; only the orchestrator writes these keys.
TRUSTED_MODEL_INPUTS_KEY = "__trusted_model_inputs__"
MODEL_REGISTRY_KEY = "__trusted_model_registry__"

# Built-in capabilities allowed to register a serialized model artifact.
_MODEL_PRODUCING_CAPABILITIES = frozenset(
    {"ml.train_eval", "dl.train_eval", "dl.cnn", "ml.spatial_eval", "fusion.multimodal"}
)
_SAFE_MODEL_SUFFIXES = frozenset({".joblib"})


@dataclass
class RunResult:
    manifest: RunManifest
    store: ArtifactStore
    plan: AnalysisPlan
    workdir: Path
    warnings: list[str] = field(default_factory=list)
    model_registry: list[dict[str, Any]] = field(default_factory=list)
    resumed: bool = False


class Orchestrator:
    def __init__(
        self,
        registry: CapabilityRegistry | None = None,
        rule_store: RuleStore | None = None,
    ) -> None:
        self.registry = registry or get_registry()
        self.rule_store = rule_store or RuleStore()

    def plan_only(
        self, request: AnalysisRequest, run_id: str | None = None, *,
        snapshot: RulesetSnapshot | None = None, record_conflicts: bool = True,
        protocol: dict | None = None,
    ) -> tuple[AnalysisPlan, LoadedDataset, dict[str, RuleEffectSet]]:
        run_id = run_id or f"plan_{int(time.time())}"
        dataset = load_request(request)
        identification = identify(
            dataset.signals,
            hints={
                s.signal_id: s.metadata.get("modality_hint")
                or (None if s.modality == "UNKNOWN" else s.modality)
                for s in dataset.signals
            },
        )
        signals = list(dataset.signals)
        decisions = {d.signal_id: d for d in identification.streams}
        # Split mixed recordings when channel names reveal distinct groups.
        split_signals = []
        split_decisions = []
        for signal in signals:
            decision = decisions.get(signal.signal_id)
            if decision and len(decision.channel_groups) > 1:
                children = split_signal_by_group(signal, decision)
                if len(children) > 1:
                    for child in children:
                        child_decision = StreamDecision(
                            signal_id=child.signal_id,
                            primary=child.modality,
                            confidence=decision.confidence,
                            scores=decision.scores,
                            evidence=list(decision.evidence),
                            channel_groups={child.modality: list(range(child.n_channels))},
                            conflicts=list(decision.conflicts),
                            needs_confirmation=decision.needs_confirmation,
                            quality=dict(decision.quality),
                        )
                        split_signals.append(child)
                        split_decisions.append(child_decision)
                    continue
            split_signals.append(signal)
            split_decisions.append(decision)  # type: ignore[arg-type]
        signals = split_signals
        identification.streams = [d for d in split_decisions if d is not None]
        dataset.signals = signals
        for signal in signals:
            decision = next((d for d in identification.streams if d.signal_id == signal.signal_id), None)
            if decision:
                signal.modality = decision.primary
        hints = list(request.intent_hints)
        intents = (seeds.fixed_intents(protocol, request) if protocol else
                   resolve_intents(request.goal, [s.modality for s in signals], hints))
        snapshot = snapshot or self.rule_store.load_active()
        effects_by_signal: dict[str, RuleEffectSet] = {}
        for signal in signals:
            decision = next((d for d in identification.streams if d.signal_id == signal.signal_id), None)
            if decision is None:
                continue
            intent_ids = [m.intent_id for m in intents.matches if m.modality == signal.modality]
            context = SelectionContext(
                run_id=run_id,
                signal_id=signal.signal_id,
                modality=signal.modality,
                sfreq=signal.sfreq,
                n_channels=signal.n_channels,
                ch_names=list(signal.ch_names),
                goal=request.goal,
                intent_ids=intent_ids,
                labels_present=bool(signal.events),
                quality=decision.quality,
                dataset_tags=list(request.metadata.get("dataset_tags", [])),
                user_constraints=request.constraints,
            )
            effects_by_signal[signal.signal_id] = RuleEngine(snapshot, self.rule_store if record_conflicts else None).evaluate(context)
        # Apply explicit filter ranges through the same parameter merge as rules.
        bands = request.metadata.get("bandpass", {})
        if not isinstance(bands, dict) or set(bands) - {sig.modality for sig in signals}:
            raise ValueError("bandpass 应按本批实际信号类型指定频率上下限")
        for sig in signals:
            if sig.modality == "FNIRS" or sig.modality not in bands:
                continue
            pair = bands[sig.modality]
            if (not isinstance(pair, list) or len(pair) != 2
                    or not all(type(v) in (float, int) for v in pair)
                    or not 0 < pair[0] < pair[1] < sig.sfreq / 2):
                raise ValueError(f"{sig.signal_id}: bandpass 需满足 0 < 下限 < 上限 < 采样率的一半")
            params = effects_by_signal[sig.signal_id].params.setdefault("filter.bandpass", {})
            params.update(l_freq=float(pair[0]), h_freq=float(pair[1]))
        selector = MethodSelector(self.registry, snapshot, effects_by_signal)
        plan = selector.select(request, identification, intents, {s.signal_id: s for s in signals}, protocol=protocol)
        plan.warnings.extend(dataset.warnings)
        for signal in signals:
            decision = next((d for d in identification.streams if d.signal_id == signal.signal_id), None)
            if decision and decision.needs_confirmation and request.constraints.get("abort_on_ambiguous", False):
                raise AmbiguousModalityError(
                    f"{signal.signal_id}: modality confidence {decision.confidence:.2f}; "
                    "set constraints.abort_on_ambiguous=false to continue with a warning"
                )
        return plan, dataset, effects_by_signal

    def run(
        self,
        request: AnalysisRequest,
        workdir: str | Path | None = None,
        run_id: str | None = None,
        fail_fast: bool = False,
        trusted_model_paths: list[str] | None = None,
        runs_dir: str | Path | None = None,
        *,
        _reference: dict[str, Any] | None = None,
        _extend: bool = False,
        _seed: dict | None = None,
        _changed: bool = False,
        _label_report: dict | None = None,
        _review=None,
    ) -> RunResult:
        started = time.time()
        started_at = utc_now()
        trusted_inputs = _normalise_trusted_model_inputs(trusted_model_paths)
        trusted_fingerprints = _trusted_model_fingerprints(trusted_inputs)
        # Plan and verify input identity before creating files or executing any step.
        run_id = run_id or (Path(workdir).name if workdir else new_id("run"))
        protocol = _seed
        if _seed:
            snapshot, route_id = seeds.pinned_rules(self.rule_store, _seed, started_at), _seed["code"]
        else:
            snapshot, route_id = replay_settings(self.rule_store, _reference, run_id, started_at)
            if _review and not _reference and snapshot.activation.get("stage") == "canary":
                route_id = request.request_id
            if _reference and _reference.get("seed_bound"):
                protocol = seeds.validate(_reference["analysis_seed"])
        plan, dataset, _effects = self.plan_only(
            request, run_id=route_id, snapshot=snapshot, protocol=protocol,
            record_conflicts=_reference is None and not protocol,
        )
        provenance, provenance_sha256 = collect_run_provenance(
            request,
            dataset,
            snapshot.version,
            snapshot.hash,
        )
        if _extend:
            bind_extension(_reference, _plan_from_dict(_reference["plan"]), request, plan, dataset, provenance)
        elif _reference is not None:
            restore_extension(plan, _reference)
        if _reference and not _extend:
            _label_report = _reference["plan"].get("metadata", {}).get("label_alignment")
        if _label_report:
            plan.metadata["label_alignment"] = _label_report
        analysis_seed = seeds.bind(
            plan, dataset, request, snapshot, route_id, seed=protocol, changed=_changed,
        )
        if _review is not None:
            _review(analysis_seed, request, provenance, plan)
        if "external_validate" in plan.metadata.get("signal_methods", {}):
            declared = Path(request.metadata["external_model_path"]).expanduser().resolve(strict=True)
            if declared not in {Path(p) for p in trusted_inputs}:
                raise OrchestrationError("外部验证须通过 --trust-model 单独授权声明的模型文件")
        try:
            run_dir, run_id = create_run_directory(
                workdir=workdir,
                runs_dir=runs_dir,
                run_id=run_id,
            )
        except (RunDirectoryError, PersistenceError) as exc:
            raise OrchestrationError(str(exc)) from exc
        lock = RunLock(run_dir)
        try:
            lock.acquire()
        except LockError as exc:
            raise OrchestrationError(str(exc)) from exc
        try:
            logger = EventLogger(run_dir)
            store = ArtifactStore(run_dir)
            ctx = self._make_context(
                run_id=run_id,
                request=request,
                workdir=run_dir,
                plan=plan,
                dataset=dataset,
                snapshot=snapshot,
                trusted_inputs=trusted_inputs,
            )
            logger.log("run.start", run_id=run_id, plan_id=plan.plan_id, ruleset=snapshot.version)
            ctx.log("run.start", run_id=run_id, plan_id=plan.plan_id, ruleset=snapshot.version)
            records = {
                step.step_id: StepRecord(
                    step_id=step.step_id,
                    capability=step.capability,
                    status="pending",
                )
                for step in plan.steps
            }
            notes = list(plan.warnings)
            state = self._initial_state(
                run_id=run_id,
                request=request,
                plan=plan,
                snapshot=snapshot,
                provenance=provenance,
                provenance_sha256=provenance_sha256,
                config={
                    "seed": request.seed,
                    "fail_fast": bool(fail_fast),
                    "trusted_model_inputs": trusted_inputs,
                    "trusted_model_fingerprints": trusted_fingerprints,
                },
                ctx=ctx,
                records=records,
                notes=notes,
                started_at=started_at,
            )
            state["routing_id"] = route_id
            state["analysis_seed"] = analysis_seed
            state["seed_bound"] = bool(protocol)
            if _reference is not None and not _extend:
                verify_settings(_reference, state)
            store.write_json("run_state.json", state)
            try:
                return self._execute_run(
                    ctx=ctx,
                    plan=plan,
                    dataset=dataset,
                    records=records,
                    store=store,
                    logger=logger,
                    notes=notes,
                    fail_fast=fail_fast,
                    state=state,
                    started_at=started_at,
                    started=started,
                    provenance=provenance,
                    provenance_sha256=provenance_sha256,
                    trusted_inputs=trusted_inputs,
                    skip_ids=set(),
                    resumed=False,
                )
            except BaseException:
                try:
                    state["phase"] = "failed"
                    state["updated_at"] = utc_now()
                    store.write_json("run_state.json", state)
                except Exception:
                    pass
                raise
        finally:
            try:
                lock.release()
            except LockError:
                # Do not mask the original execution error with lock cleanup.
                pass

    def resume(
        self,
        run_directory: str | Path,
        *,
        request: AnalysisRequest | None = None,
        fail_fast: bool = False,
        trusted_model_paths: list[str] | None = None,
    ) -> RunResult:
        """Resume a P2 run checkpoint without re-running committed steps."""
        try:
            run_dir = open_resume_directory(run_directory)
        except (RunDirectoryError, PersistenceError) as exc:
            raise ResumeError(str(exc)) from exc
        lock = RunLock(run_dir)
        try:
            lock.acquire()
        except LockError as exc:
            raise ResumeError(str(exc)) from exc
        try:
            state = self._read_state(run_dir)
            if state is None:
                raise ResumeError(
                    f"legacy run has no P2 checkpoint: {run_dir}; "
                    "use render --run for old reports or start a new run"
                )
            if request is not None:
                supplied = checksum(request.to_dict())
                if supplied != state.get("request_sha256"):
                    raise ResumeError(
                        "request identity does not match the original run; "
                        "refusing to resume with a different request"
                    )
            if state.get("phase") == "complete":
                # A failed run has a manifest too; allow the operator to retry
                # its failed steps instead of incorrectly returning a terminal
                # failure as a successful resume.
                manifest_path = run_dir / "manifest.json"
                try:
                    completed_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise ResumeError(f"complete run manifest is unreadable: {exc}") from exc
                if completed_doc.get("status") != "failed":
                    return self._resume_completed(run_dir, state)

            stored_request = AnalysisRequest.from_dict(state["request"])
            trusted_inputs = self._resume_trusted_model_inputs(state, trusted_model_paths)
            if bool(fail_fast) != bool(state.get("config", {}).get("fail_fast")):
                raise ResumeError("fail_fast configuration does not match the original run")
            if int(stored_request.seed) != int(state.get("config", {}).get("seed", stored_request.seed)):
                raise ResumeError("random seed does not match the original run")

            protocol = seeds.validate(state["analysis_seed"]) if state.get("seed_bound") else None
            if protocol or state["plan"].get("metadata", {}).get("extension"):
                snapshot, _ = replay_settings(self.rule_store, state, state["run_id"], state["started_at"])
            else:
                snapshot = self.rule_store.load_active()
                snapshot.evaluated_at = state.get("evaluated_at")
            plan, dataset, _effects = self.plan_only(
                stored_request, run_id=state.get("routing_id", state["run_id"]), snapshot=snapshot,
                protocol=protocol,
            )
            provenance, provenance_sha256 = collect_run_provenance(
                stored_request,
                dataset,
                snapshot.version,
                snapshot.hash,
            )
            restore_extension(plan, state)
            audit = state["plan"].get("metadata", {}).get("label_alignment")
            if audit:
                plan.metadata["label_alignment"] = audit
            if state.get("analysis_seed"):
                regenerated = seeds.bind(plan, dataset, stored_request, snapshot, state["routing_id"], seed=protocol)
                if regenerated != state["analysis_seed"]:
                    raise ResumeError("analysis seed changed")
            self._validate_resume_state(
                state,
                run_dir=run_dir,
                request=stored_request,
                plan=plan,
                snapshot=snapshot,
                provenance=provenance,
            )
            logger = EventLogger(run_dir)
            store = ArtifactStore(run_dir)
            ctx = self._make_context(
                run_id=state["run_id"],
                request=stored_request,
                workdir=run_dir,
                plan=plan,
                dataset=dataset,
                snapshot=snapshot,
                trusted_inputs=trusted_inputs,
            )
            self._restore_metadata(ctx, state)
            historical_registry = _model_registry_entries(state)
            replay_index = _model_registry_replay_index(state, plan, historical_registry)
            replay_note = ""
            if historical_registry:
                # A checkpoint's registry is evidence of a past process, not
                # trust for this process. Drop it and either replay from the
                # earliest successful model-producing step (preferred) or let
                # the normal first-uncommitted-step replay rebuild it.
                ctx.metadata[MODEL_REGISTRY_KEY] = []
                state.setdefault("metadata", {})[MODEL_REGISTRY_KEY] = []
                if replay_index is not None:
                    _reset_steps_from(state, plan, replay_index)
                    replay_note = (
                        "historical model registry is not trusted on resume; "
                        f"re-executing from {plan.steps[replay_index].step_id}"
                    )
                else:
                    replay_note = (
                        "historical model registry entries were ignored; "
                        "no checkpoint model was trusted for this process"
                    )
                store.write_json("run_state.json", state)
            records, skip_ids = self._restore_success_steps(ctx, state, plan, store)
            notes = self._notes_from_records(plan, records, state)
            if replay_note:
                notes.append(replay_note)
            state["notes"] = list(notes)
            logger.log("run.resume", run_id=state["run_id"], completed_steps=len(skip_ids))
            ctx.log("run.resume", run_id=state["run_id"], completed_steps=len(skip_ids))
            try:
                return self._execute_run(
                    ctx=ctx,
                    plan=plan,
                    dataset=dataset,
                    records=records,
                    store=store,
                    logger=logger,
                    notes=notes,
                    fail_fast=fail_fast,
                    state=state,
                    started_at=state.get("started_at", utc_now()),
                    started=time.time(),
                    provenance=provenance,
                    provenance_sha256=provenance_sha256,
                    trusted_inputs=trusted_inputs,
                    skip_ids=skip_ids,
                    resumed=True,
                )
            except BaseException:
                try:
                    state["phase"] = "failed"
                    state["updated_at"] = utc_now()
                    store.write_json("run_state.json", state)
                except Exception:
                    pass
                raise
        finally:
            try:
                lock.release()
            except LockError:
                pass

    def _make_context(
        self,
        *,
        run_id: str,
        request: AnalysisRequest,
        workdir: str | Path,
        plan: AnalysisPlan,
        dataset: LoadedDataset,
        snapshot: RulesetSnapshot,
        trusted_inputs: list[str],
    ) -> RunContext:
        ctx = RunContext(
            run_id=run_id,
            request=request,
            workdir=str(workdir),
            seed=request.seed,
            ruleset_version=snapshot.version,
            ruleset_hash=snapshot.hash,
            plan_id=plan.plan_id,
            rng=np.random.default_rng(request.seed),
            metadata={
                "plan": plan.to_dict(),
                "dataset": dataset.metadata,
                "signals": [
                    {
                        "signal_id": s.signal_id,
                        "modality": str(s.modality or "UNKNOWN").upper(),
                        "channels": s.n_channels,
                        "sfreq": float(s.sfreq),
                        "units": s.units,
                        "events": len(s.events),
                        "duration_s": float(s.duration_s),
                    }
                    for s in dataset.signals
                ],
            },
        )
        ctx.metadata[TRUSTED_MODEL_INPUTS_KEY] = trusted_inputs
        ctx.metadata[MODEL_REGISTRY_KEY] = []
        return ctx

    def _initial_state(
        self,
        *,
        run_id: str,
        request: AnalysisRequest,
        plan: AnalysisPlan,
        snapshot: RulesetSnapshot,
        provenance: dict[str, Any],
        provenance_sha256: str,
        config: dict[str, Any],
        ctx: RunContext,
        records: dict[str, StepRecord],
        notes: list[str],
        started_at: str,
    ) -> dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at": started_at,
            "updated_at": utc_now(),
            "phase": "running",
            "request": request.to_dict(),
            "request_sha256": checksum(request.to_dict()),
            "plan": plan.to_dict(),
            "plan_sha256": _plan_identity(plan),
            "rules": {"version": snapshot.version, "hash": snapshot.hash},
            "activation": snapshot.activation,
            "evaluated_at": snapshot.evaluated_at,
            "execution": execution_identity(),
            "provenance": provenance,
            "provenance_sha256": provenance_sha256,
            "environment": _environment(),
            "config": dict(config),
            "step_ids": [step.step_id for step in plan.steps],
            "steps": {key: record.to_dict() for key, record in records.items()},
            "artifacts": {},
            "checkpoints": {},
            "rng_state": json.dumps(ctx.rng.bit_generator.state, ensure_ascii=False),
            "metadata": _state_metadata(ctx),
            "notes": list(notes),
            "started_at": started_at,
        }

    def _execute_run(
        self,
        *,
        ctx: RunContext,
        plan: AnalysisPlan,
        dataset: LoadedDataset,
        records: dict[str, StepRecord],
        store: ArtifactStore,
        logger: EventLogger,
        notes: list[str],
        fail_fast: bool,
        state: dict[str, Any],
        started_at: str,
        started: float,
        provenance: dict[str, Any],
        provenance_sha256: str,
        trusted_inputs: list[str],
        skip_ids: set[str],
        resumed: bool,
    ) -> RunResult:
        signals_by_id = {s.signal_id: s for s in _signals_for(plan, dataset)}
        ctx.metadata["executed_capabilities"] = [
            records[step.step_id].capability
            for step in plan.steps
            if records[step.step_id].status == "success"
        ]
        ctx.metadata["executed_step_ids"] = [
            step.step_id for step in plan.steps if records[step.step_id].status == "success"
        ]
        # Rebuild from restored records too, so a resumed report retains
        # warnings for steps whose outputs came from a checkpoint.
        passthrough_warnings = ctx.metadata["passthrough_warnings"] = {
            r.step_id: r.warnings for r in records.values()
            if r.status == "success" and r.metrics.get("fallback") == "passthrough"
        }
        ctx.metadata["skipped_capabilities"] = [
            step.capability for step in plan.steps if records[step.step_id].status == "skipped"
        ]
        ctx.metadata["failed_capabilities"] = [
            step.capability for step in plan.steps if records[step.step_id].status == "failed"
        ]
        # Skipped/failed steps are deliberately re-executed on resume, so a
        # previous degradation flag cannot be assumed for the new attempt.
        ctx.metadata["degraded"] = False
        status = "failed" if any(r.status == "failed" for r in records.values()) else "success"
        prefix_open = True

        occurrences: dict[str, int] = {}
        for step in plan.steps:
            # Several records can each train the same model. Keep deterministic
            # per-step filenames, including when earlier steps were resumed.
            ordinal = occurrences.get(step.capability, 0) + 1
            occurrences[step.capability] = ordinal
            ctx.metadata["output_suffix"] = f"_{ordinal}" if ordinal > 1 else ""
            record = records[step.step_id]
            if step.step_id in skip_ids:
                continue
            store.drop_step(step.step_id)
            state.get("checkpoints", {}).pop(step.step_id, None)
            record.status = "running"
            record.started_at = utc_now()
            t0 = time.time()
            checkpoint_info: dict[str, Any] | None = None
            try:
                inputs, missing = _resolve_inputs(
                    step.inputs,
                    signals_by_id,
                    store,
                    allow_missing=step.capability == "bundle.collect",
                )
                if missing:
                    ctx.metadata["degraded"] = True
                    notes.extend(f"{step.step_id}: omitted missing artifact {key}" for key in missing)
                capability = self.registry.get(step.capability)
                validation = capability.validate(inputs, step.params)
                if not validation.ok:
                    raise OrchestrationError(
                        f"{step.step_id} validation failed: {'; '.join(validation.errors)}"
                    )
                result: ModuleResult = capability.run(ctx, inputs, step.params)
                for port, value in result.outputs.items():
                    key = f"{step.step_id}.{port}"
                    store.put(key, value, step.step_id, port)
                capture(ctx, step, result)
                record.status = "success"
                record.metrics = result.metrics
                record.warnings = result.warnings
                if result.metrics.get("fallback") == "passthrough":
                    passthrough_warnings[step.step_id] = result.warnings
                record.outputs = {
                    port: (value.summary() if hasattr(value, "summary") else type(value).__name__)
                    for port, value in result.outputs.items()
                }
                notes.extend(f"{step.step_id}: {w}" for w in result.warnings)
                _registered, registration_problems = _register_model_outputs(ctx, step, result)
                notes.extend(registration_problems)
                checkpoint_info = store.checkpoint_step(
                    step.step_id,
                    result.outputs,
                    metrics=result.metrics,
                    warnings=result.warnings,
                )
            except SkipStep as exc:
                if _can_passthrough(step, inputs):
                    passthrough = inputs.get("signal")
                    store.put(f"{step.step_id}.signal", passthrough, step.step_id, "signal")
                    record.status = "skipped"
                    record.error = str(exc)
                    record.warnings = [f"skipped with passthrough: {exc}"]
                    notes.append(f"{step.step_id}: skipped with passthrough ({exc})")
                elif step.optional or step.on_failure == "skip":
                    record.status = "skipped"
                    record.error = str(exc)
                    record.warnings = [f"skipped: {exc}"]
                    ctx.metadata["degraded"] = True
                    notes.append(f"{step.step_id}: skipped ({exc})")
                else:
                    record.status = "failed"
                    record.error = f"{type(exc).__name__}: {exc}"
                    status = "failed"
                    notes.append(f"{step.step_id}: {record.error}")
                    if fail_fast:
                        break
            except MissingArtifact as exc:
                record.status = "skipped"
                record.error = str(exc)
                record.warnings = ["skipped: upstream artifact missing"]
                ctx.metadata["degraded"] = True
                notes.append(f"{step.step_id}: skipped (upstream artifact missing: {exc})")
                if fail_fast:
                    break
            except Exception as exc:
                record.status = "failed"
                record.error = f"{type(exc).__name__}: {exc}"
                record.metrics = {"traceback": traceback.format_exc(limit=6)}
                status = "failed"
                notes.append(f"{step.step_id}: {record.error}")
                if fail_fast:
                    break
            finally:
                record.ended_at = utc_now()
                record.elapsed_ms = round((time.time() - t0) * 1000, 2)
                if record.status == "success":
                    ctx.metadata.setdefault("executed_capabilities", []).append(step.capability)
                    ctx.metadata.setdefault("executed_step_ids", []).append(step.step_id)
                elif record.status == "skipped":
                    ctx.metadata.setdefault("skipped_capabilities", []).append(step.capability)
                elif record.status == "failed":
                    ctx.metadata.setdefault("failed_capabilities", []).append(step.capability)
                logger.log(
                    "step.end",
                    step_id=step.step_id,
                    capability=step.capability,
                    status=record.status,
                    ms=record.elapsed_ms,
                )
            if checkpoint_info is not None:
                state.setdefault("checkpoints", {})[step.step_id] = checkpoint_info
            if record.status != "success":
                # Only the contiguous successful prefix may supply the RNG
                # state used by a later resume.
                prefix_open = False
            state["steps"] = {key: value.to_dict() for key, value in records.items()}
            state["artifacts"] = {ref.key: ref.to_dict() for ref in store.refs()}
            state["metadata"] = _state_metadata(ctx)
            state["notes"] = list(notes)
            if record.status == "success" and prefix_open:
                state["rng_state"] = json.dumps(
                    ctx.rng.bit_generator.state, ensure_ascii=False
                )
            state["phase"] = "running"
            state["updated_at"] = utc_now()
            store.write_json("run_state.json", state)
            if fail_fast and record.status == "failed":
                break

        # A resumed run can reach this point with every step already committed.
        for step in plan.steps:
            if records[step.step_id].status in {"pending", "running"}:
                records[step.step_id].status = "failed"
                records[step.step_id].error = "step was not committed before finalization"
                status = "failed"
        if any(record.status == "failed" for record in records.values()):
            status = "failed"
        elif any(record.status == "skipped" for record in records.values()) or ctx.metadata.get("degraded"):
            status = "degraded"
        else:
            status = "success"

        ended = time.time()
        delivery_status, delivery_reasons = _delivery_state(status, ctx)
        manifest = RunManifest(
            run_id=ctx.run_id,
            request=ctx.request,
            plan=plan,
            steps=list(records.values()),
            artifacts={ref.key: ref.to_dict() for ref in store.refs()},
            status=status,
            outputs=plan.outputs,
            environment=_environment(),
            started_at=started_at,
            ended_at=utc_now(),
            elapsed_ms=round((ended - started) * 1000, 2),
            notes=notes,
            delivery_status=delivery_status,
            delivery_reasons=delivery_reasons,
            provenance=provenance,
            provenance_sha256=provenance_sha256,
        )
        model_registry = list(ctx.metadata.get(MODEL_REGISTRY_KEY) or [])
        if "label_alignment" in plan.metadata:
            audit = plan.metadata["label_alignment"]
            store.write_json("label_alignment.json", audit)
            aliases = audit["approved_map"]
            if any(aliases[k] for k in ("tasks", "events", "codes")):
                store.write_json("approved_label_map.json", aliases)
        if "extension" in plan.metadata:
            store.write_json("extension.json", plan.metadata["extension"])
        state["phase"] = "ready_to_finalize"
        state["updated_at"] = utc_now()
        state["metadata"] = _state_metadata(ctx)
        store.write_json("run_state.json", state)
        model_path = store.write_json(
            "model_registry.json",
            {
                "run_id": ctx.run_id,
                "models": model_registry,
                "trusted_inputs": trusted_inputs,
            },
        )
        results_path = store.write_json("results.json", _results_payload(manifest, store, model_registry))
        manifest_path = store.write_json("manifest.json", manifest.to_dict())
        state["phase"] = "complete"
        state["manifest_sha256"] = "sha256:" + file_sha256(manifest_path)
        state["results_sha256"] = "sha256:" + file_sha256(results_path)
        state["model_registry_sha256"] = "sha256:" + file_sha256(model_path)
        if "execution" in state and status == "success" and delivery_status == "complete":
            if state.get("analysis_seed"):
                seeds.publish(store.workdir, state["analysis_seed"])
            freeze_run(store.workdir, state)
        state["updated_at"] = utc_now()
        store.write_json("run_state.json", state)
        logger.log("run.end", status=status, elapsed_ms=manifest.elapsed_ms)
        ctx.log("run.end", status=status)
        return RunResult(
            manifest=manifest,
            store=store,
            plan=plan,
            workdir=Path(ctx.workdir),
            warnings=notes,
            model_registry=model_registry,
            resumed=resumed,
        )

    def _read_state(self, run_dir: Path) -> dict[str, Any] | None:
        path = run_dir / "run_state.json"
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ResumeError(f"run_state.json is unreadable: {exc}") from exc
        if not isinstance(payload, dict):
            raise ResumeError("run_state.json must contain a JSON object")
        if payload.get("schema_version") != STATE_SCHEMA_VERSION:
            raise ResumeError(
                f"unsupported run_state schema: {payload.get('schema_version')!r}"
            )
        required = ("run_id", "request", "request_sha256", "plan", "plan_sha256",
                    "step_ids", "steps", "artifacts", "config")
        missing = [key for key in required if key not in payload]
        if missing:
            raise ResumeError(
                "run_state.json is missing required fields: " + ", ".join(missing)
            )
        if payload.get("phase") not in {"running", "failed", "ready_to_finalize", "complete"}:
            raise ResumeError(f"run_state.json has unknown phase: {payload.get('phase')!r}")
        return payload

    def _resume_completed(self, run_dir: Path, state: dict[str, Any]) -> RunResult:
        for name, key in (("manifest.json", "manifest_sha256"), ("results.json", "results_sha256")):
            path = run_dir / name
            if not path.is_file():
                raise ResumeError(f"complete run is missing {name}")
            expected = state.get(key)
            if expected and expected != "sha256:" + file_sha256(path):
                raise ResumeError(f"complete run {name} does not match its checkpoint")
        try:
            manifest_doc = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ResumeError(f"manifest.json is unreadable: {exc}") from exc
        request = AnalysisRequest.from_dict(state["request"])
        plan = _plan_from_dict(state["plan"])
        if checksum(request.to_dict()) != state.get("request_sha256"):
            raise ResumeError("request identity in the completed checkpoint is inconsistent")
        if _plan_identity(plan) != state.get("plan_sha256"):
            raise ResumeError("analysis plan changed in the completed checkpoint")
        if [step.step_id for step in plan.steps] != list(state.get("step_ids") or []):
            raise ResumeError("step ids/order changed in the completed checkpoint")
        store = ArtifactStore(run_dir)
        records = _records_from_state(state, plan, reset_incomplete=False)
        self._restore_success_steps(None, state, plan, store, records, prefix_only=False)
        manifest = _manifest_from_document(manifest_doc, request, plan)
        if manifest.run_id != state["run_id"]:
            raise ResumeError("manifest run_id does not match run_state.json")
        model_registry = list(state.get("metadata", {}).get(MODEL_REGISTRY_KEY) or [])
        return RunResult(
            manifest=manifest,
            store=store,
            plan=plan,
            workdir=run_dir,
            warnings=list(manifest.notes),
            model_registry=model_registry,
            resumed=True,
        )

    def _resume_trusted_model_inputs(
        self,
        state: dict[str, Any],
        supplied_paths: list[str] | None,
    ) -> list[str]:
        """Require a fresh operator declaration for every external model.

        The checkpoint only records what the original invocation declared.  It
        is deliberately not a permission source: a resume must repeat
        ``--trust-model`` and the file must still match the original SHA-256.
        """
        stored = _stored_trusted_model_inputs(state)
        if not stored:
            if supplied_paths:
                raise ResumeError(
                    "the original run did not trust external models; "
                    "a resume cannot add a trusted model input"
                )
            return []
        try:
            supplied = _normalise_trusted_model_inputs(supplied_paths or [])
        except OrchestrationError as exc:
            raise ResumeError(f"trusted model inputs are invalid: {exc}") from exc
        if not supplied:
            raise ResumeError(
                "the original run trusted external model input(s); a resume "
                "must repeat --trust-model for every original path"
            )
        stored_paths = [str(item["path"]) for item in stored]
        if {str(Path(p)) for p in supplied} != {str(Path(p)) for p in stored_paths}:
            raise ResumeError(
                "trusted model inputs do not match the original run; "
                "a resume must name exactly the original paths"
            )
        for item in stored:
            path = Path(str(item["path"]))
            expected = str(item.get("sha256") or "")
            if not expected:
                raise ResumeError(
                    "the checkpoint has no content hash for a trusted external model; "
                    "this legacy run cannot be resumed safely with that trust declaration"
                )
            try:
                actual = "sha256:" + file_sha256(path)
            except OSError as exc:
                raise ResumeError(f"trusted model file is unavailable: {path}: {exc}") from exc
            if actual != expected:
                raise ResumeError(
                    f"trusted model content hash changed: {path}; "
                    "refusing to resume with a different external model"
                )
        return supplied

    def _validate_resume_state(
        self,
        state: dict[str, Any],
        *,
        run_dir: Path,
        request: AnalysisRequest,
        plan: AnalysisPlan,
        snapshot: RulesetSnapshot,
        provenance: dict[str, Any],
    ) -> None:
        def reject(reason: str) -> None:
            raise ResumeError(f"cannot resume {run_dir}: {reason}")

        if checksum(request.to_dict()) != state.get("request_sha256"):
            reject("request identity hash changed")
        stored_prov = state.get("provenance") or {}
        for key in ("inputs_sha256", "annotations_sha256"):
            if stored_prov.get(key) != provenance.get(key):
                reject(f"input/annotation hash changed ({key})")
        for key in ("source_kind", "package_version", "release_id"):
            if (stored_prov.get("code") or {}).get(key) != (provenance.get("code") or {}).get(key):
                reject(f"code identity changed ({key})")
        if stored_prov.get("rules") != provenance.get("rules"):
            reject("ruleset provenance changed")
        if _plan_identity(plan) != state.get("plan_sha256"):
            reject("analysis plan changed")
        if {"version": snapshot.version, "hash": snapshot.hash} != state.get("rules"):
            reject("ruleset version/hash changed")
        if [step.step_id for step in plan.steps] != list(state.get("step_ids") or []):
            reject("step ids/order changed")
        if "execution" in state and state["execution"] != execution_identity():
            reject("runtime code or dependencies changed")
        if state.get("environment") != _environment():
            reject("runtime environment/dependency versions changed")
        if not isinstance(state.get("steps"), dict):
            reject("step records are not an object")
        for step in plan.steps:
            record = state["steps"].get(step.step_id)
            if not isinstance(record, dict):
                reject(f"missing step record for {step.step_id}")
            if record.get("status") == "success":
                info = (state.get("checkpoints") or {}).get(step.step_id)
                if not isinstance(info, dict):
                    reject(f"successful step {step.step_id} has no checkpoint")

    def _restore_metadata(self, ctx: RunContext, state: dict[str, Any]) -> None:
        metadata = state.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ResumeError("run_state metadata is not an object")
        for key in (
            "delivery",
            "figure_index",
            "degraded",
        ):
            if key in metadata:
                ctx.metadata[key] = metadata[key]
        rng_state = state.get("rng_state")
        if rng_state:
            try:
                ctx.rng.bit_generator.state = json.loads(rng_state)
            except (TypeError, ValueError) as exc:
                raise ResumeError(f"checkpoint RNG state is invalid: {exc}") from exc

    def _restore_success_steps(
        self,
        ctx: RunContext | None,
        state: dict[str, Any],
        plan: AnalysisPlan,
        store: ArtifactStore,
        records: dict[str, StepRecord] | None = None,
        *,
        prefix_only: bool = True,
    ) -> tuple[dict[str, StepRecord], set[str]]:
        records = records or _records_from_state(state, plan, reset_incomplete=True)
        checkpoints = state.get("checkpoints") or {}
        artifacts = state.get("artifacts") or {}
        skip_ids: set[str] = set()
        for index, step in enumerate(plan.steps):
            record = records[step.step_id]
            if record.status != "success":
                if prefix_only:
                    # A skipped/failed step makes later committed steps
                    # potentially dependent on the old outcome. Re-execute
                    # that step and everything after it.
                    for later in plan.steps[index:]:
                        later_record = records[later.step_id]
                        if later_record.status == "success":
                            later_record.status = "pending"
                            later_record.started_at = ""
                            later_record.ended_at = ""
                            later_record.elapsed_ms = 0.0
                            later_record.error = ""
                            later_record.warnings = []
                            later_record.metrics = {}
                            later_record.outputs = {}
                            state.setdefault("steps", {})[later.step_id] = later_record.to_dict()
                        checkpoints.pop(later.step_id, None)
                        for key in [
                            key
                            for key in artifacts
                            if key.startswith(f"{later.step_id}.")
                        ]:
                            artifacts.pop(key, None)
                    break
                continue
            info = checkpoints.get(step.step_id)
            if not isinstance(info, dict):
                raise ResumeError(f"successful step {step.step_id} has no checkpoint")
            try:
                payload = store.read_checkpoint(info)
            except PersistenceError as exc:
                raise ResumeError(
                    f"checkpoint for {step.step_id} is missing or corrupted: {exc}"
                ) from exc
            outputs = payload.get("outputs")
            if not isinstance(outputs, dict):
                raise ResumeError(f"checkpoint for {step.step_id} has no outputs")
            for port, value in outputs.items():
                key = f"{step.step_id}.{port}"
                ref = artifacts.get(key)
                if not isinstance(ref, dict):
                    raise ResumeError(
                        f"checkpoint for {step.step_id} has no artifact record for {port}"
                    )
                rel = Path(str(ref.get("path", "")))
                if rel.is_absolute() or ".." in rel.parts:
                    raise ResumeError(f"artifact path for {key} is not run-relative")
                artifact_path = store.workdir / rel
                if not artifact_path.is_file():
                    raise ResumeError(f"artifact sidecar is missing for {key}: {rel}")
                store.restore(ref, value)
            store.restore_checkpoint_info(step.step_id, info)
            record.metrics = payload.get("metrics") or record.metrics
            record.warnings = list(payload.get("warnings") or record.warnings)
            skip_ids.add(step.step_id)
        return records, skip_ids

    def _notes_from_records(
        self, plan: AnalysisPlan, records: dict[str, StepRecord], state: dict[str, Any]
    ) -> list[str]:
        notes = list(plan.warnings)
        for step in plan.steps:
            record = records[step.step_id]
            if record.status == "success":
                notes.extend(f"{step.step_id}: {warning}" for warning in record.warnings)
        return notes


def _state_metadata(ctx: RunContext) -> dict[str, Any]:
    keys = (
        "executed_capabilities",
        "executed_step_ids",
        "skipped_capabilities",
        "failed_capabilities",
        "degraded",
        "delivery",
        "figure_index",
        MODEL_REGISTRY_KEY,
    )
    return {key: jsonable(ctx.metadata[key]) for key in keys if key in ctx.metadata}


def _plan_identity(plan: AnalysisPlan) -> str:
    payload = jsonable(plan.to_dict())
    if isinstance(payload, dict):
        payload = dict(payload)
        payload.pop("created_at", None)
    return checksum(payload)


def _filtered_dataclass(cls: type, raw: dict[str, Any]) -> Any:
    known = {field.name for field in fields(cls)}
    return cls(**{key: value for key, value in raw.items() if key in known})


def _plan_from_dict(raw: dict[str, Any]) -> AnalysisPlan:
    ident_raw = raw.get("identification") or {}
    identification = IdentificationResult(
        streams=[
            _filtered_dataclass(StreamDecision, item)
            for item in ident_raw.get("streams", [])
        ],
        recording_primary=ident_raw.get("recording_primary", "UNKNOWN"),
        notes=list(ident_raw.get("notes") or []),
    )
    intent_raw = raw.get("intents") or {}
    intents = IntentResolution(
        matches=[
            _filtered_dataclass(IntentMatch, item) for item in intent_raw.get("matches", [])
        ],
        unmatched_goal=bool(intent_raw.get("unmatched_goal", False)),
        notes=list(intent_raw.get("notes") or []),
    )
    return AnalysisPlan(
        plan_id=str(raw["plan_id"]),
        request_id=str(raw["request_id"]),
        identification=identification,
        intents=intents,
        steps=[_filtered_dataclass(StepSpec, item) for item in raw.get("steps", [])],
        outputs=dict(raw.get("outputs") or {}),
        ruleset_version=str(raw.get("ruleset_version", "")),
        ruleset_hash=str(raw.get("ruleset_hash", "")),
        rule_trace=[
            _filtered_dataclass(RuleTraceEntry, item) for item in raw.get("rule_trace", [])
        ],
        rationale=list(raw.get("rationale") or []),
        warnings=list(raw.get("warnings") or []),
        created_at=str(raw.get("created_at", utc_now())),
        metadata=dict(raw.get("metadata") or {}),
    )


def _records_from_state(
    state: dict[str, Any],
    plan: AnalysisPlan,
    *,
    reset_incomplete: bool,
) -> dict[str, StepRecord]:
    raw_steps = state.get("steps") or {}
    if not isinstance(raw_steps, dict):
        raise ResumeError("run_state step records are not an object")
    records: dict[str, StepRecord] = {}
    for step in plan.steps:
        raw = raw_steps.get(step.step_id)
        if not isinstance(raw, dict):
            raw = {}
        payload = {
            "step_id": step.step_id,
            "capability": step.capability,
            "status": raw.get("status", "pending"),
            **{
                key: raw[key]
                for key in (
                    "started_at",
                    "ended_at",
                    "elapsed_ms",
                    "error",
                    "warnings",
                    "metrics",
                    "outputs",
                )
                if key in raw
            },
        }
        record = _filtered_dataclass(StepRecord, payload)
        if reset_incomplete and record.status != "success":
            record.status = "pending"
            record.started_at = ""
            record.ended_at = ""
            record.elapsed_ms = 0.0
            record.error = ""
            record.warnings = []
            record.metrics = {}
            record.outputs = {}
        records[step.step_id] = record
    return records


def _manifest_from_document(
    document: dict[str, Any],
    request: AnalysisRequest,
    plan: AnalysisPlan,
) -> RunManifest:
    steps = [
        _filtered_dataclass(StepRecord, item)
        for item in document.get("steps", [])
        if isinstance(item, dict)
    ]
    return RunManifest(
        run_id=str(document["run_id"]),
        request=request,
        plan=plan,
        steps=steps,
        artifacts=dict(document.get("artifacts") or {}),
        status=str(document.get("status", "failed")),
        outputs=dict(document.get("outputs") or {}),
        environment=dict(document.get("environment") or {}),
        started_at=str(document.get("started_at", "")),
        ended_at=str(document.get("ended_at", "")),
        elapsed_ms=float(document.get("elapsed_ms", 0.0)),
        notes=list(document.get("notes") or []),
        delivery_status=str(document.get("delivery_status", "incomplete")),
        delivery_reasons=list(document.get("delivery_reasons") or []),
        provenance=dict(document.get("provenance") or {}),
        provenance_sha256=str(document.get("provenance_sha256", "")),
    )


def _normalise_trusted_model_inputs(paths: list[str] | None) -> list[str]:
    """Validate operator-declared model files; request metadata is not used."""
    if not paths:
        return []
    if isinstance(paths, (str, bytes)):
        raise OrchestrationError("trusted_model_paths must be a list of file paths")
    trusted: list[str] = []
    for raw in paths:
        if not isinstance(raw, (str, Path)):
            raise OrchestrationError(f"trusted model path must be a string: {raw!r}")
        candidate = Path(raw).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise OrchestrationError(f"trusted model file not found: {raw}") from exc
        if resolved.is_symlink() or not resolved.is_file():
            raise OrchestrationError(f"trusted model path is not a regular file: {raw}")
        if resolved.suffix.lower() not in _SAFE_MODEL_SUFFIXES:
            raise OrchestrationError(
                f"trusted model path must use one of {sorted(_SAFE_MODEL_SUFFIXES)}: {raw}"
            )
        text = str(resolved)
        if text not in trusted:
            trusted.append(text)
    return trusted


def _trusted_model_fingerprints(paths: list[str]) -> list[dict[str, Any]]:
    """Capture the operator-authorized model files for later resume checks."""
    fingerprints: list[dict[str, Any]] = []
    for text in paths:
        path = Path(text)
        fingerprints.append(
            {
                "path": str(path),
                "sha256": "sha256:" + file_sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    return fingerprints


def _stored_trusted_model_inputs(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Read the original trust declaration without granting trust from JSON."""
    config = state.get("config")
    if not isinstance(config, dict):
        raise ResumeError("run_state config is not an object")
    raw = config.get("trusted_model_fingerprints")
    if raw is not None:
        if not isinstance(raw, list):
            raise ResumeError("checkpoint trusted_model_fingerprints is not a list")
        out: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict) or not item.get("path"):
                raise ResumeError("checkpoint trusted model fingerprint is invalid")
            out.append(
                {
                    "path": str(item["path"]),
                    "sha256": str(item.get("sha256") or ""),
                    "bytes": item.get("bytes"),
                }
            )
        return out
    paths = config.get("trusted_model_inputs")
    if paths is None:
        return []
    if not isinstance(paths, list):
        raise ResumeError("checkpoint trusted_model_inputs is not a list")
    return [{"path": str(item), "sha256": "", "bytes": None} for item in paths]


def _model_registry_entries(state: dict[str, Any]) -> list[dict[str, Any]]:
    metadata = state.get("metadata")
    if not isinstance(metadata, dict):
        return []
    raw = metadata.get(MODEL_REGISTRY_KEY)
    if raw is None:
        return []
    if not isinstance(raw, list) or any(not isinstance(item, dict) for item in raw):
        raise ResumeError("model registry checkpoint is not a list of objects")
    return list(raw)


def _model_registry_replay_index(
    state: dict[str, Any],
    plan: AnalysisPlan,
    historical_registry: list[dict[str, Any]],
) -> int | None:
    """Earliest successful model-producing step that must be re-executed.

    Only a contiguous successful prefix can be reused.  If a model-producing
    step is in that prefix, its historical registry entry cannot authorize a
    joblib load in this process, so replay starts there.
    """
    if not historical_registry:
        return None
    raw_steps = state.get("steps") or {}
    first_uncommitted = len(plan.steps)
    for index, step in enumerate(plan.steps):
        record = raw_steps.get(step.step_id) or {}
        if record.get("status") != "success":
            first_uncommitted = index
            break
    for index, step in enumerate(plan.steps):
        if index >= first_uncommitted:
            break
        record = raw_steps.get(step.step_id) or {}
        if step.capability in _MODEL_PRODUCING_CAPABILITIES and record.get("status") == "success":
            return index
    return None


def _reset_steps_from(state: dict[str, Any], plan: AnalysisPlan, index: int) -> None:
    """Drop committed state from one step onward so it is genuinely re-run."""
    raw_steps = state.setdefault("steps", {})
    checkpoints = state.setdefault("checkpoints", {})
    artifacts = state.setdefault("artifacts", {})
    for later in plan.steps[index:]:
        record = raw_steps.get(later.step_id)
        if isinstance(record, dict):
            record.update(
                {
                    "status": "pending",
                    "started_at": "",
                    "ended_at": "",
                    "elapsed_ms": 0.0,
                    "error": "",
                    "warnings": [],
                    "metrics": {},
                    "outputs": {},
                }
            )
        checkpoints.pop(later.step_id, None)
        for key in [key for key in artifacts if key.startswith(f"{later.step_id}.")]:
            artifacts.pop(key, None)
    state["phase"] = "running"
    state["updated_at"] = utc_now()


def _verified_model_path(ctx: RunContext, raw: Any) -> Path:
    """Resolve a model path that the current run may register as trusted."""
    candidate = Path(str(raw)).expanduser()
    if candidate.is_symlink():
        raise OrchestrationError("model path is a symbolic link")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise OrchestrationError(f"model file is unavailable: {candidate}") from exc
    if resolved.is_symlink() or not resolved.is_file():
        raise OrchestrationError("model path is not a regular file")
    if resolved.suffix.lower() not in _SAFE_MODEL_SUFFIXES:
        raise OrchestrationError(
            f"model suffix is not allowed (expected {sorted(_SAFE_MODEL_SUFFIXES)})"
        )
    workdir = Path(ctx.workdir).expanduser().resolve()
    models_dir = (workdir / "models").resolve()
    if not models_dir.is_relative_to(workdir):
        raise OrchestrationError("run models directory resolves outside the run")
    if resolved.parent != models_dir:
        raise OrchestrationError("model file is not directly inside this run's models directory")
    if not resolved.name.startswith(f"{ctx.run_id}_"):
        raise OrchestrationError("model file name does not belong to this run")
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        raise OrchestrationError(f"cannot stat model file: {exc}") from exc
    if size <= 0:
        raise OrchestrationError("model file is empty")
    return resolved


def _register_model_outputs(
    ctx: RunContext, step: Any, result: ModuleResult
) -> tuple[list[dict[str, Any]], list[str]]:
    """Register real model paths returned by a built-in training capability."""
    if step.capability not in _MODEL_PRODUCING_CAPABILITIES:
        return [], []
    registry = ctx.metadata.setdefault(MODEL_REGISTRY_KEY, [])
    if not isinstance(registry, list):
        registry = []
        ctx.metadata[MODEL_REGISTRY_KEY] = registry
    registered: list[dict[str, Any]] = []
    problems: list[str] = []
    for port, value in result.outputs.items():
        if not isinstance(value, ModelResult):
            continue
        metadata = value.metadata if isinstance(value.metadata, dict) else {}
        raw = metadata.get("model_path")
        if not raw:
            continue
        try:
            resolved = _verified_model_path(ctx, raw)
        except OrchestrationError as exc:
            problems.append(
                f"{step.step_id}: model artifact not registered ({port}): {exc}"
            )
            continue
        entry = {
            "path": str(resolved),
            "run_id": ctx.run_id,
            "step_id": step.step_id,
            "capability": step.capability,
            "port": port,
            "source": "orchestrator",
            "registered_at": utc_now(),
            "sha256": "sha256:" + file_sha256(resolved),
            "bytes": resolved.stat().st_size,
        }
        if not any(
            existing.get("path") == entry["path"]
            and existing.get("step_id") == entry["step_id"]
            for existing in registry
            if isinstance(existing, dict)
        ):
            registry.append(entry)
            registered.append(entry)
    return registered, problems


def _signals_for(plan: AnalysisPlan, dataset: LoadedDataset):
    by_id = {s.signal_id: s for s in dataset.signals}
    result = []
    for decision in plan.identification.streams:
        signal = by_id.get(decision.signal_id)
        if signal is not None:
            result.append(signal)
    return result or list(dataset.signals)


def _resolve_inputs(
    inputs: dict[str, str],
    signals_by_id: dict[str, Any],
    store: ArtifactStore,
    allow_missing: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    resolved: dict[str, Any] = {}
    missing: list[str] = []
    for port, ref in inputs.items():
        if ref.startswith("source:"):
            signal_id = ref.split(":", 1)[1]
            if signal_id not in signals_by_id:
                raise OrchestrationError(f"unknown source signal: {signal_id}")
            resolved[port] = signals_by_id[signal_id]
            continue
        if "." not in ref:
            raise OrchestrationError(f"malformed input ref: {ref}")
        step_id, output_port = ref.split(".", 1)
        key = f"{step_id}.{output_port}"
        try:
            resolved[port] = store.get(key)
        except KeyError as exc:
            if allow_missing:
                missing.append(key)
                continue
            raise MissingArtifact(key) from exc
    return resolved, missing


def _can_passthrough(step, inputs) -> bool:
    return "signal" in inputs and any(port == "signal" for port in step.inputs)


def _environment() -> dict[str, Any]:
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "executable": sys.executable,
    }
    for package in ("numpy", "scipy", "sklearn", "matplotlib", "yaml"):
        try:
            module = __import__(package)
            env[package] = getattr(module, "__version__", "unknown")
        except Exception:
            env[package] = "not installed"
    return env


def _delivery_state(status: str, ctx: RunContext) -> tuple[str, list[str]]:
    delivery = ctx.metadata.get("delivery") or {}
    delivery_status = str(
        delivery.get("status")
        or ("partial" if status == "degraded" else "complete" if status == "success" else "incomplete")
    )
    delivery_reasons = list(delivery.get("reasons") or [])
    # A late report write/export failure must never retain an earlier
    # "complete" delivery value set during rendering.
    if status == "failed":
        delivery_status = "incomplete"
        failed = [str(capability) for capability in (ctx.metadata.get("failed_capabilities") or [])]
        failure_reason = (
            f"execution failed: {', '.join(failed)}; required analysis/report artifacts are incomplete"
            if failed
            else "execution failed; required analysis/report artifacts are incomplete"
        )
        # Keep the report's concrete reason when it already records the failure;
        # otherwise the manifest/results would still read like a partial run.
        if not delivery_reasons:
            delivery_reasons = [failure_reason]
        elif not any("fail" in reason.lower() for reason in delivery_reasons):
            delivery_reasons.insert(0, failure_reason)
    return delivery_status, delivery_reasons


def _results_payload(
    manifest: RunManifest,
    store: ArtifactStore,
    model_registry: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": manifest.run_id,
        "status": manifest.status,
        "delivery_status": manifest.delivery_status,
        "delivery_reasons": manifest.delivery_reasons,
        "provenance_sha256": manifest.provenance_sha256,
        "provenance": manifest.provenance,
        "plan_id": manifest.plan.plan_id,
        "ruleset": {
            "version": manifest.plan.ruleset_version,
            "hash": manifest.plan.ruleset_hash,
        },
        "outputs": manifest.outputs,
        "trusted_models": list(model_registry or []),
        "artifacts": {ref.key: ref.summary for ref in store.refs()},
        "steps": [
            {
                "step_id": record.step_id,
                "capability": record.capability,
                "status": record.status,
                "elapsed_ms": record.elapsed_ms,
                "metrics": record.metrics,
                "warnings": record.warnings,
            }
            for record in manifest.steps
        ],
        "notes": manifest.notes,
    }
