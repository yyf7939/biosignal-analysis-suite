"""End-to-end orchestration: ingest -> identify -> select -> execute -> report."""

from __future__ import annotations

import platform
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .figure_rules import capture
from .artifacts import ArtifactStore, EventLogger
from .contracts import (
    AnalysisPlan,
    AnalysisRequest,
    ModuleResult,
    ModelResult,
    RunContext,
    RunManifest,
    SkipStep,
    StepRecord,
    StreamDecision,
    utc_now,
)
from .identification import identify, split_signal_by_group
from .ingest import LoadedDataset, load_request
from .intents import INTENT_MAP, resolve_intents
from .planner import MethodSelector
from .provenance import collect_run_provenance
from .registry import CapabilityRegistry, get_registry
from .rules.engine import RuleEngine, RuleEffectSet, SelectionContext
from .rules.store import RuleStore, RulesetSnapshot


class OrchestrationError(RuntimeError):
    pass


class AmbiguousModalityError(OrchestrationError):
    pass


class MissingArtifact(OrchestrationError):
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


class Orchestrator:
    def __init__(
        self,
        registry: CapabilityRegistry | None = None,
        rule_store: RuleStore | None = None,
    ) -> None:
        self.registry = registry or get_registry()
        self.rule_store = rule_store or RuleStore()

    def plan_only(self, request: AnalysisRequest, run_id: str | None = None) -> tuple[AnalysisPlan, LoadedDataset, dict[str, RuleEffectSet]]:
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
        task_hint = request.metadata.get("task") or request.metadata.get("bids_task")
        if task_hint:
            hints.append(str(task_hint))
        for signal in signals:
            signal_task = (getattr(signal, "metadata", {}) or {}).get("task")
            if signal_task:
                hints.append(str(signal_task))
        intents = resolve_intents(request.goal, [s.modality for s in signals], hints)
        snapshot = self.rule_store.load_active()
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
            effects_by_signal[signal.signal_id] = RuleEngine(snapshot, self.rule_store).evaluate(context)
        selector = MethodSelector(self.registry, snapshot, effects_by_signal)
        plan = selector.select(request, identification, intents, {s.signal_id: s for s in signals})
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
    ) -> RunResult:
        started = time.time()
        started_at = utc_now()
        run_id = run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}_{np.random.default_rng().integers(1000, 9999)}"
        trusted_inputs = _normalise_trusted_model_inputs(trusted_model_paths)
        workdir = Path(workdir or Path("runs") / run_id)
        workdir.mkdir(parents=True, exist_ok=True)
        plan, dataset, _effects = self.plan_only(request, run_id=run_id)
        snapshot = self.rule_store.load_active()
        provenance, provenance_sha256 = collect_run_provenance(
            request,
            dataset,
            snapshot.version,
            snapshot.hash,
        )
        logger = EventLogger(workdir)
        store = ArtifactStore(workdir)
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
        # Trust is carried only in the run context created here; request
        # metadata is external input and is never promoted to a trust source.
        ctx.metadata[TRUSTED_MODEL_INPUTS_KEY] = trusted_inputs
        ctx.metadata[MODEL_REGISTRY_KEY] = []
        for signal in dataset.signals:
            chosen = next((s for s in _signals_for(plan, dataset) if s.signal_id == signal.signal_id), None)
        signals_by_id = {s.signal_id: s for s in _signals_for(plan, dataset)}
        ctx.log("run.start", run_id=run_id, plan_id=plan.plan_id, ruleset=snapshot.version)
        logger.log("run.start", run_id=run_id, plan_id=plan.plan_id)

        records: dict[str, StepRecord] = {
            step.step_id: StepRecord(step_id=step.step_id, capability=step.capability, status="pending")
            for step in plan.steps
        }
        status = "success"
        degraded = False
        ctx.metadata["executed_capabilities"] = []
        ctx.metadata["executed_step_ids"] = []
        ctx.metadata["skipped_capabilities"] = []
        ctx.metadata["failed_capabilities"] = []
        notes = list(plan.warnings)
        for step in plan.steps:
            record = records[step.step_id]
            record.status = "running"
            record.started_at = utc_now()
            t0 = time.time()
            try:
                inputs, missing = _resolve_inputs(
                    step.inputs,
                    signals_by_id,
                    store,
                    allow_missing=step.capability == "bundle.collect",
                )
                if missing:
                    degraded = True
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
                record.outputs = {
                    port: (value.summary() if hasattr(value, "summary") else type(value).__name__)
                    for port, value in result.outputs.items()
                }
                notes.extend(f"{step.step_id}: {w}" for w in result.warnings)
                _registered, registration_problems = _register_model_outputs(ctx, step, result)
                notes.extend(registration_problems)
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
                    notes.append(f"{step.step_id}: skipped ({exc})")
                else:
                    record.status = "failed"
                    record.error = str(exc)
                    status = "failed"
                    notes.append(f"{step.step_id}: failed ({exc})")
                    if fail_fast:
                        break
            except MissingArtifact as exc:
                # A skipped/failed upstream step can legitimately remove an
                # artifact.  Do not manufacture a cascade of identical
                # "artifact not found" failures; mark the branch degraded and
                # let bundle.collect continue with the artifacts that exist.
                record.status = "skipped"
                record.error = str(exc)
                record.warnings = ["skipped: upstream artifact missing"]
                degraded = True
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
                logger.log("step.end", step_id=step.step_id, capability=step.capability, status=record.status, ms=record.elapsed_ms)

        ended = time.time()
        if status == "success" and degraded:
            status = "degraded"
        delivery_status, delivery_reasons = _delivery_state(status, ctx)
        manifest = RunManifest(
            run_id=run_id,
            request=request,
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
        store.write_json(
            "model_registry.json",
            {
                "run_id": run_id,
                "models": model_registry,
                "trusted_inputs": trusted_inputs,
            },
        )
        store.write_json("results.json", _results_payload(manifest, store, model_registry))
        store.write_json("manifest.json", manifest.to_dict())
        logger.log("run.end", status=status, elapsed_ms=manifest.elapsed_ms)
        ctx.log("run.end", status=status)
        return RunResult(
            manifest=manifest,
            store=store,
            plan=plan,
            workdir=workdir,
            warnings=notes,
            model_registry=model_registry,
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
