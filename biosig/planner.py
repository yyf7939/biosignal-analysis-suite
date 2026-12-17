"""Method selection and plan composition.

Templates are *candidate recipes*, not hard-coded pipelines.  The selector:
1. applies rule effects (preferences, parameters, required/forbidden steps);
2. instantiates templates per signal/intent;
3. de-duplicates shared preprocessing;
4. adds a reporting sink;
5. validates the DAG and protected invariants (QC present, no cyclic refs).

Only this module writes an ``AnalysisPlan``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .contracts import (
    AnalysisPlan,
    AnalysisRequest,
    IdentificationResult,
    IntentMatch,
    IntentResolution,
    RuleTraceEntry,
    StepSpec,
    jsonable,
)
from .intents import INTENT_MAP, Intent
from .registry import CapabilityRegistry
from .rules.engine import RuleEffectSet
from .rules.store import RulesetSnapshot

PROTECTED = {"qc.signal_quality"}


class PlanError(RuntimeError):
    pass


@dataclass
class BuildContext:
    request: AnalysisRequest
    signal: Any
    decision: Any
    intent: Intent
    effects: RuleEffectSet
    builder: "PlanBuilder"


class PlanBuilder:
    def __init__(
        self,
        request: AnalysisRequest,
        registry: CapabilityRegistry,
        effects: RuleEffectSet,
        ruleset: RulesetSnapshot,
    ) -> None:
        self.request = request
        self.registry = registry
        self.effects = effects
        self.ruleset = ruleset
        self.steps: list[StepSpec] = []
        self._by_dedupe: dict[str, str] = {}
        self._by_id: dict[str, StepSpec] = {}
        self.outputs: dict[str, str] = {}
        self.warnings: list[str] = []
        self.rationale: list[str] = []
        self.slots: dict[str, list[str]] = {}
        self.current_effects: RuleEffectSet = effects
        self._counter = 0

    def allowed(self, capability: str) -> bool:
        if capability in self.current_effects.forbid:
            self.warnings.append(f"{capability} 被规则禁止，未加入计划")
            return False
        if capability in PROTECTED and capability in self.current_effects.forbid:
            raise PlanError(f"protected capability cannot be forbidden: {capability}")
        return True

    def add(
        self,
        capability: str,
        inputs: Mapping[str, str],
        params: Mapping[str, Any] | None = None,
        reason: str = "",
        optional: bool = False,
        dedupe_key: str | None = None,
        rule_ids: Iterable[str] = (),
    ) -> str | None:
        if not self.allowed(capability):
            return None
        if not self.registry.has(capability):
            raise PlanError(f"capability not registered: {capability}")
        spec = self.registry.spec(capability)
        merged = dict(params or {})
        if capability in self.current_effects.params:
            merged.update(self.current_effects.params[capability])
        if any(ref is None for ref in inputs.values()):
            if optional:
                self.warnings.append(f"{capability}: 上游步骤缺失，跳过可选步骤")
                return None
            raise PlanError(f"{capability}: required input is missing")
        key = dedupe_key or json.dumps(
            {"cap": capability, "inputs": dict(inputs), "params": merged}, sort_keys=True, default=str
        )
        if key in self._by_dedupe:
            return self._by_dedupe[key]
        self._counter += 1
        step_id = f"{_slug(self.request.request_id)}_{_slug(capability)}_{self._counter:02d}"
        step = StepSpec(
            step_id=step_id,
            capability=capability,
            inputs=dict(inputs),
            params=merged,
            reason=reason,
            optional=optional,
            dedupe_key=key,
            rule_ids=[r for r in rule_ids if r],
        )
        self.steps.append(step)
        self._by_id[step_id] = step
        self._by_dedupe[key] = step_id
        self.slots.setdefault(capability, []).append(step_id)
        return step_id

    def output(self, name: str, step_id: str | None, port: str) -> None:
        if step_id:
            self.outputs[name] = f"{step_id}.{port}"

    def ref(self, step_id: str | None, port: str) -> str | None:
        return f"{step_id}.{port}" if step_id else None

    def finalize(self) -> None:
        self._ensure_required()
        self._validate_refs()
        self._validate_protected()
        self._topological()

    def _ensure_required(self) -> None:
        for item in self.effects.require:
            cap = item["capability"]
            if cap in self.slots:
                for step_id in self.slots[cap]:
                    self._by_id[step_id].params.update(item.get("params", {}))
                continue
            self.warnings.append(
                f"规则要求 {cap}，但当前模板没有对应槽位；已记录为未满足要求（不会静默忽略）"
            )

    def _validate_refs(self) -> None:
        for step in self.steps:
            spec = self.registry.spec(step.capability)
            for input_name, ref in step.inputs.items():
                if input_name not in spec.input_ports and not spec.variadic_inputs:
                    raise PlanError(f"{step.step_id}: undeclared input port '{input_name}'")
                if ref.startswith("source:"):
                    continue
                if "." not in ref:
                    raise PlanError(f"{step.step_id}: malformed input ref '{ref}'")
                producer, port = ref.split(".", 1)
                if producer not in self._by_id:
                    raise PlanError(f"{step.step_id}: unknown producer '{producer}'")
                producer_spec = self.registry.spec(self._by_id[producer].capability)
                if port not in producer_spec.output_ports:
                    raise PlanError(f"{step.step_id}: producer {producer} has no port '{port}'")

    def _validate_protected(self) -> None:
        has_qc = any(step.capability == "qc.signal_quality" for step in self.steps)
        if not has_qc:
            raise PlanError("plan violates hard invariant: qc.signal_quality must be present")
        for step in self.steps:
            if step.capability in PROTECTED and step.optional:
                raise PlanError(f"protected step cannot be optional: {step.capability}")

    def _topological(self) -> None:
        graph: dict[str, set[str]] = {step.step_id: set() for step in self.steps}
        for step in self.steps:
            for ref in step.inputs.values():
                if ref.startswith("source:"):
                    continue
                producer = ref.split(".", 1)[0]
                graph[step.step_id].add(producer)
        state: dict[str, int] = {}

        def visit(node: str, stack: list[str]) -> None:
            mark = state.get(node, 0)
            if mark == 1:
                raise PlanError("plan contains a cycle: " + " -> ".join(stack + [node]))
            if mark == 2:
                return
            state[node] = 1
            for dep in graph[node]:
                visit(dep, stack + [node])
            state[node] = 2

        for node in graph:
            visit(node, [])
        # Stable topological order: dependencies first, original order otherwise.
        ordered: list[StepSpec] = []
        visited: set[str] = set()

        def emit(node: str) -> None:
            if node in visited:
                return
            for dep in sorted(graph[node]):
                emit(dep)
            visited.add(node)
            ordered.append(self._by_id[node])

        for step in self.steps:
            emit(step.step_id)
        self.steps = ordered


def _slug(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return text[:32] or "x"


def _merge_params(base: Mapping[str, Any], effects: RuleEffectSet, cap: str) -> dict[str, Any]:
    merged = dict(base)
    merged.update(effects.params.get(cap, {}))
    return merged


def _effect_rule_ids(effects: RuleEffectSet, capability: str) -> list[str]:
    rule_ids = []
    for entry in effects.trace:
        if entry.action not in {"applied", "conflicted"}:
            continue
        if any(e.get("capability") == capability for e in entry.effects if isinstance(e, dict)):
            rule_ids.append(entry.rule_id)
    return rule_ids


def _has_rule(effects: RuleEffectSet, capability: str) -> bool:
    return any(item["capability"] == capability for item in effects.require)


def _pick_channels(signal: Any, preferred: Iterable[str], n: int = 2) -> list[str]:
    selected = [c for c in preferred if c in signal.ch_names]
    if len(selected) < n:
        for name in signal.ch_names:
            if name not in selected:
                selected.append(name)
            if len(selected) >= n:
                break
    return selected[:n]


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------


def _line_notch_freq(signal: Any) -> float | None:
    """Choose a line-noise notch that is safely below Nyquist.

    Sleep-EDF/EEG files at 100 Hz have Nyquist 50 Hz, so a 50 Hz notch is
    invalid.  Skip the notch rather than failing the entire plan.
    """
    nyq = float(signal.sfreq) / 2.0
    for freq in (50.0, 60.0):
        if freq <= 0.85 * nyq:
            return freq
    return None


def add_eeg_preprocess(b: PlanBuilder, signal: Any, decision: Any) -> tuple[str, str]:
    """Return (last_signal_step, quality_step)."""
    sig_id = signal.signal_id
    line_notch = _line_notch_freq(signal)
    qc = b.add(
        "qc.signal_quality",
        {"signal": f"source:{sig_id}"},
        {"line_freq": 50.0},
        reason="所有模态先做质量评估，质量报告决定伪迹策略与坏道处理",
        rule_ids=_effect_rule_ids(b.effects, "qc.signal_quality"),
    )
    if qc is None:
        raise PlanError("QC step is required")
    last = qc
    band = b.add(
        "filter.bandpass",
        {"signal": b.ref(last, "signal")},
        {"l_freq": 0.5, "h_freq": min(45.0, 0.45 * signal.sfreq), "order": 4},
        reason="保留 0.5–45 Hz 的脑电主频段，抑制漂移与高频噪声",
        rule_ids=_effect_rule_ids(b.effects, "filter.bandpass"),
    )
    if band:
        last = band
    needs_notch = (
        line_notch is not None
        and (
            _has_rule(b.effects, "filter.notch")
            or float(decision.quality.get("line_noise_ratio", 0.0)) >= 0.05
            or True  # a 50/60 Hz notch is cheap and safe for EEG; kept explicit in the plan
        )
    )
    if needs_notch:
        notch = b.add(
            "filter.notch",
            {"signal": b.ref(last, "signal")},
            {"freq": line_notch, "q": 30.0},
            reason="工频陷波；是否启用记录在计划中，不做隐式处理",
            rule_ids=_effect_rule_ids(b.effects, "filter.notch"),
        )
        if notch:
            last = notch
    ref = b.add(
        "preprocess.reference",
        {"signal": b.ref(last, "signal")},
        {"method": "average"},
        reason="平均参考减少参考电极引入的公共成分",
        rule_ids=_effect_rule_ids(b.effects, "preprocess.reference"),
    )
    if ref:
        last = ref
    use_ica = signal.n_channels >= 6 and "artifact.ica" not in b.effects.avoid
    if use_ica:
        ica = b.add(
            "artifact.ica",
            {"signal": b.ref(last, "signal")},
            {"n_components": max(2, signal.n_channels - 1), "max_iter": 1000, "remove_kurtosis": 5.0, "max_remove": 2},
            reason="ICA 去眼电/肌电等大幅伪迹；无参考导联时按峰度与相关性筛选成分",
            rule_ids=_effect_rule_ids(b.effects, "artifact.ica"),
        )
        if ica:
            last = ica
    else:
        reg = b.add(
            "artifact.regression",
            {"signal": b.ref(last, "signal")},
            {"reference_channels": [], "mode": "auto"},
            reason="通道数不足或规则禁用 ICA 时，退化为参考回归/保守处理",
            optional=True,
            rule_ids=_effect_rule_ids(b.effects, "artifact.regression"),
        )
        if reg:
            last = reg
    return last, qc


def add_emg_preprocess(b: PlanBuilder, signal: Any, decision: Any) -> tuple[str, str]:
    sig_id = signal.signal_id
    qc = b.add(
        "qc.signal_quality",
        {"signal": f"source:{sig_id}"},
        {"line_freq": 50.0},
        reason="肌电先检查饱和、平线与工频噪声",
        rule_ids=_effect_rule_ids(b.effects, "qc.signal_quality"),
    )
    if qc is None:
        raise PlanError("QC step is required")
    last = qc
    band = b.add(
        "filter.bandpass",
        {"signal": b.ref(last, "signal")},
        {"l_freq": 20.0, "h_freq": min(450.0, 0.45 * signal.sfreq), "order": 4},
        reason="保留肌电主能量频段，抑制运动伪迹与基线漂移",
        rule_ids=_effect_rule_ids(b.effects, "filter.bandpass"),
    )
    if band:
        last = band
    line_notch = _line_notch_freq(signal)
    if line_notch is not None:
        notch = b.add(
            "filter.notch",
            {"signal": b.ref(last, "signal")},
            {"freq": line_notch, "q": 30.0},
            reason="工频陷波",
            rule_ids=_effect_rule_ids(b.effects, "filter.notch"),
        )
        if notch:
            last = notch
    return last, qc


def add_ecg_preprocess(b: PlanBuilder, signal: Any, decision: Any) -> tuple[str, str]:
    sig_id = signal.signal_id
    qc = b.add(
        "qc.signal_quality",
        {"signal": f"source:{sig_id}"},
        {"line_freq": 50.0},
        reason="心电先检查导联脱落、饱和与基线漂移",
        rule_ids=_effect_rule_ids(b.effects, "qc.signal_quality"),
    )
    if qc is None:
        raise PlanError("QC step is required")
    last = qc
    band = b.add(
        "filter.bandpass",
        {"signal": b.ref(last, "signal")},
        {"l_freq": 0.5, "h_freq": min(40.0, 0.45 * signal.sfreq), "order": 4},
        reason="保留 QRS 与 T 波形态，抑制基线漂移和高频噪声",
        rule_ids=_effect_rule_ids(b.effects, "filter.bandpass"),
    )
    if band:
        last = band
    line_notch = _line_notch_freq(signal)
    if line_notch is not None:
        notch = b.add(
            "filter.notch",
            {"signal": b.ref(last, "signal")},
            {"freq": line_notch, "q": 30.0},
            reason="工频陷波；R 峰检测前保持形态",
            rule_ids=_effect_rule_ids(b.effects, "filter.notch"),
        )
        if notch:
            last = notch
    return last, qc


def _preprocess(b: PlanBuilder, signal: Any, decision: Any) -> tuple[str, str]:
    if signal.modality == "EEG":
        return add_eeg_preprocess(b, signal, decision)
    if signal.modality == "EMG":
        return add_emg_preprocess(b, signal, decision)
    if signal.modality == "ECG":
        return add_ecg_preprocess(b, signal, decision)
    raise PlanError(f"no preprocessing template for modality {signal.modality}")


def _epoch_events(b: PlanBuilder, signal: Any, last: str, intent: Intent) -> str | None:
    cfg = dict((b.request.metadata or {}).get("epoch", {}) or {})
    durations = [float(e.duration) for e in getattr(signal, "events", []) if float(e.duration or 0) > 0]
    event_duration = max(durations) if durations else 2.0
    tmin = float(cfg.get("tmin", -0.2))
    tmax = float(cfg.get("tmax", min(4.0, max(0.5, event_duration))))
    baseline = list(cfg.get("baseline", [-0.2, 0.0]))
    if "reject_uv" in cfg:
        reject_uv = float(cfg["reject_uv"])
    else:
        # Data-driven starting point: 2x the median channel peak-to-peak
        # amplitude, with a floor of 150 uV.  Peak-to-peak is the quantity the
        # epoch rejector uses, so this adapts to the recording rather than a
        # fixed 150 uV that rejects every epoch of a 64-channel EEG file.
        channel_ptp = np.ptp(np.asarray(signal.data, dtype=float), axis=1)
        robust = 2.0 * float(np.nanmedian(channel_ptp)) if channel_ptp.size else 0.0
        reject_uv = max(150.0, round(robust, 1))
    epochs = b.add(
        "epoch.events",
        {"signal": b.ref(last, "signal")},
        {
            "tmin": tmin,
            "tmax": tmax,
            "baseline": baseline,
            "reject_uv": reject_uv,
            "label_map": dict(cfg.get("label_map", {})),
        },
        reason=(
            "按事件锁时分段；窗口和拒绝阈值来自请求/事件时长/通道幅值，"
            "基线校正与幅值拒绝在同一步完成，避免后续统计受伪迹主导"
        ),
        rule_ids=_effect_rule_ids(b.effects, "epoch.events"),
    )
    return epochs


def _epoch_fixed(b: PlanBuilder, signal: Any, last: str, window_s: float = 2.0) -> str | None:
    return b.add(
        "epoch.fixed",
        {"signal": b.ref(last, "signal")},
        {"window_s": window_s, "overlap": 0.0},
        reason="连续信号按固定窗分段，供连接/时频/统计使用",
        rule_ids=_effect_rule_ids(b.effects, "epoch.fixed"),
    )


def _add_eeg_features(b: PlanBuilder, epochs: str | None, signal: Any) -> tuple[str | None, str | None]:
    if not epochs:
        return None, None
    spectral = b.add(
        "feature.spectral",
        {"epochs": b.ref(epochs, "epochs")},
        {
            "bands": {
                "delta": [0.5, 4.0],
                "theta": [4.0, 8.0],
                "alpha": [8.0, 13.0],
                "beta": [13.0, 30.0],
                "gamma": [30.0, min(45.0, 0.45 * signal.sfreq)],
            },
            "relative": True,
            "include_median_freq": False,
        },
        reason="按频段提取功率特征，作为分类/统计的可解释输入",
        rule_ids=_effect_rule_ids(b.effects, "feature.spectral"),
    )
    time_domain = b.add(
        "feature.time_domain",
        {"epochs": b.ref(epochs, "epochs")},
        {"include_hjorth": True, "include_entropy": True},
        reason="补充时域/复杂度特征，覆盖频谱特征看不到的波形差异",
        rule_ids=_effect_rule_ids(b.effects, "feature.time_domain"),
    )
    merged = None
    if spectral and time_domain:
        merged = b.add(
            "feature.merge",
            {"left": b.ref(spectral, "features"), "right": b.ref(time_domain, "features")},
            {"prefix": ""},
            reason="合并特征块，保留列名以便解释",
            rule_ids=_effect_rule_ids(b.effects, "feature.merge"),
        )
    return merged or spectral or time_domain, spectral


def _add_cohort_model(builder: PlanBuilder, request: AnalysisRequest) -> None:
    feature_steps = builder.slots.get("feature.emg_fatigue", [])
    if len(feature_steps) < 3:
        builder.warnings.append("cohort model skipped: fewer than 3 EMG fatigue feature sets")
        return
    inputs = {f"set_{i}": f"{step_id}.features" for i, step_id in enumerate(feature_steps)}
    model = builder.add(
        "ml.train_eval",
        inputs,
        {
            "cohort": True,
            "labels_path": request.metadata.get("cohort_labels_path", ""),
            "label_column": request.metadata.get("cohort_label_column", "BBS Score"),
            "task": "auto",
            "mode": "compare",
            "model": "ridge",
            "cv": 5,
            "scale": True,
            "random_state": request.seed,
        },
        reason="受试者级 BBS 回归：M3 汇总各信号疲劳特征，ml.train_eval 在 CV 内聚合/建模；真实标签来自 Demographics.xlsx",
        rule_ids=_effect_rule_ids(builder.current_effects, "ml.train_eval"),
    )
    if not model:
        return
    builder.add(
        "explain.attribution",
        {"features": builder.ref(model, "features"), "model": builder.ref(model, "model")},
        {"n_repeats": 3, "random_state": request.seed},
        reason="受试者级特征的置换归因；高冗余时显式回退单变量分数",
        optional=True,
        rule_ids=_effect_rule_ids(builder.current_effects, "explain.attribution"),
    )
    builder.add(
        "viz.feature_importance",
        {"model": builder.ref(model, "model")},
        {"top_n": 20},
        reason="展示与 BBS 相关的特征排序",
        optional=True,
        rule_ids=_effect_rule_ids(builder.current_effects, "viz.feature_importance"),
    )
    builder.output("cohort_model", model, "model")


def _add_report_sink(b: PlanBuilder, signal_ids: list[str]) -> str | None:
    """Collect all terminal result ports into a bundle and export one report."""
    terminal_kinds = {
        "figure",
        "stats",
        "model",
        "connectivity",
        "causal",
        "spectral",
        "tfr",
        "report",
        "quality",
        "source",
        "sleep",
        "seizure",
        "delineation",
        "aami",
        "attribution",
        "compliance",
    }
    refs: dict[str, str] = {}
    for step in b.steps:
        spec = b.registry.spec(step.capability)
        if spec.stage in {"qc", "viz", "stats", "ml", "dl", "timefreq", "causal", "feature", "source", "explain"}:
            for port, port_spec in spec.output_ports.items():
                if port_spec.kind in terminal_kinds:
                    refs[f"{step.step_id}_{port}"] = f"{step.step_id}.{port}"
    if not refs:
        return None
    bundle = b.add(
        "bundle.collect",
        refs,
        {"label": "run_bundle"},
        reason="汇总本次运行的全部图表、统计与模型结果",
        optional=True,
    )
    if not bundle:
        return None
    report = b.add(
        "report.export",
        {"bundle": b.ref(bundle, "bundle")},
        {
            "title": "生理信号分析报告",
            "sections": ["quality", "methods", "results", "statistics", "provenance", "disclaimer"],
            "include_figures": True,
        },
        reason="生成可审计的 Markdown + HTML 报告，附方法、统计与规则版本",
        optional=False,
    )
    if report:
        b.output("report", report, "report")
    return report


# ---------------------------------------------------------------------------
# Intent templates
# ---------------------------------------------------------------------------


def build_eeg_resting(b: BuildContext, last: str) -> None:
    signal = b.signal
    tf = b.builder.add(
        "tf.welch",
        {"signal": b.builder.ref(last, "signal")},
        {"nperseg": min(1024, max(128, signal.n_samples // 8)), "window": "hann"},
        reason="Welch PSD 估计静息态功率谱",
        rule_ids=_effect_rule_ids(b.effects, "tf.welch"),
    )
    if tf:
        b.builder.add(
            "viz.psd",
            {"spectral": b.builder.ref(tf, "spectral")},
            {"max_channels": 8, "logx": False, "name": signal.signal_id},
            reason="展示各通道 PSD",
            rule_ids=_effect_rule_ids(b.effects, "viz.psd"),
        )
        b.builder.add(
            "viz.topomap",
            {"spectral": b.builder.ref(tf, "spectral")},
            {"band": "alpha", "title": "Alpha 功率地形图", "name": signal.signal_id},
            reason="展示 alpha 功率空间分布",
            optional=True,
            rule_ids=_effect_rule_ids(b.effects, "viz.topomap"),
        )
        b.builder.output(f"{signal.signal_id}.spectral", tf, "spectral")


def build_eeg_connectivity(b: BuildContext, last: str) -> None:
    signal = b.signal
    epochs = _epoch_fixed(b.builder, signal, last, window_s=2.0)
    if not epochs:
        return
    conn = b.builder.add(
        "feature.connectivity",
        {"epochs": b.builder.ref(epochs, "epochs")},
        {"method": "wpli", "band": [8.0, 13.0]},
        reason="用 wPLI 估计 alpha 频段功能连接，对容积传导更稳健",
        rule_ids=_effect_rule_ids(b.effects, "feature.connectivity"),
    )
    if conn:
        b.builder.add(
            "viz.connectivity",
            {"connectivity": b.builder.ref(conn, "connectivity")},
            {"title": "Alpha 频段 wPLI 连接矩阵"},
            reason="展示连接矩阵与网络强度",
            rule_ids=_effect_rule_ids(b.effects, "viz.connectivity"),
        )
        b.builder.output(f"{signal.signal_id}.connectivity", conn, "connectivity")


def build_eeg_causal(b: BuildContext, last: str) -> None:
    signal = b.signal
    epochs = _epoch_fixed(b.builder, signal, last, window_s=2.0)
    if not epochs:
        return
    channels = _pick_channels(signal, ["C3", "C4", "F3", "F4", "P3", "P4"], 2)
    causal = b.builder.add(
        "causal.granger",
        {"epochs": b.builder.ref(epochs, "epochs")},
        {"channels": channels, "maxlag": 5, "n_permutations": 200, "seed": b.request.seed},
        reason=f"对 {channels} 做 Granger 因果检验，输出方向矩阵与显著性",
        rule_ids=_effect_rule_ids(b.effects, "causal.granger"),
    )
    if causal:
        b.builder.add(
            "viz.causal",
            {"causal": b.builder.ref(causal, "causal")},
            {"title": f"Granger 因果：{'-'.join(channels)}"},
            reason="展示因果方向与强度",
            rule_ids=_effect_rule_ids(b.effects, "viz.causal"),
        )
        b.builder.output(f"{signal.signal_id}.causal", causal, "causal")


def build_eeg_motor_execution(b: BuildContext, last: str) -> None:
    """Motor execution shares the event-locked classification recipe.

    The intent remains distinct so reports and task labels do not call an
    execution dataset "motor imagery".
    """
    build_eeg_motor_imagery(b, last)


def build_eeg_motor_imagery(b: BuildContext, last: str) -> None:
    signal = b.signal
    # A PSD view is cheap and gives the report a frequency-domain anchor before
    # the supervised branch; it also exercises the time-frequency module.
    psd = b.builder.add(
        "tf.welch",
        {"signal": b.builder.ref(last, "signal")},
        {"nperseg": min(1024, max(128, signal.n_samples // 8)), "window": "hann"},
        reason="运动想象分析同时保留 PSD 概览，便于检查 alpha/mu 节律与工频残余",
        rule_ids=_effect_rule_ids(b.effects, "tf.welch"),
    )
    if psd:
        b.builder.add(
            "viz.psd",
            {"spectral": b.builder.ref(psd, "spectral")},
            {"max_channels": 8, "name": signal.signal_id},
            reason="展示各通道 PSD",
            rule_ids=_effect_rule_ids(b.effects, "viz.psd"),
        )
        b.builder.add(
            "feature.fooof",
            {"spectral": b.builder.ref(psd, "spectral")},
            {"freq_range": [1.0, min(45.0, signal.sfreq / 2)], "peak_threshold": 0.1},
            reason="分离 1/f 非周期成分与 alpha/mu 峰值",
            rule_ids=_effect_rule_ids(b.effects, "feature.fooof"),
        )
        b.builder.output(f"{signal.signal_id}.spectral", psd, "spectral")
    epochs = _epoch_events(b.builder, signal, last, b.intent)
    if not epochs:
        return
    features, _ = _add_eeg_features(b.builder, epochs, signal)
    if not features:
        return
    reduce_step = b.builder.add(
        "reduce.pca",
        {"features": b.builder.ref(features, "features")},
        {"n_components": 2, "whiten": False, "for_visualization": True},
        reason="仅用于无监督可视化；监督降维必须在交叉验证内部完成，避免泄漏",
        optional=True,
        rule_ids=_effect_rule_ids(b.effects, "reduce.pca"),
    )
    if reduce_step:
        b.builder.add(
            "viz.feature_scatter",
            {"features": b.builder.ref(reduce_step, "features")},
            {"title": "PCA 特征空间"},
            reason="展示类别在二维特征空间中的可分性",
            optional=True,
        )
    ml = b.builder.add(
        "ml.train_eval",
        {"features": b.builder.ref(features, "features")},
        {
            "task": "auto",
            "mode": "compare",
            "model": "logreg",
            "cv": 5,
            "dim_reduction": "pca",
            "n_components": 0.95,
            "scale": True,
            "random_state": b.request.seed,
        },
        reason="交叉验证评估分类性能；标准化/PCA 均放在 CV 内，防止泄漏",
        rule_ids=_effect_rule_ids(b.effects, "ml.train_eval"),
    )
    if ml:
        b.builder.add(
            "viz.confusion",
            {"model": b.builder.ref(ml, "model")},
            {"title": "运动想象分类混淆矩阵"},
            reason="展示分类错误结构",
            rule_ids=_effect_rule_ids(b.effects, "viz.confusion"),
        )
        b.builder.add(
            "viz.feature_importance",
            {"model": b.builder.ref(ml, "model")},
            {"top_n": 15},
            reason="展示对分类贡献最大的特征",
            optional=True,
            rule_ids=_effect_rule_ids(b.effects, "viz.feature_importance"),
        )
        b.builder.add(
            "explain.attribution",
            {"features": b.builder.ref(features, "features"), "model": b.builder.ref(ml, "model")},
            {"n_repeats": 3, "random_state": b.request.seed},
            reason="对已保存模型做置换归因，输出均值/稳定性，进入报告解释章节",
            optional=True,
            rule_ids=_effect_rule_ids(b.effects, "explain.attribution"),
        )
        b.builder.add(
            "viz.calibration",
            {"model": b.builder.ref(ml, "model")},
            {"n_bins": 8},
            reason="概率校准可靠性曲线；用于 TRIPOD 校准项",
            optional=True,
            rule_ids=_effect_rule_ids(b.effects, "viz.calibration"),
        )
        b.builder.output(f"{signal.signal_id}.model", ml, "model")
    spatial = b.builder.add(
        "ml.spatial_eval",
        {"epochs": b.builder.ref(epochs, "epochs")},
        {"method": "csp", "n_components": 4, "cv": 5, "classifier": "logreg", "random_state": b.request.seed},
        reason="在每折训练集内拟合 CSP，避免空间滤波泄漏",
        optional=True,
        rule_ids=_effect_rule_ids(b.effects, "ml.spatial_eval"),
    )
    if spatial:
        b.builder.output(f"{signal.signal_id}.csp_model", spatial, "model")
    dl_cnn = b.builder.add(
        "dl.cnn",
        {"epochs": b.builder.ref(epochs, "epochs")},
        {"n_times": 128, "n_filters": 8, "kernel": 9, "epochs": 15, "lr": 0.01, "cv": 5, "random_state": b.request.seed},
        reason="原始波形 1D CNN 基线；与手工特征模型互为对照",
        optional=True,
        rule_ids=_effect_rule_ids(b.effects, "dl.cnn"),
    )
    if dl_cnn:
        b.builder.output(f"{signal.signal_id}.cnn_model", dl_cnn, "model")
    dl = b.builder.add(
        "dl.train_eval",
        {"features": b.builder.ref(features, "features")},
        {
            "backend": "mlp_sklearn",
            "hidden_layer_sizes": [64, 32],
            "cv": 5,
            "max_iter": 800,
            "random_state": b.request.seed,
        },
        reason="用神经网络基线复核线性模型；深度学习适配器遵循同一 CV 契约",
        optional=True,
        rule_ids=_effect_rule_ids(b.effects, "dl.train_eval"),
    )
    if dl:
        b.builder.output(f"{signal.signal_id}.dl_model", dl, "model")
    stats = b.builder.add(
        "stats.permutation_test",
        {"features": b.builder.ref(features, "features")},
        {"n_permutations": 500, "correction": "fdr_bh", "paired": False, "seed": b.request.seed},
        reason="对每个特征做置换检验并做 FDR 校正，避免只报告分类精度",
        rule_ids=_effect_rule_ids(b.effects, "stats.permutation_test"),
    )
    if stats:
        b.builder.output(f"{signal.signal_id}.stats", stats, "stats")


def build_eeg_time_frequency(b: BuildContext, last: str) -> None:
    signal = b.signal
    epochs = _epoch_events(b.builder, signal, last, b.intent)
    if not epochs:
        return
    tfr = b.builder.add(
        "tf.ersp",
        {"epochs": b.builder.ref(epochs, "epochs")},
        {"freqs": [4.0, 8.0, 12.0, 20.0, 30.0], "baseline": [-0.2, 0.0], "method": "morlet"},
        reason="计算事件相关谱扰动（ERSP）",
        rule_ids=_effect_rule_ids(b.effects, "tf.ersp"),
    )
    if tfr:
        b.builder.add(
            "viz.tfr",
            {"tfr": b.builder.ref(tfr, "tfr")},
            {"title": "ERSP", "channel": signal.ch_names[0]},
            reason="展示时频功率变化",
            rule_ids=_effect_rule_ids(b.effects, "viz.tfr"),
        )
        b.builder.output(f"{signal.signal_id}.tfr", tfr, "tfr")


def build_eeg_erp(b: BuildContext, last: str) -> None:
    signal = b.signal
    epochs = _epoch_events(b.builder, signal, last, b.intent)
    if not epochs:
        return
    erp = b.builder.add(
        "feature.erp",
        {"epochs": b.builder.ref(epochs, "epochs")},
        {"window": [0.0, 0.8], "contrast": [1, 0]},
        reason="按标签平均得到 ERP 及差异波",
        rule_ids=_effect_rule_ids(b.effects, "feature.erp"),
    )
    if erp:
        b.builder.add(
            "viz.timeseries",
            {"signal": b.builder.ref(erp, "erp")},
            {"max_channels": 8, "title": "ERP difference wave"},
            reason="展示 ERP 差异波",
            rule_ids=_effect_rule_ids(b.effects, "viz.timeseries"),
        )
        stats = b.builder.add(
            "stats.permutation_test",
            {"features": b.builder.ref(erp, "features")},
            {"n_permutations": 500, "correction": "fdr_bh", "paired": False, "seed": b.request.seed},
            reason="对 ERP 窗口均值做置换检验",
            rule_ids=_effect_rule_ids(b.effects, "stats.permutation_test"),
        )
        if stats:
            b.builder.output(f"{signal.signal_id}.stats", stats, "stats")
        b.builder.add(
            "feature.erp_components",
            {"epochs": b.builder.ref(epochs, "epochs")},
            {"components": {"N1": [-0.1, 0.2], "P300": [0.25, 0.6]}, "woody": False},
            reason="提取 N1/P300 峰值/潜伏期/均值，补充窗口均值之外的成分信息",
            optional=True,
            rule_ids=_effect_rule_ids(b.effects, "feature.erp_components"),
        )


def build_eeg_qc(b: BuildContext, last: str) -> None:
    signal = b.signal
    b.builder.add(
        "viz.timeseries",
        {"signal": b.builder.ref(last, "signal")},
        {"max_channels": 8, "duration_s": min(20.0, signal.duration_s)},
        reason="展示清洗后的波形，便于人工复核伪迹",
        rule_ids=_effect_rule_ids(b.effects, "viz.timeseries"),
    )
    tf = b.builder.add(
        "tf.welch",
        {"signal": b.builder.ref(last, "signal")},
        {"nperseg": min(1024, max(128, signal.n_samples // 8)), "window": "hann"},
        reason="用 PSD 检查残余工频与频段功率",
        rule_ids=_effect_rule_ids(b.effects, "tf.welch"),
    )
    if tf:
        b.builder.add(
            "viz.psd",
            {"spectral": b.builder.ref(tf, "spectral")},
            {"max_channels": 8, "name": signal.signal_id},
            reason="展示残余噪声频谱",
            rule_ids=_effect_rule_ids(b.effects, "viz.psd"),
        )


def build_eeg_sleep(b: BuildContext, last: str) -> None:
    signal = b.signal
    sleep = b.builder.add(
        "sleep.stage",
        {"signal": b.builder.ref(last, "signal")},
        {"epoch_s": 30.0},
        reason="30 s epoch 规则基线睡眠分期；临床使用需 PSG 标注与验证",
        rule_ids=_effect_rule_ids(b.effects, "sleep.stage"),
    )
    if sleep:
        b.builder.output(f"{signal.signal_id}.sleep", sleep, "sleep")


def build_eeg_seizure(b: BuildContext, last: str) -> None:
    signal = b.signal
    b.builder.add(
        "seizure.detect",
        {"signal": b.builder.ref(last, "signal")},
        {"window_s": 2.0, "step_s": 0.5, "threshold_z": 4.0, "min_duration_s": 2.0},
        reason="滑窗线长/RMS/方差/频带功率相对基线的发作候选检测",
        rule_ids=_effect_rule_ids(b.effects, "seizure.detect"),
    )


def build_eeg_source(b: BuildContext, last: str) -> None:
    signal = b.signal
    b.builder.add(
        "source.locate",
        {"signal": b.builder.ref(last, "signal")},
        {"method": "sloreta", "n_sources": 512, "regularization": 1e-5},
        reason="模板头模型 + sLORETA 源空间估计；需电极坐标/头模型复核",
        rule_ids=_effect_rule_ids(b.effects, "source.locate"),
    )


def build_eeg_microstates(b: BuildContext, last: str) -> None:
    epochs = _epoch_fixed(b.builder, b.signal, last, window_s=1.0)
    if not epochs:
        return
    b.builder.add(
        "feature.microstates",
        {"epochs": b.builder.ref(epochs, "epochs")},
        {"n_states": 4, "n_init": 10, "random_state": b.request.seed},
        reason="地形 KMeans 微状态：覆盖率/持续时间/转换率",
        rule_ids=_effect_rule_ids(b.effects, "feature.microstates"),
    )


def build_eeg_aperiodic(b: BuildContext, last: str) -> None:
    signal = b.signal
    psd = b.builder.add(
        "tf.welch",
        {"signal": b.builder.ref(last, "signal")},
        {"nperseg": min(1024, max(128, signal.n_samples // 8)), "window": "hann"},
        reason="先估计 PSD，再分离 aperiodic 与峰值",
        rule_ids=_effect_rule_ids(b.effects, "tf.welch"),
    )
    if psd:
        b.builder.add(
            "feature.fooof",
            {"spectral": b.builder.ref(psd, "spectral")},
            {"freq_range": [1.0, min(45.0, signal.sfreq / 2)], "peak_threshold": 0.1},
            reason="FOOOF/specparam 风格的 exponent/offset/peak 参数",
            rule_ids=_effect_rule_ids(b.effects, "feature.fooof"),
        )


def build_eeg_generic(b: BuildContext, last: str) -> None:
    build_eeg_qc(b, last)
    signal = b.signal
    tf = b.builder.add(
        "tf.welch",
        {"signal": b.builder.ref(last, "signal")},
        {"nperseg": min(1024, max(128, signal.n_samples // 8)), "window": "hann"},
        reason="通用探索：先给出频谱概览",
        rule_ids=_effect_rule_ids(b.effects, "tf.welch"),
    )
    if tf:
        b.builder.output(f"{signal.signal_id}.spectral", tf, "spectral")


def build_emg_fatigue(b: BuildContext, last: str) -> None:
    signal = b.signal
    target_channel = signal.ch_names[0] if signal.ch_names else "EMG1"
    for event in signal.events:
        label = str(event.label).upper()
        if label.startswith("ISOMETRIC_"):
            candidate = label.split("_", 1)[1]
            if candidate in signal.ch_names:
                target_channel = candidate
                break
    features = b.builder.add(
        "feature.emg_fatigue",
        {"signal": b.builder.ref(last, "signal")},
        {
            "window_s": 1.0,
            "overlap": 0.5,
            "band": [20.0, min(450.0, 0.45 * signal.sfreq)],
            "min_windows": 5,
        },
        reason="按窗计算 RMS 与中值频率，估计疲劳斜率；趋势检验选任务对应的主动肌通道",
        rule_ids=_effect_rule_ids(b.effects, "feature.emg_fatigue"),
    )
    if not features:
        return
    stats = b.builder.add(
        "stats.trend",
        {"features": b.builder.ref(features, "features")},
        {"metric": f"{target_channel}_median_frequency_hz", "n_permutations": 500, "seed": b.request.seed},
        reason=f"检验主动肌 {target_channel} 的中值频率随时间的下降趋势，而不是只看首末差值",
        rule_ids=_effect_rule_ids(b.effects, "stats.trend"),
    )
    b.builder.add(
        "viz.fatigue",
        {"features": b.builder.ref(features, "features")},
        {"title": f"EMG fatigue — {signal.metadata.get('task', 'task')}"},
        reason="展示 RMS 与中值频率随时间的走势",
        rule_ids=_effect_rule_ids(b.effects, "viz.fatigue"),
    )
    if stats:
        b.builder.output(f"{signal.signal_id}.fatigue_stats", stats, "stats")


def build_emg_cohort(b: BuildContext, last: str) -> None:
    # Per-signal branch; the cohort aggregation/model is appended once by the
    # selector after all signals have produced fatigue features.
    build_emg_fatigue(b, last)


def build_emg_activation(b: BuildContext, last: str) -> None:
    signal = b.signal
    env = b.builder.add(
        "tf.hilbert",
        {"signal": b.builder.ref(last, "signal")},
        {"smooth_s": 0.05, "normalize": False},
        reason="Hilbert 包络用于检测激活起始",
        rule_ids=_effect_rule_ids(b.effects, "tf.hilbert"),
    )
    if not env:
        return
    b.builder.add(
        "feature.emg_onset",
        {"signal": b.builder.ref(last, "signal")},
        {"baseline_s": 1.0, "threshold_sd": 3.0, "min_duration_s": 0.05},
        reason="检测每个通道的激活起始时间",
        rule_ids=_effect_rule_ids(b.effects, "feature.emg_onset"),
    )
    b.builder.add(
        "viz.timeseries",
        {"signal": b.builder.ref(env, "signal")},
        {"max_channels": 4, "title": "EMG envelope"},
        reason="展示包络与激活时段",
        rule_ids=_effect_rule_ids(b.effects, "viz.timeseries"),
    )
    b.builder.output(f"{signal.signal_id}.envelope", env, "signal")


def build_emg_gesture(b: BuildContext, last: str) -> None:
    signal = b.signal
    epochs = _epoch_events(b.builder, signal, last, b.intent)
    if not epochs:
        return
    spectral = b.builder.add(
        "feature.spectral",
        {"epochs": b.builder.ref(epochs, "epochs")},
        {
            "bands": {"low": [20, 50], "mid": [50, 100], "high": [100, min(250, 0.45 * signal.sfreq)]},
            "relative": True,
            "include_median_freq": True,
        },
        reason="肌电频段功率与中值频率作为手势特征",
        rule_ids=_effect_rule_ids(b.effects, "feature.spectral"),
    )
    time_domain = b.builder.add(
        "feature.time_domain",
        {"epochs": b.builder.ref(epochs, "epochs")},
        {"include_hjorth": True, "include_entropy": True},
        reason="补充 RMS/波形复杂度特征",
        rule_ids=_effect_rule_ids(b.effects, "feature.time_domain"),
    )
    if not spectral and not time_domain:
        return
    if spectral and time_domain:
        features = b.builder.add(
            "feature.merge",
            {"left": b.builder.ref(spectral, "features"), "right": b.builder.ref(time_domain, "features")},
            {"prefix": ""},
            reason="合并特征块",
        )
    else:
        features = spectral or time_domain
    ml = b.builder.add(
        "ml.train_eval",
        {"features": b.builder.ref(features, "features")},
        {"task": "auto", "mode": "compare", "model": "svm", "cv": 5, "scale": True, "random_state": b.request.seed},
        reason="交叉验证手势分类",
        rule_ids=_effect_rule_ids(b.effects, "ml.train_eval"),
    )
    if ml:
        b.builder.add(
            "viz.confusion",
            {"model": b.builder.ref(ml, "model")},
            {"title": "手势分类混淆矩阵"},
            reason="展示分类性能",
            rule_ids=_effect_rule_ids(b.effects, "viz.confusion"),
        )
        b.builder.output(f"{signal.signal_id}.model", ml, "model")


def build_emg_qc(b: BuildContext, last: str) -> None:
    signal = b.signal
    b.builder.add(
        "viz.timeseries",
        {"signal": b.builder.ref(last, "signal")},
        {"max_channels": 4, "duration_s": min(20.0, signal.duration_s)},
        reason="展示肌电波形与饱和情况",
        rule_ids=_effect_rule_ids(b.effects, "viz.timeseries"),
    )
    b.builder.add(
        "tf.hilbert",
        {"signal": b.builder.ref(last, "signal")},
        {"smooth_s": 0.05, "normalize": False},
        reason="包络概览",
        rule_ids=_effect_rule_ids(b.effects, "tf.hilbert"),
    )


def build_ecg_hrv(b: BuildContext, last: str) -> None:
    signal = b.signal
    features = b.builder.add(
        "feature.hrv",
        {"signal": b.builder.ref(last, "signal")},
        {
            "fs_interp": 4.0,
            "lf": [0.04, 0.15],
            "hf": [0.15, 0.4],
            "remove_ectopic": True,
        },
        reason="R 峰检测 -> RR 校正 -> 时域/频域 HRV 指标",
        rule_ids=_effect_rule_ids(b.effects, "feature.hrv"),
    )
    if not features:
        return
    stats = b.builder.add(
        "stats.describe",
        {"features": b.builder.ref(features, "features")},
        {"metrics": ["mean_nn_ms", "sdnn_ms", "rmssd_ms", "pnn50", "lf_hf_ratio"]},
        reason="汇总 HRV 指标及置信区间",
        rule_ids=_effect_rule_ids(b.effects, "stats.describe"),
    )
    b.builder.add(
        "viz.hrv",
        {"features": b.builder.ref(features, "features")},
        {"title": "HRV：RR 间期与功率谱"},
        reason="展示 RR 序列与 LF/HF 频谱",
        rule_ids=_effect_rule_ids(b.effects, "viz.hrv"),
    )
    if stats:
        b.builder.output(f"{signal.signal_id}.hrv_stats", stats, "stats")


def build_ecg_morphology(b: BuildContext, last: str) -> None:
    signal = b.signal
    delin = b.builder.add(
        "feature.ecg_delineation",
        {"signal": b.builder.ref(last, "signal")},
        {"qrs_half_window_s": 0.12, "p_window_s": [-0.28, -0.04], "t_window_s": [0.12, 0.45]},
        reason="定位 P/QRS/T 边界，输出 QRS 宽度、RR 与逐搏间期",
        rule_ids=_effect_rule_ids(b.effects, "feature.ecg_delineation"),
    )
    features = b.builder.add(
        "feature.ecg_morphology",
        {"signal": b.builder.ref(last, "signal")},
        {"align": "r_peak", "window": [-0.2, 0.4]},
        reason="补充 R 幅值/QRS 宽度/ST 代理/T 波形态特征",
        optional=True,
        rule_ids=_effect_rule_ids(b.effects, "feature.ecg_morphology"),
    )
    if delin:
        b.builder.add(
            "viz.timeseries",
            {"signal": b.builder.ref(last, "signal")},
            {"max_channels": 3, "duration_s": min(10.0, signal.duration_s), "title": "ECG delineation"},
            reason="展示心电波形与边界检测上下文",
            rule_ids=_effect_rule_ids(b.effects, "viz.timeseries"),
        )


def build_ecg_arrhythmia(b: BuildContext, last: str) -> None:
    signal = b.signal
    hrv = b.builder.add(
        "feature.hrv",
        {"signal": b.builder.ref(last, "signal")},
        {"fs_interp": 4.0, "lf": [0.04, 0.15], "hf": [0.15, 0.4], "remove_ectopic": False},
        reason="节律特征：RR 变异与不规则性",
        rule_ids=_effect_rule_ids(b.effects, "feature.hrv"),
    )
    morph = b.builder.add(
        "feature.ecg_morphology",
        {"signal": b.builder.ref(last, "signal")},
        {"align": "r_peak", "window": [-0.2, 0.4]},
        reason="形态特征：QRS 宽度与幅值",
        rule_ids=_effect_rule_ids(b.effects, "feature.ecg_morphology"),
    )
    if not hrv and not morph:
        return
    if hrv:
        # HRV is indexed by valid RR intervals, morphology by detected beats;
        # these counts legitimately differ.  Do not row-concatenate them as if
        # they were the same samples.  Rhythm features are the primary branch
        # for arrhythmia; morphology remains an optional side output.
        features = hrv
    else:
        features = morph
    ml = b.builder.add(
        "ml.train_eval",
        {"features": b.builder.ref(features, "features")},
        {"task": "auto", "mode": "compare", "model": "rf", "cv": 5, "scale": True, "random_state": b.request.seed},
        reason="交叉验证心律失常检测",
        optional=True,
        rule_ids=_effect_rule_ids(b.effects, "ml.train_eval"),
    )
    if ml:
        b.builder.output(f"{signal.signal_id}.model", ml, "model")


def build_ecg_qc(b: BuildContext, last: str) -> None:
    signal = b.signal
    b.builder.add(
        "viz.timeseries",
        {"signal": b.builder.ref(last, "signal")},
        {"max_channels": 3, "duration_s": min(20.0, signal.duration_s)},
        reason="展示心电波形与导联质量",
        rule_ids=_effect_rule_ids(b.effects, "viz.timeseries"),
    )
    b.builder.add(
        "feature.hrv",
        {"signal": b.builder.ref(last, "signal")},
        {"fs_interp": 4.0, "lf": [0.04, 0.15], "hf": [0.15, 0.4], "remove_ectopic": True},
        reason="用 R 峰检出率辅助质量判断",
        optional=True,
        rule_ids=_effect_rule_ids(b.effects, "feature.hrv"),
    )


def build_generic(b: BuildContext, last: str) -> None:
    if b.signal.modality == "EEG":
        build_eeg_generic(b, last)
    elif b.signal.modality == "EMG":
        build_emg_qc(b, last)
    elif b.signal.modality == "ECG":
        build_ecg_qc(b, last)


TEMPLATES: dict[str, Callable[[BuildContext, str], None]] = {
    "eeg_resting_power": build_eeg_resting,
    "eeg_connectivity": build_eeg_connectivity,
    "eeg_causal": build_eeg_causal,
    "eeg_motor_imagery": build_eeg_motor_imagery,
    "eeg_motor_execution": build_eeg_motor_execution,
    "eeg_time_frequency": build_eeg_time_frequency,
    "eeg_erp": build_eeg_erp,
    "eeg_qc": build_eeg_qc,
    "eeg_sleep": build_eeg_sleep,
    "eeg_seizure": build_eeg_seizure,
    "eeg_source": build_eeg_source,
    "eeg_microstates": build_eeg_microstates,
    "eeg_aperiodic": build_eeg_aperiodic,
    "emg_fatigue": build_emg_fatigue,
    "emg_cohort": build_emg_cohort,
    "emg_activation": build_emg_activation,
    "emg_gesture": build_emg_gesture,
    "emg_qc": build_emg_qc,
    "ecg_hrv": build_ecg_hrv,
    "ecg_morphology": build_ecg_morphology,
    "ecg_arrhythmia": build_ecg_arrhythmia,
    "ecg_qc": build_ecg_qc,
    "multimodal_stress": build_generic,
    "generic_explore": build_generic,
}


class MethodSelector:
    def __init__(
        self,
        registry: CapabilityRegistry,
        ruleset: RulesetSnapshot,
        effects_by_signal: dict[str, RuleEffectSet],
    ) -> None:
        self.registry = registry
        self.ruleset = ruleset
        self.effects_by_signal = effects_by_signal

    def select(
        self,
        request: AnalysisRequest,
        identification: IdentificationResult,
        intents: IntentResolution,
        signals_by_id: dict[str, Any],
    ) -> AnalysisPlan:
        # Rule route hints extend intents as *candidates*; the selector still owns
        # template choice and the final DAG.
        expanded = self._apply_route_hints(intents)
        effects = self._combined_effects()
        builder = PlanBuilder(request, self.registry, effects, self.ruleset)

        decisions = {d.signal_id: d for d in identification.streams}
        by_modality = expanded.by_modality()
        for signal_id, signal in signals_by_id.items():
            decision = decisions.get(signal_id)
            if decision is None:
                continue
            matches = by_modality.get(signal.modality, [])
            if not matches:
                matches = [
                    IntentMatch(
                        intent_id="generic.explore",
                        modality=signal.modality,
                        score=1.0,
                        source="fallback",
                    )
                ]
            # Stable order: score, then intent priority.
            matches = sorted(
                {m.intent_id: m for m in matches}.values(),
                key=lambda m: (-m.score, -INTENT_MAP.get(m.intent_id, Intent("", "", "", [], "")).priority),
            )
            for match in matches:
                intent = INTENT_MAP.get(match.intent_id)
                if not intent:
                    builder.warnings.append(f"unknown intent skipped: {match.intent_id}")
                    continue
                template = TEMPLATES.get(intent.template)
                if not template:
                    builder.warnings.append(f"no template for intent {intent.intent_id}")
                    continue
                per_signal_effects = self.effects_by_signal.get(signal_id, effects)
                builder.current_effects = per_signal_effects
                ctx = BuildContext(
                    request=request,
                    signal=signal,
                    decision=decision,
                    intent=intent,
                    effects=per_signal_effects,
                    builder=builder,
                )
                last, _qc = _preprocess(builder, signal, decision)
                template(ctx, last)
                builder.rationale.append(
                    f"{signal_id}/{intent.intent_id}: {intent.title} -> {intent.template}"
                )

        if any(m.intent_id == "emg.cohort_risk" for m in expanded.matches):
            if request.metadata.get("cohort_labels_path"):
                _add_cohort_model(builder, request)
            else:
                builder.warnings.append(
                    "cohort risk intent requires request.metadata.cohort_labels_path; cohort model skipped"
                )

        report = _add_report_sink(builder, list(signals_by_id))
        if report is None:
            builder.warnings.append("no terminal result produced; report sink not added")
        builder.finalize()
        return AnalysisPlan(
            plan_id=f"plan_{request.request_id}",
            request_id=request.request_id,
            identification=identification,
            intents=expanded,
            steps=builder.steps,
            outputs=builder.outputs,
            ruleset_version=self.ruleset.version,
            ruleset_hash=self.ruleset.hash,
            rule_trace=effects.trace,
            rationale=builder.rationale,
            warnings=builder.warnings,
            metadata={"effects": effects.to_dict()},
        )

    def _combined_effects(self) -> RuleEffectSet:
        combined = RuleEffectSet(
            ruleset_version=self.ruleset.version, ruleset_hash=self.ruleset.hash
        )
        for effects in self.effects_by_signal.values():
            for stage, caps in effects.prefer.items():
                combined.prefer.setdefault(stage, []).extend(caps)
            combined.avoid.extend(effects.avoid)
            combined.require.extend(effects.require)
            combined.forbid.extend(effects.forbid)
            for target, params in effects.params.items():
                combined.params.setdefault(target, {}).update(params)
            combined.route_hints.extend(effects.route_hints)
            combined.qc_checks.extend(effects.qc_checks)
            combined.thresholds.update(effects.thresholds)
            combined.notes.extend(effects.notes)
            combined.trace.extend(effects.trace)
            combined.conflicts.extend(effects.conflicts)
            combined.shadow_trace.extend(effects.shadow_trace)
        combined.avoid = sorted(set(combined.avoid))
        combined.forbid = sorted(set(combined.forbid))
        combined.route_hints = sorted(set(combined.route_hints))
        combined.qc_checks = sorted(set(combined.qc_checks))
        combined.needs_review = bool(combined.conflicts)
        return combined

    def _apply_route_hints(self, intents: IntentResolution) -> IntentResolution:
        matches = list(intents.matches)
        existing = {(m.intent_id, m.modality) for m in matches}
        for effects in self.effects_by_signal.values():
            for intent_id in effects.route_hints:
                intent = INTENT_MAP.get(intent_id)
                if not intent:
                    continue
                modalities = (
                    [intent.modality]
                    if intent.modality != "ANY"
                    else [m.modality for m in matches if m.modality in {"EEG", "EMG", "ECG"}]
                )
                for modality in modalities:
                    key = (intent_id, modality)
                    if key in existing:
                        continue
                    matches.append(
                        IntentMatch(
                            intent_id=intent_id,
                            modality=modality,
                            score=0.5,
                            source="rule_route_hint",
                        )
                    )
                    existing.add(key)
        return IntentResolution(matches=matches, unmatched_goal=intents.unmatched_goal, notes=intents.notes)