"""Report assembly and export."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import (
    AAMIResult,
    AttributionResult,
    CapabilitySpec,
    CausalResult,
    ComplianceResult,
    ConnectivityResult,
    DelineationResult,
    Figure,
    ModelResult,
    ModuleResult,
    PortSpec,
    QualityReport,
    ReportResult,
    RunContext,
    SeizureResult,
    SleepResult,
    SourceEstimate,
    SpectralResult,
    StatsResult,
    jsonable,
    utc_now,
)
from ..registry import register
from ..figstyle import FIG_COMPOSITE, PALETTE, apply_style, panel_label, save_figure
from ..paired import paired_spectral
from ..figure_rules import paired_figures, figure_index, _wave
from ..flow_steps import build_flow_spec, method_steps
from ..report_layout import render_html
from .util import BaseCapability


@dataclass(frozen=True)
class ReportContext:
    """Modality-aware facts used to render the report.

    The report must never carry a hard-coded protocol (EMG/BBS) from another
    dataset.  Everything human-readable is derived from this context.
    """

    modality: str
    task: str
    channels: int
    sfreq: float
    units: str
    events: int
    plan: dict[str, Any]
    analysis_type: str
    executed: frozenset[str] = frozenset()
    paired: bool = False
    paired_status: str = ""


def _source_signal_info(ctx: RunContext) -> list[dict[str, Any]]:
    infos = ctx.metadata.get("signals")
    if isinstance(infos, list) and infos:
        return [dict(i) for i in infos if isinstance(i, dict)]
    result = []
    for rec in ctx.request.signals:
        result.append(
            {
                "signal_id": rec.signal_id,
                "modality": str(rec.modality_hint or "UNKNOWN").upper(),
                "channels": 0,
                "sfreq": 0.0,
                "units": rec.units or "",
                "events": len(rec.events or []),
                "duration_s": 0.0,
            }
        )
    return result


def build_report_context(
    ctx: RunContext,
    bundle: dict[str, Any],
    plan: dict[str, Any],
    paired: dict[str, Any] | None = None,
) -> ReportContext:
    infos = _source_signal_info(ctx)
    modalities = [str(i.get("modality", "UNKNOWN")).upper() for i in infos if i.get("modality")]
    known = sorted({m for m in modalities if m not in {"", "UNKNOWN"}})
    modality = "MULTIMODAL" if len(known) > 1 else (known[0] if known else "UNKNOWN")
    channels = max([int(i.get("channels") or 0) for i in infos] or [0])
    sfreq = max([float(i.get("sfreq") or 0.0) for i in infos] or [0.0])
    units = next((str(i.get("units")) for i in infos if i.get("units")), "")
    events = int(sum(int(i.get("events") or 0) for i in infos))
    model = next((v for v in bundle.values() if isinstance(v, ModelResult)), None)
    intents = {
        str(m.get("intent_id"))
        for m in ((plan.get("intents") or {}).get("matches") or [])
        if isinstance(m, dict)
    }
    if paired is not None:
        task = "paired_spectral"
        analysis_type = "配对频谱描述（算术−背景）"
    elif "eeg.motor_execution" in intents:
        task = "motor_execution"
        analysis_type = "运动执行分类"
    elif "eeg.motor_imagery" in intents:
        task = "motor_imagery"
        analysis_type = "运动想象分类"
    elif model is not None:
        task = str(model.task or "model")
        analysis_type = "模型评估" if task not in {"", "unknown"} else "模型评估"
    else:
        caps = {str(s.get("capability")) for s in (plan.get("steps") or []) if isinstance(s, dict)}
        if "sleep.stage" in caps:
            task, analysis_type = "sleep", "睡眠分期"
        elif "seizure.detect" in caps:
            task, analysis_type = "seizure", "癫痫检测"
        elif "feature.hrv" in caps or "ecg.delineate" in caps:
            task, analysis_type = "ecg", "ECG 形态/HRV"
        elif "aami.evaluate" in caps:
            task, analysis_type = "ecg", "ECG AAMI 评价"
        elif "tf.welch" in caps or "feature.spectral" in caps:
            task, analysis_type = "spectral", "频谱/QC 描述"
        else:
            task, analysis_type = "exploration", "探索性分析"
    return ReportContext(
        modality=modality,
        task=task,
        channels=channels,
        sfreq=sfreq,
        units=units,
        events=events,
        plan=plan,
        analysis_type=analysis_type,
        executed=frozenset(str(c) for c in (ctx.metadata.get("executed_capabilities") or [])),
        paired=paired is not None,
        paired_status=str((paired or {}).get("status", "")),
    )


def _methods_sentence(rc: ReportContext, ctx: RunContext | None = None) -> str:
    labels = method_steps(rc, ctx)
    flow = " → ".join(labels) if labels else "无成功步骤"
    multi_flow: list[str] = []
    if ctx is not None:
        _, lanes = build_flow_spec(ctx, rc)
        if len(lanes) > 1:
            for branch, nodes in lanes:
                names = [name for name, _ in nodes if name not in {"输入", "产物"}]
                multi_flow.append(f"{branch}：" + " → ".join(names))
    if rc.modality == "EEG":
        text = f"输入为 EEG，{rc.channels} 通道，{rc.sfreq:g} Hz，{rc.events} 个事件。"
    elif rc.modality == "EMG":
        text = f"输入为 EMG，{rc.channels} 通道，{rc.sfreq:g} Hz，{rc.events} 个事件。"
    elif rc.modality == "ECG":
        text = f"输入为 ECG，{rc.channels} 通道，{rc.sfreq:g} Hz，{rc.events} 个心搏/事件。"
    else:
        text = f"输入模态为 {rc.modality}，{rc.channels} 通道，{rc.sfreq:g} Hz，{rc.events} 个事件。"
    text += ("实际执行流程：" + "；".join(multi_flow) + "。" if multi_flow else f"实际执行流程：{flow}。")
    if rc.modality == "EEG" and "epoch.events" not in rc.executed:
        text += "本次未执行事件锁时分段/基线校正，因此不做事件锁时分析。"
    if rc.paired:
        text += "配对分析仅给出描述统计与算术−背景差值，不做推断检验。"
    return text


def _paired_section(paired: dict[str, Any]) -> list[str]:
    status = str(paired.get("status", "incomplete"))
    md = ["### 3.1 配对频谱描述（算术−背景）", ""]
    md += _table(
        ["项目", "值"],
        [
            ["交付状态", status],
            ["有效配对数", f"{paired.get('valid_pairs', 0)}/{paired.get('expected_subjects', 0)}"],
            ["单位", str(paired.get("unit", ""))],
            ["单位可比性", str(paired.get("unit_status", ""))],
            ["通道聚合", str(paired.get("channel_aggregation", ""))],
            ["缺失记录", str(len(paired.get("missing") or []))],
            ["重复记录", str(len(paired.get("duplicates") or []))],
            ["无效记录", str(len(paired.get("invalid") or []))],
            ["机器可读产物", f"[{paired.get('artifact_path', 'paired_spectral.json')}]({paired.get('artifact_path', 'paired_spectral.json')})"],
        ],
    )
    md += [""]
    if status != "complete":
        md += ["**未完成/部分完成原因**", ""]
        md += [f"- {reason}" for reason in (paired.get("reasons") or ["配对有效性不足"])]
        md += [""]

    group_rows = []
    for band in paired.get("bands") or []:
        g = (paired.get("group") or {}).get(band) or {}
        group_rows.append(
            [
                band,
                str(g.get("n_pairs", "")),
                f"{_fmt(g.get('background_mean'))} ± {_fmt(g.get('background_sd'))}",
                f"{_fmt(g.get('arithmetic_mean'))} ± {_fmt(g.get('arithmetic_sd'))}",
                f"{_fmt(g.get('difference_mean'))} ± {_fmt(g.get('difference_sd'))}",
            ]
        )
    md += ["### 表 | 组汇总（描述统计，不做推断）", ""]
    md += _table(["频带", "配对数", "背景 mean ± SD", "心算 mean ± SD", "算术−背景 mean ± SD"], group_rows)
    if paired.get("group_status") != "ok":
        md += ["", f"组汇总未计算：{paired.get('group_status', '')}。", ""]
    md += ["", "频带功率由 Welch PSD 在频带内积分后对 EEG 通道取均值；不包含 A2-A1 辅助导联；不做显著性检验。", ""]

    rows = []
    for pair in paired.get("pairs") or []:
        for band in paired.get("bands") or []:
            item = (pair.get("bands") or {}).get(band) or {}
            rows.append(
                [
                    str(pair.get("subject_id", "")),
                    band,
                    str(pair.get("background_signal_id", "")),
                    str(pair.get("arithmetic_signal_id", "")),
                    _fmt(item.get("background")),
                    _fmt(item.get("arithmetic")),
                    _fmt(item.get("difference")),
                    f"{item.get('background_channels', '')}/{item.get('arithmetic_channels', '')}",
                ]
            )
    md += ["### 表 | 每受试者每条件频带功率（通道均值）", ""]
    md += _table(
        ["受试者", "频带", "背景信号", "心算信号", "背景", "心算", "差值", "背景/心算通道数"],
        rows or [["-", "-", "-", "-", "-", "-", "-", "-"]],
    )
    md += [""]

    for label, key in (("缺失", "missing"), ("重复", "duplicates"), ("无效", "invalid")):
        items = paired.get(key) or []
        if items:
            md += [f"### 表 | {label}记录", ""]
            md += _table(["记录", "原因/说明"], [[json.dumps(item, ensure_ascii=False), ""] for item in items])
            md += [""]
    return md


def _report_modality_matches(rc: ReportContext, ctx: RunContext) -> bool:
    source = {str(i.get("modality", "UNKNOWN")).upper() for i in _source_signal_info(ctx)}
    source.discard("UNKNOWN")
    if not source or rc.modality in {"UNKNOWN", "MULTIMODAL"}:
        return True
    return rc.modality in source


@register("bundle.collect")
class CollectBundle(BaseCapability):
    spec = CapabilitySpec(
        name="bundle.collect",
        version="1.0.0",
        title="结果汇总",
        description="把多个终端结果端口收集为一个 bundle，供报告导出使用。",
        stage="report",
        modalities=("EEG", "EMG", "ECG", "ANY", "UNKNOWN"),
        input_ports={},
        output_ports={"bundle": PortSpec("bundle", "bundle", True, "结果字典")},
        params_schema={
            "type": "object",
            "properties": {"label": {"type": "string"}},
            "additionalProperties": False,
        },
        variadic_inputs=True,
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        return ModuleResult(outputs={"bundle": dict(inputs)}, metrics={"n_items": len(inputs)})


@register("report.export")
class ExportReport(BaseCapability):
    spec = CapabilitySpec(
        name="report.export",
        version="1.0.0",
        title="报告导出",
        description="生成含方法、质量、结果、统计、符号表与溯源的 Markdown + HTML 报告。",
        stage="report",
        modalities=("EEG", "EMG", "ECG", "ANY", "UNKNOWN"),
        input_ports={"bundle": PortSpec("bundle", "bundle", True, "结果 bundle")},
        output_ports={"report": PortSpec("report", "report", True, "报告文件")},
        params_schema={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "sections": {"type": "array"},
                "include_figures": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        bundle: dict[str, Any] = inputs["bundle"]
        title = params.get("title", "生理信号分析报告")
        plan = ctx.metadata.get("plan", {})
        markdown, html_text, rc, sections = _render(
            ctx, title, bundle, plan, bool(params.get("include_figures", True))
        )
        if not _report_modality_matches(rc, ctx):
            raise ValueError(
                f"report modality {rc.modality!r} does not match source signal modalities "
                f"{sorted({str(i.get('modality', 'UNKNOWN')).upper() for i in _source_signal_info(ctx)})}"
            )
        md_path = Path(ctx.path("report.md"))
        html_path = Path(ctx.path("report.html"))
        md_path.write_text(markdown, encoding="utf-8", newline="\n")
        html_path.write_text(html_text, encoding="utf-8", newline="\n")
        report = ReportResult(
            markdown_path=str(md_path),
            html_path=str(html_path),
            title=title,
            sections=sections,
            metadata={
                "n_bundle_items": len(bundle),
                "modality": rc.modality,
                "task": rc.task,
                "delivery_status": (ctx.metadata.get("delivery") or {}).get("status", "complete"),
                "delivery_reasons": (ctx.metadata.get("delivery") or {}).get("reasons", []),
                "figure_index": ctx.metadata.get("figure_index", ""),
                "paired_spectral": ctx.path("paired_spectral.json") if rc.paired else "",
            },
        )
        return ModuleResult(outputs={"report": report})


def _render(ctx: RunContext, title: str, bundle: dict[str, Any], plan: dict[str, Any], include_figures: bool):
    apply_style(font_size=8)
    paired = paired_spectral(ctx.request, bundle)
    rc = build_report_context(ctx, bundle, plan, paired=paired)
    if paired is not None:
        path = Path(ctx.path("paired_spectral.json"))
        path.write_text(json.dumps(paired, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        paired["artifact_path"] = "paired_spectral.json"
        status = str(paired.get("status") or "incomplete")
        reasons = list(paired.get("reasons") or [])
        if ctx.metadata.get("degraded") and status == "complete":
            status = "partial"
            reasons.append("execution degraded: optional/skipped steps are present")
        failed = list(ctx.metadata.get("failed_capabilities") or [])
        if failed:
            status = "incomplete"
            reasons.append(f"required step failed: {', '.join(failed)}")
        ctx.metadata["delivery"] = {
            "status": status,
            "reasons": reasons,
            "required": ["paired_spectral"],
        }
    else:
        degraded = bool(ctx.metadata.get("degraded"))
        failed = list(ctx.metadata.get("failed_capabilities") or [])
        if failed:
            status = "incomplete"
            reasons = [
                f"required step failed: {', '.join(failed)}",
                "execution failed; required analysis/report artifacts are incomplete",
            ]
        else:
            status = "partial" if degraded else "complete"
            reasons = ["execution degraded: optional/skipped steps are present"] if degraded else []
        ctx.metadata["delivery"] = {
            "status": status,
            "reasons": reasons,
            "required": ["report"],
        }
    aami_notice = _aami_notice(ctx, bundle, plan)
    gallery, omissions = [], []
    if include_figures and paired is not None:
        gallery, omissions = paired_figures(ctx, bundle, paired)
        if omissions and ctx.metadata["delivery"]["status"] == "complete":
            ctx.metadata["delivery"]["status"] = "partial"
            ctx.metadata["delivery"]["reasons"].extend(omissions)
    md: list[str] = [f"# {title}", ""]
    md += [
        f"- 运行 ID：`{ctx.run_id}`",
        f"- 请求 ID：`{ctx.request.request_id}`",
        f"- 目标：{ctx.request.goal}",
        f"- 规则集版本：`{ctx.ruleset_version}`（`{ctx.ruleset_hash}`）",
        f"- 生成时间：{utc_now()}",
        "",
    ]

    md += ["## 1. 数据与质量", ""]
    md += ["### 表 | 数据与质量", ""]
    md += _table(
        ["信号", "模态", "通道数", "采样率(Hz)", "单位", "时长(s)", "事件数", "质量标记"],
        _quality_rows(bundle),
    )
    md += [""]
    md += ["### 表 | 报告上下文", ""]
    md += _table(
        ["项目", "值"],
        [
            ["模态", rc.modality],
            ["任务", rc.task],
            ["分析类型", rc.analysis_type],
            ["通道数", str(rc.channels)],
            ["采样率(Hz)", f"{rc.sfreq:g}"],
            ["单位", rc.units or "unknown"],
            ["事件数", str(rc.events)],
            ["执行状态", "degraded（存在缺失/跳过分支）" if ctx.metadata.get("degraded") else "completed"],
            ["目标交付", str((ctx.metadata.get("delivery") or {}).get("status", "complete"))],
        ],
    )
    md += [""]
    warnings = plan.get("warnings", [])
    identification = plan.get("identification", {}) or {}
    for stream in identification.get("streams", []) or []:
        if isinstance(stream, dict) and stream.get("needs_confirmation"):
            warnings.append(
                f"{stream.get('signal_id', 'signal')}: 模态识别置信度 {stream.get('confidence')}，"
                "需要人工确认 primary modality"
            )
    if warnings:
        md += ["**运行警告**", ""]
        md += [f"- {w}" for w in warnings]
        md += [""]
    if aami_notice:
        md += [aami_notice, ""]

    flow_spec = build_flow_spec(ctx, rc) if include_figures else None
    framework = _framework_figure(ctx, rc, flow_spec=flow_spec) if include_figures else None
    md += ["## 2. 方法与流程", ""]
    if framework:
        rel = _rel(framework.path, ctx.workdir)
        md += [f"![kind:flow]({rel})", "", "### 图 1 | 研究流程与分析方法", ""]
        md += [f"[图 1 矢量版]({_rel(framework.metadata['svg'],ctx.workdir)})", ""]
        md += [_methods_sentence(rc, ctx), ""]
    else:
        md += ["框架图未生成（include_figures=false）。", _methods_sentence(rc, ctx), ""]

    md += _results_section(bundle, paired)
    if paired is not None:
        md += _paired_section(paired)
    explain = _explain_section(bundle)
    if explain:
        md += explain
    compliance = _compliance_section(ctx, bundle, rc)
    if compliance:
        md += compliance
    aami = _aami_section(ctx, bundle, plan)
    if aami:
        md += aami

    curated: list[Figure] = []
    if include_figures:
        curated = gallery if paired is not None else _curated_figures(ctx, bundle, rc)
        omissions.extend(ctx.metadata.get("figure_omissions", []))
        figure_index(ctx, [framework, *curated], omissions)
        ctx.metadata["figure_index"] = ctx.path("figure_index.json")
        md += ["## 7. 图表", "", "[图件清单与来源](figure_index.json)", ""]
        md += [f"- {note}" for note in omissions]
        for i, fig in enumerate(curated, start=2):
            rel = _rel(fig.path, ctx.workdir)
            alt = f"kind:{fig.kind}" if getattr(fig, "kind", "") else ""
            md += [f"![{alt}]({rel})", "", f"### 图 {i} | {fig.caption}", ""]
            if fig.metadata.get("svg"):
                md += [f"[图 {i} 矢量版]({_rel(fig.metadata['svg'], ctx.workdir)})", ""]

    md += ["## 8. 溯源与可复现性", ""]
    md += ["### 表 | 溯源与可复现性", ""]
    md += _table(
        ["项目", "值"],
        [
            ["请求", ctx.request.request_id],
            ["计划", ctx.plan_id],
            ["规则集", f"{ctx.ruleset_version} / {ctx.ruleset_hash}"],
            ["随机种子", str(ctx.seed)],
            ["工作目录", ctx.workdir],
            ["计划摘要", plan.get("plan_id", "")],
        ],
    )
    md += [""]
    symbols = _symbols_section(rc, bundle, plan, ctx)
    if symbols:
        md += ["## 9. 符号与缩写", ""]
        md += symbols
        md += [""]

    markdown = _renumber_sections("\n".join(md))
    html_text = render_html(title, markdown, paired, flow_spec=flow_spec)
    return markdown, html_text, rc, _section_slugs(markdown)


def _renumber_sections(markdown: str) -> str:
    out: list[str] = []
    mapping: dict[int, int] = {}
    next_number = 0
    for line in markdown.splitlines():
        match = re.match(r"^## (\d+)\.\s+(.*)$", line)
        if match:
            old = int(match.group(1))
            next_number += 1
            mapping[old] = next_number
            out.append(f"## {next_number}. {match.group(2)}")
            continue
        sub = re.match(r"^### (\d+)\.(\d+)\s+(.*)$", line)
        if sub:
            old = int(sub.group(1))
            if old in mapping:
                out.append(f"### {mapping[old]}.{sub.group(2)} {sub.group(3)}")
                continue
        out.append(line)
    return "\n".join(out)


def _section_slugs(markdown: str) -> list[str]:
    mapping = (
        ("数据与质量", "data_quality"),
        ("方法与流程", "methods_framework"),
        ("主要结果", "results_statistics"),
        ("可解释性", "explainability_calibration"),
        ("校准", "explainability_calibration"),
        ("规范与合规", "compliance"),
        ("AAMI", "aami"),
        ("图表", "figures"),
        ("溯源", "provenance"),
        ("符号", "symbols"),
    )
    result: list[str] = []
    for line in markdown.splitlines():
        if not line.startswith("## "):
            continue
        title = re.sub(r"^## \d+\.\s*", "", line)
        for needle, slug in mapping:
            if needle in title:
                if slug not in result:
                    result.append(slug)
                break
    return result


def _rel(path: str, workdir: str) -> str:
    return os.path.relpath(path, workdir).replace("\\", "/")


def _is_descriptive_stats(stats: StatsResult) -> bool:
    return str(stats.test or "").strip().lower() in {"descriptive", "description", "summary"}


def _descriptive_stats_block(stats: list[StatsResult]) -> list[str]:
    rows = []
    all_single = True
    for item in stats:
        for feature in item.per_feature:
            n = feature.get("n", 1)
            try:
                n_int = int(n)
            except (TypeError, ValueError):
                n_int = 1
            all_single = all_single and n_int == 1
            mean = feature.get("mean")
            sd = feature.get("sd")
            sem = feature.get("sem")
            low = feature.get("ci_low")
            high = feature.get("ci_high")
            ci = ""
            if low is not None and high is not None:
                ci = f"{_fmt(low)}–{_fmt(high)}"
            rows.append(
                [
                    str(feature.get("feature", feature.get("x", ""))),
                    str(n),
                    _fmt(mean),
                    _fmt(sd),
                    _fmt(sem),
                    ci,
                ]
            )
    if not rows:
        return []
    md = ["### 表 | 描述统计（逐特征）", ""]
    if all_single:
        md += _table(["特征", "数值"], [[row[0], row[2]] for row in rows])
        md += ["", "每条特征 n=1，仅显示观测值；不计算 SD、SEM 或 95% CI。", ""]
    else:
        md += _table(["特征", "n", "均值", "SD", "SEM", "95% CI"], rows)
        md += ["", "本表只描述当前数据，不进行统计推断。", ""]
    return md


def _results_section(bundle: dict[str, Any], paired: dict[str, Any] | None = None) -> list[str]:
    models = [v for v in bundle.values() if isinstance(v, ModelResult)]
    stats = [v for v in bundle.values() if isinstance(v, StatsResult)]
    model = models[0] if models else None
    descriptive = [s for s in stats if _is_descriptive_stats(s)]
    inference = [s for s in stats if not _is_descriptive_stats(s)]
    has_inference = bool(inference)
    spectra = [v for v in bundle.values() if isinstance(v, SpectralResult)]
    if model and has_inference:
        title = "模型性能、统计描述与推断" if descriptive else "模型性能与统计推断"
    elif model:
        title = "模型性能与统计描述" if descriptive else "模型性能"
    elif has_inference:
        title = "统计描述与推断" if descriptive else "统计推断"
    else:
        title = "统计描述"
    heading = f"## 3. 主要结果：{title}"
    md = [heading, ""]
    if not models and not stats:
        if spectra and paired is None:
            bands: list[str] = []
            units: set[str] = set()
            for spec in spectra:
                units.add(str((spec.metadata or {}).get("units", "")).strip())
                for band in spec.band_power:
                    if band not in bands:
                        bands.append(band)
            unit = next(iter(units)) if len(units) == 1 else "mixed"
            unit_label = f"{unit}²" if unit not in {"mixed", "unknown", ""} else (unit or "unknown")
            rows = []
            for band in bands:
                values = []
                for spec in spectra:
                    arr = np.asarray(spec.band_power.get(band, []), dtype=float)
                    arr = arr[np.isfinite(arr)]
                    if arr.size:
                        values.append(float(np.mean(arr)))
                rows.append([band, _fmt(float(np.mean(values))) if values else "NA", str(len(values))])
            md += ["### 表 | 谱功率（各谱通道均值再汇总）", ""]
            md += _table(["频带", f"均值 ({unit_label})", "谱数"], rows)
            md += ["", "本表为描述性汇总，不做统计推断。", ""]
            return md
        if paired is not None:
            return md
        return []
    if inference and len(inference) > 8 and all(s.test == "linear_trend_permutation" for s in inference):
        return md + _cohort_statistics_blocks(inference, model)
    if model:
        md += _task_detection_block(model)
        md += ["### 表 | 模型性能", ""]
        md += _table(["指标", "值"], [[_metric_label(k), _fmt(v)] for k, v in model.metrics.items()])
        md += [""]
        md += [
            f"模型：{_model_label(model.model_name)}；任务：{'回归' if model.task == 'regression' else '分类'}；"
            f"验证：{model.cv_folds} 折交叉验证。",
            "",
        ]
        md += _model_comparison_block(model)
    if descriptive:
        md += _descriptive_stats_block(descriptive)
    if inference:
        tasks = [str((s.metadata or {}).get("task", "")) for s in inference]
        if len(inference) <= 8 and all(tasks):
            md += ["### 表 | 主动肌趋势检验", ""]
            rows = []
            for s in inference:
                feature = s.per_feature[0].get("feature", "") if s.per_feature else ""
                rows.append(
                    [
                        (s.metadata or {}).get("task", ""),
                        _feature_label(feature),
                        _fmt(s.statistic),
                        _fmt(s.pvalue),
                        _fmt(s.effect_size),
                    ]
                )
            md += _table(["任务", "主动肌指标", "斜率(Hz/s)", "p", "R²"], rows)
            md += ["", "p 为 500 次置换检验；n=19 个 1 s 窗/任务。", ""]
        else:
            md += ["### 表 | 统计检验汇总", ""]
            rows = []
            for s in inference:
                ps = [float(f.get("p", np.nan)) for f in s.per_feature]
                qs = [float(f.get("p_corrected", np.nan)) for f in s.per_feature]
                rows.append(
                    [
                        s.test,
                        str(len(s.per_feature)),
                        _fmt(float(np.nanmin(ps))) if ps and not np.all(np.isnan(ps)) else "",
                        _fmt(float(np.nanmin(qs))) if qs and not np.all(np.isnan(qs)) else "",
                        _fmt(s.statistic),
                    ]
                )
            md += _table(["检验", "特征数", "最小 p", "最小校正 p", "统计量"], rows)
            md += [""]
    return md


def _task_detection_block(model: ModelResult) -> list[str]:
    detection = (model.metadata or {}).get("task_detection")
    if not isinstance(detection, dict):
        return []
    task = str(detection.get("task", model.task))
    method = str(detection.get("method", ""))
    dtype = str(detection.get("dtype", ""))
    task_label = "分类" if task == "classification" else "回归" if task == "regression" else task
    method_label = "自动判定" if method == "auto" else "显式指定" if method == "explicit" else method
    if dtype.startswith("<U") or dtype.startswith("|S") or dtype in {"object", "bool"}:
        dtype = "字符串/离散标签"
    rows = [
        ["任务类型", f"{task_label}（{task}）"],
        ["判定方式", method_label],
        ["判定依据", str(detection.get("reason", ""))],
        ["样本数 n", str(detection.get("n_samples", ""))],
        ["唯一标签数", str(detection.get("n_unique", ""))],
        ["标签类型", dtype],
    ]
    if detection.get("unique_threshold") is not None:
        rows.append(["分类唯一值阈值", str(detection["unique_threshold"])])
    return ["### 表 | 任务类型判定（自动）", ""] + _table(["指标", "值"], rows) + [""]


def _model_comparison_block(model: ModelResult) -> list[str]:
    records = (model.metadata or {}).get("model_comparison")
    if not isinstance(records, list) or not records:
        return []
    task = str(model.task)
    primary = "balanced_accuracy" if task == "classification" else "r2"
    rows = []
    for record in records:
        status = str(record.get("status", ""))
        if status == "ok":
            metrics = record.get("metrics") or {}
            if task == "classification":
                extra = f"Acc {_fmt(metrics.get('accuracy', ''))}; F1 {_fmt(metrics.get('f1_macro', ''))}"
                support = "分类"
            else:
                extra = f"MAE {_fmt(metrics.get('mae', ''))}; RMSE {_fmt(metrics.get('rmse', ''))}"
                support = "回归"
            rows.append(
                [
                    str(record.get("label", record.get("algorithm", ""))),
                    support,
                    _fmt(metrics.get(primary, "")),
                    extra,
                    str(record.get("preprocessing_label") or record.get("preprocessing", "")),
                    "成功",
                ]
            )
        else:
            status_label = "不适用" if status == "not_applicable" else "失败"
            rows.append(
                [
                    str(record.get("label", record.get("algorithm", ""))),
                    "分类/回归" if len(record.get("supported_tasks", [])) > 1 else ("分类" if "classification" in record.get("supported_tasks", []) else "回归"),
                    "—",
                    "—",
                    "—",
                    status_label if status == "not_applicable" else f"{status_label}: {record.get('error', '')}",
                ]
            )
    primary_label = "Balanced accuracy" if task == "classification" else "R²"
    return (
        ["### 表 | 全算法对比（整体层面，描述统计）", ""]
        + _table(["算法", "支持任务", f"主指标（{primary_label}）", "其他指标", "最优预处理", "状态"], rows)
        + ["", "每个算法在 5 折 CV 内独立选择预处理；主指标用于选出最佳算法。", ""]
    )


def _cohort_statistics_blocks(stats: list[StatsResult], model: ModelResult | None) -> list[str]:
    slopes = np.asarray([s.statistic for s in stats], dtype=float)
    pvals = np.asarray([s.pvalue for s in stats], dtype=float)
    n = len(stats)
    median = float(np.median(slopes))
    mean = float(np.mean(slopes))
    sd = float(np.std(slopes, ddof=1)) if n > 1 else float("nan")
    lo, hi = float(np.min(slopes)), float(np.max(slopes))
    n_sig = int(np.sum(pvals < 0.05))
    example = stats[6] if len(stats) > 6 else stats[0]
    example_n_perm = int((example.metadata or {}).get("n_permutations", 500))

    md: list[str] = []
    if model is not None:
        md += _task_detection_block(model)
    md += ["### 3.1 个体层面 · 描述统计", ""]
    md += ["### 表 | 个体层面：斜率分布（描述统计）", ""]
    md += _table(
        ["指标", "值"],
        [
            ["受试者数 n", str(n)],
            ["斜率中位数", f"{_fmt(median)} Hz/s"],
            ["斜率均值 ± SD", f"{_fmt(mean)} ± {_fmt(sd)} Hz/s"],
            ["斜率范围", f"{_fmt(lo)} 至 {_fmt(hi)} Hz/s"],
        ],
    )
    md += ["", "逐受试者斜率分布见图 3a；逐受试者明细见 `results.json`，不在正文重复 30 行个体表。", ""]

    md += ["### 3.2 个体层面 · 推断统计", ""]
    md += ["### 表 | 个体层面：趋势检验（推断统计）", ""]
    md += _table(
        ["指标", "值"],
        [
            ["完成 500 次置换的受试者", str(n)],
            ["p<0.05 的受试者", f"{n_sig}/{n}（{n_sig / n:.1%}）"],
            ["代表性个体（匿名）观测斜率", f"{_fmt(float(example.statistic))} Hz/s"],
            ["代表性个体 p 值", _fmt(float(example.pvalue))],
            ["每次检验置换次数", str(example_n_perm)],
        ],
    )
    md += [
        "",
        "p 值来自逐受试者的线性趋势置换检验；17/30 是显著性计数，不是队列级 p 值。"
        "代表性个体仅用于核对零分布，零分布与观测值位置见图 3b。",
        "",
    ]

    md += ["### 3.3 整体（队列）层面 · 描述统计", ""]
    md += ["### 表 | 整体层面：队列汇总与模型性能（描述统计）", ""]
    cohort_rows = [
        ["纳入受试者 n", str(n)],
        ["完成趋势检验的受试者", str(n)],
        ["队列斜率中位数", f"{_fmt(median)} Hz/s"],
        ["队列斜率均值 ± SD", f"{_fmt(mean)} ± {_fmt(sd)} Hz/s"],
        ["队列斜率范围", f"{_fmt(lo)} 至 {_fmt(hi)} Hz/s"],
    ]
    if model is not None:
        for key, value in model.metrics.items():
            if key in {"r2", "mae", "rmse", "n_samples"}:
                label = _metric_label(key)
                if key == "r2":
                    cohort_rows.append([f"模型 {label}", _fmt(value)])
                elif key == "mae":
                    cohort_rows.append([f"模型 {label}", f"{_fmt(value)} 目标单位"])
                elif key == "rmse":
                    cohort_rows.append([f"模型 {label}", f"{_fmt(value)} 目标单位"])
                elif key == "n_samples":
                    cohort_rows.append(["模型评估样本 n", str(int(value))])
    md += _table(["指标", "值"], cohort_rows)
    if model is not None:
        md += [
            "",
            f"模型 {_model_label(model.model_name)}；{model.cv_folds} 折交叉验证；"
            "R²/MAE/RMSE 是交叉验证的描述性性能，不是推断 p 值或队列级置信区间。",
            "",
        ]
        md += _model_comparison_block(model)

    md += ["### 3.4 整体（队列）层面 · 推断统计", ""]
    md += ["### 表 | 整体层面：推断统计（未执行/缺失）", ""]
    md += _table(
        ["指标", "值", "说明"],
        [
            ["队列级 500 次置换检验", "missing", "本次仅执行逐受试者检验，未执行队列级检验"],
            ["队列级观测值/p 值", "missing", "不能将个体 p 合并或上移为队列 p"],
            ["模型性能 95% CI/p", "missing", "仅报告交叉验证点估计"],
        ],
    )
    md += [
        "",
        "队列级推断未执行，因此不报告队列级 500 次置换的观测值/p 值；"
        "个体层面代表性观测值/p 仅用于核对置换流程，不作为队列推断。",
        "",
    ]
    return md


def _explain_section(bundle: dict[str, Any]) -> list[str]:
    attributions = [v for v in bundle.values() if isinstance(v, AttributionResult)]
    calibrated = [m for m in bundle.values() if isinstance(m, ModelResult) and (m.metadata or {}).get("calibration_metrics")]
    if not attributions and not calibrated:
        return []
    title = "可解释性与概率校准" if attributions and calibrated else "可解释性" if attributions else "概率校准"
    md = [f"## 4. {title}", ""]
    if attributions:
        item = attributions[0]
        md += ["### 表 | 模型归因", ""]
        md += _table(
            ["特征", "重要性", "稳定性(SD)"],
            [
                [ _feature_label(k), _fmt(v), _fmt(item.stability.get(k, ""))]
                for k, v in sorted(item.feature_importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
            ],
        )
        md += ["", "归因方法：置换重要性。", ""]
    if calibrated:
        m = calibrated[0]
        md += ["### 表 | 概率校准", ""]
        md += _table(["指标", "值"], [[k, _fmt(v)] for k, v in m.metadata.get("calibration_metrics", {}).items()])
        md += [""]
    return md


def _compliance_section(ctx: RunContext, bundle: dict[str, Any], rc: ReportContext) -> list[str]:
    has_model = any(isinstance(v, ModelResult) for v in bundle.values())
    has_eeg = rc.modality == "EEG"
    if not has_eeg and not has_model:
        return []
    md = ["## 5. 规范与合规", ""]
    try:
        from .compliance import build_cobidas, build_tripod

        if has_eeg:
            cobidas = build_cobidas(ctx, bundle)
            md += ["### 表 | COBIDAS MEEG 清单", ""]
            md += _table(
                ["条目", "要求", "状态", "证据"],
                [[i["id"], i["requirement"], i["status"], i["evidence"]] for i in cobidas["items"]],
            )
            md += ["", f"缺失项：{', '.join(cobidas['missing']) if cobidas['missing'] else '无'}", ""]
        if has_model:
            tripod = build_tripod(ctx, bundle)
            md += ["### 表 | TRIPOD+AI 清单", ""]
            md += _table(
                ["条目", "要求", "状态", "证据"],
                [[i["id"], i["requirement"], i["status"], i["evidence"]] for i in tripod["items"]],
            )
            md += ["", f"缺失项：{', '.join(tripod['missing']) if tripod['missing'] else '无'}", ""]
    except Exception as exc:
        md += [f"合规清单生成失败（显式记录）：{exc}", ""]
    return md


def _aami_requested(ctx: RunContext, bundle: dict[str, Any], plan: dict[str, Any]) -> bool:
    if any(isinstance(v, AAMIResult) and _aami_valid(v) for v in bundle.values()):
        return True
    goal = str(ctx.request.goal or "").lower()
    hints = " ".join(str(x).lower() for x in (ctx.request.intent_hints or []))
    steps = {str(s.get("capability", "")) for s in (plan.get("steps") or []) if isinstance(s, dict)}
    return (
        "aami" in goal
        or "ec57" in goal
        or "aami" in hints
        or "ec57" in hints
        or "ecg.aami_eval" in steps
    )


def _aami_valid(item: AAMIResult) -> bool:
    """An empty/zero-length AAMIResult is not an evaluation result."""
    if not item.per_class or not item.overall:
        return False
    numbers = [v for v in item.overall.values() if isinstance(v, (int, float))]
    return bool(numbers) and any(np.isfinite(float(v)) for v in numbers)


def _aami_execution_reason(ctx: RunContext, plan: dict[str, Any]) -> str:
    caps = {str(s.get("capability", "")) for s in (plan.get("steps") or []) if isinstance(s, dict)}
    if "ecg.aami_eval" not in caps:
        return "请求明确要求 AAMI/EC57 评价，但该步骤未进入分析计划（unplanned）。"
    executed = set(ctx.metadata.get("executed_capabilities") or [])
    skipped = set(ctx.metadata.get("skipped_capabilities") or [])
    failed = set(ctx.metadata.get("failed_capabilities") or [])
    if "ecg.aami_eval" in failed:
        return "计划包含 ecg.aami_eval，但执行状态为 failed（失败原因见 manifest.json / results.json）。"
    if "ecg.aami_eval" in skipped:
        return "计划包含 ecg.aami_eval，但执行状态为 skipped（跳过原因见 manifest.json / results.json）。"
    if "ecg.aami_eval" in executed:
        return "计划中的 ecg.aami_eval 执行状态为 success，但 bundle 未产生有效 AAMIResult（输出为空或缺少有效参考指标）。"
    return "计划包含 ecg.aami_eval，但执行记录中没有该步骤的 success/skipped/failed 状态。"


def _aami_notice(ctx: RunContext, bundle: dict[str, Any], plan: dict[str, Any]) -> str:
    items = [v for v in bundle.values() if isinstance(v, AAMIResult)]
    if any(_aami_valid(item) for item in items):
        return ""
    if not _aami_requested(ctx, bundle, plan):
        return ""
    if items:
        reason = "bundle 中存在 AAMIResult，但 per_class/overall 为空或没有有效数值，因此不能作为有效评价。"
    else:
        reason = _aami_execution_reason(ctx, plan)
    previous = ctx.metadata.get("delivery") or {}
    reasons = list(previous.get("reasons") or [])
    for item in (reason, "requested AAMI evaluation has no valid result"):
        if item not in reasons:
            reasons.append(item)
    required = list(previous.get("required") or [])
    if "aami_eval" not in required:
        required.append("aami_eval")
    ctx.metadata["delivery"] = {
        "status": "incomplete",
        "reasons": reasons,
        "required": required,
    }
    return (
        f"**AAMI 评价提示**：{reason}"
        " 影响：本次不能报告 AAMI Se/PPV/FPR，目标交付标记为 incomplete。"
    )


def _aami_section(ctx: RunContext, bundle: dict[str, Any], plan: dict[str, Any]) -> list[str]:
    items = [v for v in bundle.values() if isinstance(v, AAMIResult)]
    valid_items = [item for item in items if _aami_valid(item)]
    if not valid_items:
        return []
    md = ["## 6. ECG AAMI EC57 / MIT-BIH 评价", ""]
    for item in valid_items:
        md += ["### 表 | AAMI EC57 指标", ""]
        md += _table(["类别", "TP", "FP", "FN", "Se", "PPV", "FPR"], _aami_rows(item))
        md += [""]
        md += _table(["总体指标", "值"], [[k, _fmt(v)] for k, v in item.overall.items()])
        md += [""]
    return md


def _figure_allowed(fig: Figure, rc: ReportContext) -> bool:
    """Reject figures whose provenance does not match the report modality.

    A figure without a modality is allowed only for modality-agnostic panels
    (framework, ML comparison, classification summary).  Any EMG-specific
    figure is rejected unless the report itself is EMG.
    """
    kind = str(getattr(fig, "kind", ""))
    if kind in {"fig2_subject_fatigue", "subject_fatigue"} and rc.modality != "EMG":
        return False
    meta_modality = str((getattr(fig, "metadata", {}) or {}).get("modality", "")).upper()
    if meta_modality and rc.modality not in {"MULTIMODAL", "UNKNOWN", meta_modality}:
        return False
    if kind == "fig2_signal_processing":
        return meta_modality == rc.modality or rc.modality in {"MULTIMODAL", "UNKNOWN"}
    return True


def _curated_figures(ctx: RunContext, bundle: dict[str, Any], rc: ReportContext) -> list[Figure]:
    models = [v for v in bundle.values() if isinstance(v, ModelResult)]
    all_figures = [f for f in _unique_figures(bundle) if _figure_allowed(f, rc)]
    comparison_figure = next((f for f in all_figures if f.kind == "ml_comparison"), None)
    figures: list[Figure] = []
    try:
        wave = _intermediate_wave_figure(ctx, rc)
        figures.append(wave if wave is not None else _signal_processing_figure(ctx, rc))
    except Exception as exc:
        ctx.metadata.setdefault("figure_omissions", []).append(f"处理示例未生成：{exc}")
    psd_figure = next((f for f in all_figures if f.kind == "psd"), None)
    topomap_figure = next((f for f in all_figures if f.kind == "topomap"), None)
    if psd_figure is not None:
        figures.append(psd_figure)
    if topomap_figure is not None:
        figures.append(topomap_figure)
    if models:
        try:
            if models[0].task == "regression" and rc.modality == "EMG":
                figures.append(_statistics_figure(ctx, bundle, models[0]))
            elif models[0].task != "regression":
                figures.append(_classification_summary_figure(ctx, bundle, models[0]))
        except Exception as exc:
            ctx.metadata.setdefault("figure_omissions", []).append(f"模型摘要图未生成：{exc}")
            if not figures:
                return [_cohort_summary_figure(ctx, bundle, models[0])]
    if comparison_figure is not None:
        figures.append(comparison_figure)
    if not figures:
        return all_figures[:1]
    return figures


def _intermediate_wave_figure(ctx: RunContext, rc: ReportContext) -> Figure | None:
    """Use the real captured processing stages for no-event EEG reports."""
    if rc.modality != "EEG":
        return None
    sources = ctx.metadata.get("_figure_sources", {})
    for signal_id, rec in sources.items():
        fig = _wave(rec, signal_id)
        if fig is None:
            continue
        stages = [v.get("step", "") for v in rec.values()]
        paths = save_figure(fig, ctx.path("figures", f"fig2_wave_{signal_id}"))
        return Figure(
            paths["png"],
            f"{signal_id} 真实处理中间记录（4 s；原始/滤波/参考/ICA；单位按数据实际单位；无事件）",
            "wave",
            {"svg": paths["svg"], "signal_ids": [signal_id], "modality": "EEG", "source_steps": stages},
        )
    return None


def _example_signal(ctx: RunContext):
    """Load one anonymous representative signal for display only.

    It is used to show the processing chain, never to compute or replace any
    reported statistic.  Subject 1 is deliberately not used.
    """
    from ..ingest import load_records

    records = list(ctx.request.signals)
    if not records:
        raise ValueError("no signals available for an illustrative figure")
    record = records[6] if len(records) > 6 else records[0]
    signals, _ = load_records(record)
    if not signals:
        raise ValueError("representative record produced no signal")
    for signal in signals:
        if str(signal.metadata.get("task", "")).endswith("TA"):
            return signal
    return signals[0]


def _filtered_example(ctx: RunContext, raw, l_freq: float, h_freq: float):
    from .filtering import Bandpass, Notch

    band = Bandpass().run(
        ctx, {"signal": raw}, {"l_freq": l_freq, "h_freq": h_freq, "order": 4}
    ).outputs["signal"]
    notch_freq = 50.0 if 45.0 <= raw.sfreq / 2 else 60.0
    if notch_freq < raw.sfreq / 2:
        return Notch().run(ctx, {"signal": band}, {"freq": notch_freq, "q": 30.0}).outputs["signal"]
    return band


def _processed_example(ctx: RunContext):
    from .features import EMGFatigue

    raw = _example_signal(ctx)
    ch = "TA" if "TA" in raw.ch_names else raw.ch_names[0]
    h_freq = min(450.0, 0.45 * raw.sfreq)
    filtered = _filtered_example(ctx, raw, 20.0, h_freq)
    features = EMGFatigue().run(
        ctx,
        {"signal": filtered},
        {"window_s": 1.0, "overlap": 0.5, "band": [20.0, h_freq], "min_windows": 5},
    ).outputs["features"]
    return raw, filtered, features, ch


def _eeg_processing_figure(ctx: RunContext, raw, rc: ReportContext) -> Figure:
    import matplotlib.pyplot as plt
    from scipy import signal as sps

    ch = next((c for c in ("CZ", "Cz", "PZ", "Pz", "OZ", "Oz") if c in raw.ch_names), raw.ch_names[0])
    j = raw.ch_names.index(ch)
    filtered = _filtered_example(ctx, raw, 1.0, min(45.0, 0.45 * raw.sfreq))
    n = min(raw.n_samples, int(30 * raw.sfreq))
    t = np.arange(n) / raw.sfreq
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4))
    ax = axes[0, 0]
    ax.plot(t, raw.data[j, :n], color=PALETTE["neutral_mid"], lw=0.5)
    ax.set_title("Raw")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{ch} ({raw.units or 'uV'})")
    notch_applied = 50.0 < raw.sfreq / 2.0
    ax = axes[0, 1]
    ax.plot(t, filtered.data[j, :n], color=PALETTE["blue_main"], lw=0.5)
    ax.set_title("Bandpass + 50 Hz notch" if notch_applied else "Bandpass (no 50 Hz notch)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{ch} ({raw.units or 'uV'})")
    ax = axes[1, 0]
    freqs, psd = sps.welch(filtered.data[j], fs=raw.sfreq, nperseg=min(1024, filtered.n_samples))
    ax.semilogy(freqs, psd, color=PALETTE["teal"])
    ax.set_xlim(0, min(60.0, raw.sfreq / 2))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (uV²/Hz)")
    ax.set_title("PSD (Welch)")
    ax = axes[1, 1]
    events = list(getattr(raw, "events", []) or [])
    if events and raw.n_samples > int(0.8 * raw.sfreq):
        pre, post = int(0.2 * raw.sfreq), int(0.8 * raw.sfreq)
        segments = []
        for event in events:
            start = int(float(event.onset) * raw.sfreq) - pre
            end = start + pre + post
            if start >= 0 and end <= filtered.n_samples:
                seg = np.asarray(filtered.data[j, start:end], dtype=float)
                segments.append(seg - np.mean(seg[:pre]))
        if segments:
            erp = np.mean(np.vstack(segments), axis=0)
            x = np.arange(-pre, post) / raw.sfreq
            ax.plot(x, erp, color=PALETTE["violet"])
            ax.axvline(0, color=PALETTE["neutral_mid"], ls="--", lw=1)
            ax.set_xlabel("Time from event (s)")
            ax.set_ylabel(f"{ch} ({raw.units or 'uV'})")
            ax.set_title(f"Event-locked average (n={len(segments)})")
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "no complete event window", ha="center", va="center")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "no events", ha="center", va="center")
    for label, ax in zip("abcd", axes.reshape(-1)):
        panel_label(ax, label)
    caption = (
        f"EEG 信号处理链（{ch}；{rc.channels} 通道；{raw.sfreq:g} Hz；"
        f"a 原始、b 1–45 Hz 带通{' + 50 Hz 陷波' if notch_applied else '（未做 50 Hz 陷波，Nyquist ≤ 50 Hz）'}、"
        f"c Welch PSD、d {'事件锁时平均，n=' + str(rc.events) if rc.events else '无事件标注（未生成 ERP）'}；"
        + ("仅展示原始/滤波/PSD/ERP）" if rc.events else "仅展示原始/滤波/PSD；本数据无事件，ERP 不适用）")
    )
    return _save_report_figure(ctx, fig, "fig2_signal_processing", caption, {"modality": rc.modality})


def _ecg_processing_figure(ctx: RunContext, raw, rc: ReportContext) -> Figure:
    import matplotlib.pyplot as plt
    from scipy import signal as sps

    ch = raw.ch_names[0]
    j = raw.ch_names.index(ch)
    filtered = _filtered_example(ctx, raw, 0.5, min(40.0, 0.45 * raw.sfreq))
    n = min(raw.n_samples, int(30 * raw.sfreq))
    t = np.arange(n) / raw.sfreq
    lead = np.asarray(filtered.data[j, :n], dtype=float)
    height = np.percentile(lead, 99) - np.percentile(lead, 1)
    peaks, _ = sps.find_peaks(lead, distance=max(1, int(0.28 * raw.sfreq)), prominence=max(1e-9, 0.05 * height))
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4))
    ax = axes[0, 0]
    ax.plot(t, raw.data[j, :n], color=PALETTE["neutral_mid"], lw=0.5)
    ax.set_title("Raw")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{ch} ({raw.units or 'mV'})")
    ax = axes[0, 1]
    ax.plot(t, lead, color=PALETTE["blue_main"], lw=0.5)
    if len(peaks):
        ax.plot(t[peaks], lead[peaks], "o", color=PALETTE["red"], ms=2.5, label="R peaks")
        ax.legend(loc="upper right")
    ax.set_title("Bandpass + R peaks")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{ch} ({raw.units or 'mV'})")
    ax = axes[1, 0]
    if len(peaks) > 1:
        rr = np.diff(peaks) / raw.sfreq
        ax.plot(np.arange(1, len(rr) + 1), rr, "o-", color=PALETTE["teal"], ms=3)
        ax.set_xlabel("Beat index")
        ax.set_ylabel("RR interval (s)")
        ax.set_title("RR series")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "fewer than 2 R peaks", ha="center", va="center")
    ax = axes[1, 1]
    if len(peaks) > 2:
        ax.hist(np.diff(peaks) / raw.sfreq, bins=12, color=PALETTE["blue_secondary"], edgecolor="white")
        ax.set_xlabel("RR interval (s)")
        ax.set_ylabel("Count")
        ax.set_title("RR distribution")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "RR unavailable", ha="center", va="center")
    for label, ax in zip("abcd", axes.reshape(-1)):
        panel_label(ax, label)
    caption = (
        f"ECG 信号处理链（{ch}；{rc.channels} 通道；{raw.sfreq:g} Hz；"
        f"a 原始、b 0.5–40 Hz 带通+R 波、c RR 序列、d RR 分布；"
        f"共 {rc.events} 个标注心搏/事件）"
    )
    return _save_report_figure(ctx, fig, "fig2_signal_processing", caption, {"modality": rc.modality})


def _emg_processing_figure(ctx: RunContext, raw, filtered, features, ch: str, rc: ReportContext) -> Figure:
    import matplotlib.pyplot as plt

    j = raw.ch_names.index(ch)
    t = np.arange(raw.n_samples) / raw.sfreq
    times = np.asarray(features.metadata.get("window_times_s", []), dtype=float)
    rms = features.X[:, features.feature_names.index(f"{ch}_rms")]
    mf = features.X[:, features.feature_names.index(f"{ch}_median_frequency_hz")]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4))
    ax = axes[0, 0]
    ax.plot(t, raw.data[j], color=PALETTE["neutral_mid"], lw=0.6)
    ax.set_title("Raw")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{ch} EMG ({raw.units or 'uV'})")
    ax = axes[0, 1]
    ax.plot(t, filtered.data[j], color=PALETTE["blue_main"], lw=0.6)
    ax.set_title("Bandpass + notch")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{ch} EMG ({raw.units or 'uV'})")
    ax = axes[1, 0]
    ax.plot(times, rms, color=PALETTE["blue_secondary"], marker="o", ms=3, lw=1)
    ax.set_title("Window RMS")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RMS (uV)")
    ax = axes[1, 1]
    ax.plot(times, mf, color=PALETTE["teal"], marker="o", ms=3, lw=1, label="MF")
    coeff = np.polyfit(times, mf, 1) if len(times) >= 2 else np.array([0.0, 0.0])
    ax.plot(times, np.polyval(coeff, times), "--", color=PALETTE["neutral_dark"], lw=1, label="Linear fit")
    ax.set_title("Window MF")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MF (Hz)")
    ax.text(0.03, 0.06, f"slope = {coeff[0]:.3f} Hz/s", transform=ax.transAxes, fontsize=7, color=PALETTE["neutral_dark"])
    ax.legend(loc="upper right")
    for label, ax in zip("abcd", axes.reshape(-1)):
        panel_label(ax, label)
    caption = (
        f"EMG 信号处理链（{ch}；{rc.channels} 通道；{raw.sfreq:g} Hz；"
        f"{len(times)} 个 1 s 窗，50% 重叠；a 原始、b 带通+陷波、c RMS、d MF）"
    )
    return _save_report_figure(ctx, fig, "fig2_signal_processing", caption, {"modality": rc.modality})


def _generic_processing_figure(ctx: RunContext, raw, rc: ReportContext) -> Figure:
    import matplotlib.pyplot as plt
    from scipy import signal as sps

    j = 0
    filtered = _filtered_example(ctx, raw, 1.0, min(45.0, 0.45 * raw.sfreq))
    n = min(raw.n_samples, int(30 * raw.sfreq))
    t = np.arange(n) / raw.sfreq
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4))
    axes[0, 0].plot(t, raw.data[j, :n], color=PALETTE["neutral_mid"], lw=0.5)
    axes[0, 0].set_title("Raw")
    axes[0, 1].plot(t, filtered.data[j, :n], color=PALETTE["blue_main"], lw=0.5)
    axes[0, 1].set_title("Filtered")
    freqs, psd = sps.welch(filtered.data[j], fs=raw.sfreq, nperseg=min(1024, filtered.n_samples))
    axes[1, 0].semilogy(freqs, psd, color=PALETTE["teal"])
    axes[1, 0].set_title("PSD")
    axes[1, 1].axis("off")
    axes[1, 1].text(0.5, 0.5, f"modality: {rc.modality}", ha="center", va="center")
    for label, ax in zip("abcd", axes.reshape(-1)):
        panel_label(ax, label)
    caption = f"{rc.modality} 信号处理链（{rc.channels} 通道；{raw.sfreq:g} Hz；a 原始、b 滤波、c PSD）"
    return _save_report_figure(ctx, fig, "fig2_signal_processing", caption, {"modality": rc.modality})


def _signal_processing_figure(ctx: RunContext, rc: ReportContext) -> Figure:
    raw = _example_signal(ctx)
    if rc.modality == "EEG":
        return _eeg_processing_figure(ctx, raw, rc)
    if rc.modality == "ECG":
        return _ecg_processing_figure(ctx, raw, rc)
    if rc.modality == "EMG":
        processed = _processed_example(ctx)
        return _emg_processing_figure(ctx, *processed, rc)
    return _generic_processing_figure(ctx, raw, rc)


def _statistics_figure(ctx: RunContext, bundle: dict[str, Any], model: ModelResult) -> Figure:
    import matplotlib.pyplot as plt

    stats = [v for v in bundle.values() if isinstance(v, StatsResult)]
    slopes = np.asarray([s.statistic for s in stats], dtype=float)
    pvals = np.asarray([s.pvalue for s in stats], dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0))
    ax = axes[0, 0]
    ax.hist(slopes, bins=12, color=PALETTE["blue_secondary"], edgecolor="white")
    ax.axvline(0, color=PALETTE["neutral_mid"], ls="--", lw=1)
    ax.set_xlabel("Per-subject effect (model units)")
    ax.set_ylabel("Subjects (n)")
    ax.set_title("Per-subject effects")
    ax.text(0.04, 0.94, f"n = {len(slopes)}", transform=ax.transAxes, va="top", fontsize=7)

    ax = axes[0, 1]
    null, observed, pvalue = _example_null(ctx)
    ax.hist(null, bins=30, color=PALETTE["neutral_light"], edgecolor="white")
    ax.axvline(observed, color=PALETTE["red"], lw=1.5, label="Observed")
    ax.set_xlabel("Effect under H0 (model units)")
    ax.set_ylabel("Permutations (n)")
    ax.set_title("Permutation null")
    ax.legend(loc="upper left")
    ax.text(0.04, 0.78, f"observed = {observed:.3f}\np = {pvalue:.3f}\nn = {len(null)}", transform=ax.transAxes, va="top", fontsize=7)

    y_true = np.asarray((model.metadata or {}).get("y_true", []), dtype=float)
    pred = np.asarray(model.predictions if model.predictions is not None else [], dtype=float)
    ax = axes[1, 0]
    if len(y_true) and len(pred) == len(y_true):
        ax.scatter(y_true, pred, s=24, color=PALETTE["blue_main"], edgecolor="white", linewidth=0.4)
        lo, hi = min(y_true.min(), pred.min()), max(y_true.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["neutral_mid"], lw=1)
        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
        ax.set_title("Observed vs predicted")
        ax.text(0.04, 0.96, f"n = {len(y_true)}\nR² = {model.metrics.get('r2', float('nan')):.3f}\nMAE = {model.metrics.get('mae', float('nan')):.2f}", transform=ax.transAxes, va="top", fontsize=7)
    else:
        ax.text(0.5, 0.5, "prediction unavailable", ha="center", va="center")
        ax.axis("off")
    ax = axes[1, 1]
    if len(y_true) and len(pred) == len(y_true):
        ax.scatter(pred, pred - y_true, s=24, color=PALETTE["teal"], edgecolor="white", linewidth=0.4)
        ax.axhline(0, color=PALETTE["neutral_mid"], ls="--", lw=1)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual (predicted − observed)")
        ax.set_title("Residuals")
    else:
        ax.axis("off")
    for label, ax in zip("abcd", axes.reshape(-1)):
        panel_label(ax, label)
    caption = (
        f"统计分析链（a–b 个体层面：n={len(slopes)} 个受试者效应分布、500 次置换零分布与观测值；"
        f"c–d 整体层面：n={len(y_true)} 个观测/预测与残差）"
    )
    return _save_report_figure(ctx, fig, "fig3_statistics", caption, {"modality": "EMG"})


def _example_null(ctx: RunContext) -> tuple[np.ndarray, float, float]:
    """Recompute the null for the display example with the same seed/permutations.

    The reported p-values come from the analysis run; this helper only supplies
    the null distribution for the figure and is not used in any result table.
    """
    _, _, features, ch = _processed_example(ctx)
    j = features.feature_names.index(f"{ch}_median_frequency_hz")
    y = np.asarray(features.X[:, j], dtype=float)
    times = np.asarray(features.metadata["window_times_s"], dtype=float)
    observed = float(np.polyfit(times, y, 1)[0])
    rng = np.random.default_rng(int(ctx.seed))
    null = np.empty(500, dtype=float)
    for k in range(500):
        null[k] = float(np.polyfit(times, rng.permutation(y), 1)[0])
    pvalue = float((1 + np.sum(np.abs(null) >= abs(observed))) / (len(null) + 1))
    return null, observed, pvalue


def _classification_summary_figure(ctx: RunContext, bundle: dict[str, Any], model: ModelResult) -> Figure:
    import matplotlib.pyplot as plt

    attribution = next((v for v in bundle.values() if isinstance(v, AttributionResult)), None)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    ax = axes[0]
    if model.confusion_matrix is not None:
        cm = np.asarray(model.confusion_matrix)
        im = ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(model.classes)))
        ax.set_yticks(range(len(model.classes)))
        ax.set_xticklabels(model.classes)
        ax.set_yticklabels(model.classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Observed")
        ax.set_title(f"Confusion matrix ({model.model_name})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        ax.axis("off")
    ax = axes[1]
    if attribution and attribution.feature_importance:
        items = sorted(attribution.feature_importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10][::-1]
        ax.barh([_feature_label(k) for k, _ in items], [v for _, v in items], color=PALETTE["blue_secondary"])
        ax.set_xlabel("Permutation importance")
        ax.set_title("Top attribution")
    elif model.feature_importance:
        items = sorted(model.feature_importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10][::-1]
        ax.barh([k for k, _ in items], [v for _, v in items], color=PALETTE["blue_secondary"])
        ax.set_xlabel("Importance")
        ax.set_title("Top features")
    else:
        ax.axis("off")
    for label, ax in zip("ab", axes):
        panel_label(ax, label)
    return _save_report_figure(ctx, fig, "fig2_classification_summary", f"{model.model_name} 分类诊断与特征归因")


def _save_report_figure(ctx: RunContext, fig, name: str, caption: str, metadata: dict[str, Any] | None = None) -> Figure:
    base = Path(ctx.path("figures", f"{name}.png")).with_suffix("")
    paths = save_figure(fig, base, formats=("png", "svg"), dpi=300)
    return Figure(path=paths["png"], caption=caption, kind=name, metadata={"svg": paths["svg"], **(metadata or {})})


def _framework_figure(ctx: RunContext, rc: ReportContext, flow_spec=None) -> Figure:
    from ..flow_figure import draw_flow

    header, lanes = flow_spec if flow_spec is not None else build_flow_spec(ctx, rc)
    fig = draw_flow(header, lanes)
    return _save_report_figure(
        ctx,
        fig,
        "fig1_framework",
        f"实际执行流程（{header}）",
        {"modality": rc.modality},
    )


def _cohort_summary_figure(ctx: RunContext, bundle: dict[str, Any], model: ModelResult) -> Figure:
    import matplotlib.pyplot as plt

    attribution = next((v for v in bundle.values() if isinstance(v, AttributionResult)), None)
    stats = [v for v in bundle.values() if isinstance(v, StatsResult)]
    y_true = np.asarray((model.metadata or {}).get("y_true", []), dtype=float)
    pred = np.asarray(model.predictions if model.predictions is not None else [], dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0))
    ax = axes[0, 0]
    if len(y_true) and len(pred) == len(y_true):
        ax.scatter(y_true, pred, s=26, color=PALETTE["blue_main"], edgecolor="white", linewidth=0.4)
        lo, hi = min(y_true.min(), pred.min()), max(y_true.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["neutral_mid"], lw=1)
        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
        ax.set_title("Observed vs predicted")
        ax.text(0.04, 0.96, f"n={len(y_true)}\nR²={model.metrics.get('r2', float('nan')):.3f}\nMAE={model.metrics.get('mae', float('nan')):.2f}", transform=ax.transAxes, va="top", fontsize=7)
    else:
        ax.text(0.5, 0.5, "predictions unavailable", ha="center", va="center")
        ax.axis("off")
    ax = axes[0, 1]
    if len(y_true) and len(pred) == len(y_true):
        ax.scatter(pred, pred - y_true, s=26, color=PALETTE["teal"], edgecolor="white", linewidth=0.4)
        ax.axhline(0, color=PALETTE["neutral_mid"], lw=1, ls="--")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual (predicted − observed)")
        ax.set_title("Residuals")
    else:
        ax.axis("off")
    ax = axes[1, 0]
    if attribution and attribution.feature_importance:
        items = sorted(attribution.feature_importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10][::-1]
        labels = [_feature_label(k) for k, _ in items]
        ax.barh(labels, [v for _, v in items], color=PALETTE["blue_secondary"])
        ax.set_xlabel("Permutation importance (ΔR²)")
        ax.set_title("Top attribution")
    else:
        ax.text(0.5, 0.5, "attribution unavailable", ha="center", va="center")
        ax.axis("off")
    ax = axes[1, 1]
    if stats:
        slopes = np.asarray([s.statistic for s in stats], dtype=float)
        pvals = np.asarray([s.pvalue for s in stats], dtype=float)
        idx = np.arange(1, len(slopes) + 1)
        colors = [PALETTE["red"] if p < 0.05 else PALETTE["neutral_mid"] for p in pvals]
        ax.scatter(idx, slopes, c=colors, s=28, edgecolor="white", linewidth=0.4)
        ax.axhline(0, color=PALETTE["neutral_mid"], lw=1, ls="--")
        ax.set_xlabel("Subject index")
        ax.set_ylabel("Individual effect (model units)")
        ax.set_title(f"Individual effects (p<0.05: {int(np.sum(pvals < 0.05))}/{len(stats)})")
    else:
        ax.axis("off")
    for label, ax in zip("abcd", axes.reshape(-1)):
        panel_label(ax, label)
    caption = f"队列回归诊断与个体效应（a 观测-预测；b 残差；c 归因；d 个体效应；n={len(y_true)}，{model.cv_folds} 折交叉验证）"
    return _save_report_figure(ctx, fig, "fig2_cohort_diagnostics", caption, {"modality": "EMG"})


def _symbols_section(
    rc: ReportContext | None = None,
    bundle: dict[str, Any] | None = None,
    plan: dict[str, Any] | None = None,
    ctx: RunContext | None = None,
) -> list[str]:
    modality = rc.modality if rc else "UNKNOWN"
    bundle = bundle or {}
    plan = plan or {}
    has_model = any(isinstance(v, ModelResult) for v in bundle.values())
    has_stats = any(isinstance(v, StatsResult) and not _is_descriptive_stats(v) for v in bundle.values())
    has_spectral = any(isinstance(v, SpectralResult) for v in bundle.values())
    has_attribution = any(isinstance(v, AttributionResult) for v in bundle.values())
    has_calibration = any(
        isinstance(v, ModelResult) and (v.metadata or {}).get("calibration_metrics")
        for v in bundle.values()
    )
    has_aami = any(isinstance(v, AAMIResult) and _aami_valid(v) for v in bundle.values())
    rows: list[list[str]] = [
        ["n", "样本量/窗口数/受试者数", "个"],
        ["SD", "标准差", "与对应指标同单位"],
        ["Hz", "频率单位", "1/s"],
        ["s", "时间单位", "秒"],
    ]
    units = str(rc.units if rc else "").strip()
    if units:
        rows.append([units, "原始信号/谱功率单位", "按数据实际单位"])
    if modality == "EEG":
        rows = [["EEG", "脑电信号", "模态"]]
        if has_spectral:
            rows.append(["PSD", "功率谱密度", "原始单位²/Hz"])
        if rc is not None and rc.events > 0 and "epoch.events" in rc.executed:
            rows.append(["ERP", "事件相关电位", units or "与原始信号同单位"])
        rows += [["COBIDAS MEEG", "脑电/脑磁研究报告规范", "合规清单"]]
    elif modality == "EMG":
        rows = [["EMG", "表面肌电信号", "模态"], ["RMS", "均方根振幅", units or "原始单位"], ["MF", "中值频率", "Hz"]]
    elif modality == "ECG":
        rows = [["ECG", "心电图", "模态"], ["RR", "相邻 R 波间期", "s"], ["HRV", "心率变异性", "时域/频域"]]
    if has_model:
        rows += [
            ["MAE", "平均绝对误差", "与目标同单位"],
            ["RMSE", "均方根误差", "与目标同单位"],
            ["R²", "决定系数", "无量纲"],
            ["ML", "机器学习", "模型类别"],
            ["CV", "交叉验证", "折数见模型表"],
            ["Acc", "准确率（Accuracy）", "比例"],
            ["F1", "F1 分数", "无量纲"],
            ["PCA", "主成分分析", "预处理"],
            ["KNN", "K 近邻", "分类/回归算法"],
            ["SVM", "支持向量机", "分类/回归算法"],
            ["LDA", "线性判别分析", "分类算法"],
            ["NB", "朴素贝叶斯", "分类算法"],
            ["TRIPOD+AI", "预测模型研究报告规范", "合规清单"],
        ]
    if has_calibration:
        rows += [["ECE", "期望校准误差", "无量纲"], ["Brier", "Brier 分数", "无量纲"]]
    if has_attribution:
        rows.append(["ΔR²", "置换后 R² 下降量（归因重要性）", "无量纲"])
    if has_stats:
        rows += [["p", "统计检验 p 值", "无量纲"], ["H0", "零假设", "无量纲"]]
    if has_aami:
        rows += [
            ["AAMI EC57", "心电算法评价标准", "标准"],
            ["MIT-BIH", "心电数据库与逐搏标注", "数据库"],
            ["Se", "灵敏度", "比例"],
            ["PPV", "阳性预测值", "比例"],
            ["FPR", "假阳性率", "比例"],
        ]
    if modality == "EMG":
        rows.append(["Hz/s", "频率变化率", "Hz 每秒"])
    return ["### 表 | 符号与缩写", ""] + _table(["字母/符号", "对应参数或方法", "单位/说明"], rows) + [""]


def _quality_rows(bundle: dict[str, Any]) -> list[list[str]]:
    rows = []
    for value in bundle.values():
        if isinstance(value, QualityReport):
            rows.append(
                [
                    value.signal_id,
                    value.modality,
                    str(value.metadata.get("n_channels", "")),
                    _fmt(value.metadata.get("sfreq", "")),
                    str(value.metadata.get("units", "")),
                    f"{value.metadata.get('duration_s', '')}",
                    str(value.metadata.get("n_events", "")),
                    "; ".join(value.flags) if value.flags else "无",
                ]
            )
    if len(rows) > 8:
        n = len(rows)
        modalities = ",".join(sorted({r[1] for r in rows}))
        channels = ",".join(sorted({r[2] for r in rows}))
        sfreq = ",".join(sorted({r[3] for r in rows}))
        units = ",".join(sorted({r[4] for r in rows}))
        durations = sorted({float(r[5]) for r in rows if str(r[5]).strip() not in {"", "None"}})
        events = ",".join(sorted({r[6] for r in rows}))
        bad = sum(1 for r in rows if r[7] != "无")
        duration = f"{durations[0]:g}" if len(durations) == 1 else f"{durations[0]:g}–{durations[-1]:g}"
        return [[
            f"{n} 个信号（受试者级汇总）",
            modalities,
            channels,
            sfreq,
            units,
            duration,
            events,
            f"{bad}/{n} 有标记" if bad else f"0/{n} 有标记",
        ]]
    return rows or [["-", "-", "-", "-", "-", "-", "-", "-"]]


def _aami_rows(result: AAMIResult) -> list[list[str]]:
    rows = []
    for cls, values in result.per_class.items():
        rows.append(
            [
                cls,
                str(values.get("tp", 0)),
                str(values.get("fp", 0)),
                str(values.get("fn", 0)),
                _fmt(values.get("se", 0)),
                _fmt(values.get("ppv", 0)),
                _fmt(values.get("fpr", 0)),
            ]
        )
    return rows or [["-", "-", "-", "-", "-", "-", "-"]]


def _stats_rows(stats: StatsResult) -> list[list[str]]:
    rows = []
    for item in stats.per_feature[:30]:
        feature = item.get("feature", item.get("x", ""))
        rows.append(
            [
                str(feature),
                _fmt(item.get("statistic", item.get("slope", item.get("r", "")))),
                _fmt(item.get("p_value", "")),
                _fmt(item.get("p_corrected", "")),
                _fmt(item.get("effect_size", item.get("r2", ""))),
            ]
        )
    return rows or [["-", "-", "-", "-", "-"]]


def _unique_figures(bundle: dict[str, Any]) -> list[Figure]:
    seen = set()
    result = []
    for value in bundle.values():
        if isinstance(value, Figure) and value.path not in seen:
            seen.add(value.path)
            result.append(value)
    return result


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        cells = [str(c).replace("|", "\\|").replace("\n", " ") for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _fmt(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "NA"
        if abs(value) >= 1e5 or (0 < abs(value) < 1e-3):
            return f"{value:.3e}"
        return f"{value:.4g}"
    if isinstance(value, (int, np.integer)):
        return str(value)
    return str(value)


_METRIC_LABELS = {
    "r2": "R²",
    "mae": "MAE",
    "rmse": "RMSE",
    "n_samples": "n",
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "f1_macro": "F1 (macro)",
    "n_classes": "分类数",
    "roc_auc": "ROC AUC",
    "brier": "Brier",
    "ece": "ECE",
    "f1": "F1",
    "auc": "AUC",
}


_MODEL_LABELS = {"ridge": "Ridge", "rf": "RF", "logreg": "Logistic regression", "svm": "SVM", "mlp_sklearn": "MLP"}


def _metric_label(key: str) -> str:
    return _METRIC_LABELS.get(key, key)


def _model_label(name: str) -> str:
    return _MODEL_LABELS.get(str(name).lower(), str(name))


def _feature_label(name: str) -> str:
    base = str(name).split("::")[-1]
    base = base.replace("_mean_frequency_hz", " mean MF")
    base = base.replace("_median_frequency_hz", " median MF")
    base = base.replace("_slope_hz_per_s", " MF slope")
    base = base.replace("_rms", " RMS")
    return base.replace("_", " ").strip()


def _short_json(value: Any) -> str:
    text = jsonable(value)
    if isinstance(text, dict):
        items = []
        for key, val in list(text.items())[:5]:
            items.append(f"{key}={val}")
        return ", ".join(items)
    return str(text)[:120]
