"""COBIDAS MEEG / TRIPOD+AI compliance checklists.

Checklists are generated from the actual plan/bundle.  Every item is either
present, partial, or missing; missing items are never silently omitted.
"""

from __future__ import annotations

from typing import Any

from ..contracts import (
    AttributionResult,
    CapabilitySpec,
    ComplianceResult,
    ModelResult,
    ModuleResult,
    PortSpec,
    QualityReport,
    RunContext,
    SeizureResult,
    SleepResult,
    StatsResult,
)
from ..registry import register
from .util import BaseCapability


@register("report.compliance")
class ComplianceCheck(BaseCapability):
    spec = CapabilitySpec(
        name="report.compliance",
        version="1.0.1",
        title="COBIDAS/TRIPOD 合规检查",
        description="从计划与结果 bundle 生成 COBIDAS MEEG 与 TRIPOD+AI 条目，缺失项显式列出。",
        stage="report",
        modalities=("EEG", "EMG", "ECG", "ANY", "UNKNOWN"),
        input_ports={"bundle": PortSpec("bundle", "bundle", True, "结果 bundle")},
        output_ports={"compliance": PortSpec("compliance", "compliance", True, "合规清单")},
        params_schema={
            "type": "object",
            "properties": {"framework": {"type": "string", "enum": ["cobidas", "tripod", "both"]}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        bundle = inputs["bundle"]
        framework = params.get("framework", "both")
        items = []
        if framework in {"cobidas", "both"}:
            items.extend(build_cobidas(ctx, bundle)["items"])
        if framework in {"tripod", "both"}:
            items.extend(build_tripod(ctx, bundle)["items"])
        missing = [i["id"] for i in items if i["status"] == "missing"]
        result = ComplianceResult(framework=framework, items=items, missing=missing)
        return ModuleResult(outputs={"compliance": result}, metrics={"missing": len(missing)})


def _executed(ctx: RunContext, *prefixes: str) -> str:
    """Ignore planned, failed or passthrough steps when describing what ran."""
    caps = set(ctx.metadata.get("executed_capabilities", []))
    passed = ctx.metadata.get("passthrough_warnings", {})
    steps = ctx.metadata.get("plan", {}).get("steps", [])
    if passed and steps:
        completed = set(ctx.metadata.get("executed_step_ids", [])) - set(passed)
        caps = {s["capability"] for s in steps if s.get("step_id") in completed}
    return "、".join(sorted(c for c in caps if c.startswith(prefixes)))


def build_cobidas(ctx: RunContext, bundle: dict[str, Any]) -> dict[str, Any]:
    qualities = [v for v in bundle.values() if isinstance(v, QualityReport)]
    definitions = [v.test if isinstance(v, StatsResult) else v.model_name
                   for v in bundle.values() if isinstance(v, (StatsResult, ModelResult))]
    version = ctx.metadata.get("plan", {}).get("ruleset_version")
    preprocessing = _executed(ctx, "filter.", "preprocess.", "artifact.")
    epochs = _executed(ctx, "epoch.")
    features = _executed(ctx, "feature.", "ml.", "dl.", "source.", "reduce.")

    def item(item_id: str, requirement: str, status: str, evidence: str = "") -> dict[str, Any]:
        return {"id": item_id, "framework": "COBIDAS", "requirement": requirement, "status": status, "evidence": evidence}

    items = [
        item("C01", "研究设计/样本量/排除标准", "missing", "请补充研究设计资料"),
        item("C02", "数据采集与设备/导联/采样率", "partial" if qualities else "missing",
             f"已生成 {len(qualities)} 份质量报告，仍需核对采集信息" if qualities else ""),
        item("C03", "预处理（滤波/参考/伪迹）", "present" if preprocessing else "missing", preprocessing),
        item("C04", "分段与基线/拒绝标准", "partial" if epochs else "missing", epochs),
        item("C05", "特征/模型定义", "partial" if features else "missing", features),
        item("C06", "统计模型与多重比较", "partial" if definitions else "missing", "、".join(definitions)),
        item("C07", "软件、代码与版本", "partial" if version else "missing", f"规则版本 {version}" if version else ""),
        item("C09", "盲法/随机化（如适用）", "missing", "请另行核对研究设计"),
        item("C10", "局限性与外推边界", "partial", "仍需人工评估偏倚和适用范围"),
    ]
    missing = [i["id"] for i in items if i["status"] == "missing"]
    return {"framework": "COBIDAS", "items": items, "missing": missing}


def build_tripod(ctx: RunContext, bundle: dict[str, Any]) -> dict[str, Any]:
    models = [v for v in bundle.values() if isinstance(v, ModelResult)]
    attributions = [v for v in bundle.values() if isinstance(v, AttributionResult)]
    features = _executed(ctx, "feature.", "reduce.")
    labels = (_executed(ctx, "epoch.events") or any(m.classes for m in models)
              or any(isinstance(v, (SleepResult, SeizureResult)) for v in bundle.values()))
    samples = "、".join(f"{m.model_name} n={m.metrics['n_samples']}" for m in models
                       if m.metrics.get("n_samples") is not None)
    folds = "、".join(f"{m.model_name} {m.cv_folds} 折" for m in models if m.cv_folds)
    scores = "、".join(sorted({k for m in models for k in m.metrics if k != "n_samples"}))
    calibration = "、".join(m.model_name for m in models if m.metadata.get("calibration_metrics"))
    external = "、".join(m.model_name for m in models if m.metadata.get("external") is True)
    records = len(ctx.request.signals)

    def item(item_id: str, requirement: str, status: str, evidence: str = "") -> dict[str, Any]:
        return {"id": item_id, "framework": "TRIPOD+AI", "requirement": requirement, "status": status, "evidence": evidence}

    items = [
        item("T01", "数据来源/研究人群", "partial" if records else "missing",
             f"{records} 条输入记录，受试者人数待核对" if records else ""),
        item("T02", "结局/标签定义", "partial" if labels else "missing", "已有事件或分类结果" if labels else ""),
        item("T03", "预测因子/特征", "partial" if features else "missing", features),
        item("T04", "样本量与事件数", "partial" if samples else "missing", samples),
        item("T05", "缺失值处理", "missing", "请核对缺失比例与处理方法"),
        item("T06", "数据划分/CV", "partial" if folds else "missing", folds),
        item("T07", "模型开发与超参数", "partial" if models else "missing", "、".join(m.model_name for m in models)),
        item("T08", "性能指标", "present" if scores else "missing", scores),
        item("T09", "校准", "partial" if calibration else "missing", calibration),
        item("T10", "亚组/公平性", "missing", "请补充适用的分层分析信息"),
        item("T11", "外部验证", "partial" if external else "missing", external),
        item("T12", "可解释性", "present" if attributions else "missing", "已有归因结果" if attributions else ""),
        item("T13", "局限性/临床适用性", "partial", "适用范围和临床验证需人工核对"),
    ]
    missing = [i["id"] for i in items if i["status"] == "missing"]
    return {"framework": "TRIPOD+AI", "items": items, "missing": missing}
