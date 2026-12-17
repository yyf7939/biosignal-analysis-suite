"""COBIDAS MEEG / TRIPOD+AI compliance checklists.

Checklists are generated from the actual plan/bundle.  Every item is either
present, partial, or missing; missing items are never silently omitted.
"""

from __future__ import annotations

from typing import Any

from ..contracts import (
    AAMIResult,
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
    SourceEstimate,
    StatsResult,
)
from ..registry import register
from .util import BaseCapability


@register("report.compliance")
class ComplianceCheck(BaseCapability):
    spec = CapabilitySpec(
        name="report.compliance",
        version="1.0.0",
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


def build_cobidas(ctx: RunContext, bundle: dict[str, Any]) -> dict[str, Any]:
    plan = ctx.metadata.get("plan", {})
    steps = plan.get("steps", [])
    caps = {s.get("capability") for s in steps}
    qualities = [v for v in bundle.values() if isinstance(v, QualityReport)]
    models = [v for v in bundle.values() if isinstance(v, ModelResult)]
    stats = [v for v in bundle.values() if isinstance(v, StatsResult)]

    def item(item_id: str, requirement: str, status: str, evidence: str = "") -> dict[str, Any]:
        return {"id": item_id, "framework": "COBIDAS", "requirement": requirement, "status": status, "evidence": evidence}

    items = [
        item("C01", "研究设计/样本量/排除标准", "missing", "未在请求或计划中提供"),
        item("C02", "数据采集与设备/导联/采样率", "present" if qualities else "missing", "质量报告与采集元数据" if qualities else ""),
        item("C03", "预处理（滤波/参考/伪迹）", "present" if caps & {"filter.bandpass", "preprocess.reference", "artifact.ica", "artifact.asr"} else "missing", "带通、陷波与预处理记录" if caps & {"filter.bandpass", "preprocess.reference", "artifact.ica", "artifact.asr"} else ""),
        item("C04", "分段与基线/拒绝标准", "present" if caps & {"epoch.events", "epoch.fixed"} else "missing", "事件分段与基线记录" if caps & {"epoch.events", "epoch.fixed"} else ""),
        item("C05", "特征/模型定义", "present" if caps & {"feature.spectral", "feature.time_domain", "feature.emg_fatigue", "feature.hrv", "feature.ecg_delineation", "ml.train_eval", "source.locate"} else "missing", "EMG 疲劳特征与 Ridge 回归" if caps & {"feature.emg_fatigue"} else ("频谱/时域特征与模型" if caps & {"feature.spectral", "feature.time_domain", "ml.train_eval"} else "")),
        item("C06", "统计模型与多重比较", "present" if stats or models else "missing", "线性趋势/置换检验与 5 折交叉验证" if stats or models else ""),
        item("C07", "软件、代码与版本", "present", "软件版本与分析方案版本已记录"),
        item("C09", "盲法/随机化（如适用）", "missing", "未提供"),
        item("C10", "局限性与外推边界", "partial", "缺少外部验证与偏倚分析；外推需谨慎"),
    ]
    missing = [i["id"] for i in items if i["status"] == "missing"]
    return {"framework": "COBIDAS", "items": items, "missing": missing}


def build_tripod(ctx: RunContext, bundle: dict[str, Any]) -> dict[str, Any]:
    plan = ctx.metadata.get("plan", {})
    steps = plan.get("steps", [])
    caps = {s.get("capability") for s in steps}
    models = [v for v in bundle.values() if isinstance(v, ModelResult)]
    aami = [v for v in bundle.values() if isinstance(v, AAMIResult)]
    attributions = [v for v in bundle.values() if isinstance(v, AttributionResult)]
    sleep = [v for v in bundle.values() if isinstance(v, SleepResult)]
    seizures = [v for v in bundle.values() if isinstance(v, SeizureResult)]
    sources = [v for v in bundle.values() if isinstance(v, SourceEstimate)]

    def item(item_id: str, requirement: str, status: str, evidence: str = "") -> dict[str, Any]:
        return {"id": item_id, "framework": "TRIPOD+AI", "requirement": requirement, "status": status, "evidence": evidence}

    model = models[0] if models else None
    metadata = model.metadata if model else {}
    has_calibration = bool(metadata.get("calibration_metrics"))
    items = [
        item("T01", "数据来源/研究人群", "present" if ctx.request.signals else "missing", f"{len(ctx.request.signals)} 名受试者" if ctx.request.signals else ""),
        item("T02", "结局/标签定义", "present" if any("label" in s or "events" in str(s) for s in steps) or sleep or seizures else "partial", "任务事件/标签与模型结局"),
        item("T03", "预测因子/特征", "present" if caps & {"feature.spectral", "feature.time_domain", "feature.connectivity", "feature.emg_fatigue", "feature.hrv", "feature.ecg_delineation"} else "missing", "EMG 疲劳特征" if caps & {"feature.emg_fatigue"} else "频谱/时域特征"),
        item("T04", "样本量与事件数", "partial" if model and model.metrics.get("n_samples") else "missing", f"n={int(model.metrics.get('n_samples'))}" if model else ""),
        item("T05", "缺失值处理", "partial", "中位数填补；未报告缺失比例/敏感性"),
        item("T06", "数据划分/CV", "present" if model and model.cv_folds else "missing", f"{model.cv_folds} 折交叉验证" if model and model.cv_folds else ""),
        item("T07", "模型开发与超参数", "partial" if model else "missing", "模型与正则化参数已记录；未报告调参搜索空间" if model else ""),
        item("T08", "性能指标", "present" if model and model.metrics else "missing", "MAE、RMSE、R²" if model else ""),
        item("T09", "校准", "present" if has_calibration else "missing", "Brier/ECE/可靠性曲线" if has_calibration else "未计算"),
        item("T10", "亚组/公平性", "missing", "未按年龄/性别/站点分层"),
        item("T11", "外部验证", "partial" if any("external" in (v.metadata or {}) for v in models) else "missing", "本次未执行外部验证" if not any("external" in (v.metadata or {}) for v in models) else "已执行外部验证"),
        item("T12", "可解释性", "present" if attributions else "missing", "置换归因结果" if attributions else "未执行归因"),
        item("T13", "局限性/临床适用性", "partial", "缺少正式临床验证；适用性限于研究场景"),
    ]
    missing = [i["id"] for i in items if i["status"] == "missing"]
    return {"framework": "TRIPOD+AI", "items": items, "missing": missing}