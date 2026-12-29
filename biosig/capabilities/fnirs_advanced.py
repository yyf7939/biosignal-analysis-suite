"""Opt-in optical methods. Separately checkpointed, with explicit non-delivery."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from ..contracts import CapabilitySpec, ModuleResult, PortSpec, Signal, jsonable
from ..fnirs_options import CLEAN, GROUP, METHODS, SPACE
from ..registry import get_registry
from .util import BaseCapability


def _backend(method):
    if method in GROUP:
        from . import fnirs_group as backend
    elif method in SPACE:
        from . import fnirs_space as backend
    elif method in ("block", "glm"):
        from . import fnirs_task as backend
    else:
        from . import fnirs_network as backend
    return backend


def validate_options(options):
    for method, config in options.items():
        _backend(method).validate(method, config)


class OpticalMethod(BaseCapability):
    def __init__(self, method):
        self.method = method
        ports = {"result": PortSpec("result", "any", True, "专项结果、警告与未交付项")}
        if method in CLEAN:
            ports["signal"] = PortSpec("signal", "signal", True, "校正结果或标明失败的信号")
        inputs = {} if method in GROUP else {"signal": PortSpec("signal", "signal", True, "光学信号")}
        if method == "reconstruction":
            inputs["od"] = PortSpec("od", "any", False, "可用时为 ΔOD，否则为空字典")
        self.spec = CapabilitySpec(
            name="fnirs." + method, version="1.0.0",
            title="fNIRS " + METHODS[method][0], stage="feature",
            description="仅按明确请求执行 " + METHODS[method][0],
            modalities=("FNIRS", "EEG") if method == "multimodal" else ("FNIRS",),
            variadic_inputs=method in GROUP,
            input_ports=inputs,
            output_ports=ports,
            params_schema={"type": "object", "properties": {
                "config": {"type": "object"}, "cohort": {"type": "boolean"}},
                "required": ["config"], "additionalProperties": False},
        )

    def run(self, ctx, inputs, params):
        method = self.method
        signals = list(inputs.values()) if method in GROUP else [inputs["signal"]]
        if method == "reconstruction" and isinstance(inputs.get("od"), Signal):
            signals = [inputs["od"]]
        if not signals or not all(isinstance(s, Signal) for s in signals):
            raise ValueError("缺少 fNIRS 专项输入")
        blocked = [s.signal_id for s in signals if s.metadata.get("_fnirs_failed_cleanup")]
        if blocked:
            result = {"unmet": ["指定的去噪步骤未完整交付，停止依赖分析 " + "、".join(blocked)]}
        else:
            target = signals if method in GROUP else signals[0]
            result = _backend(method).analyze(target, method, params["config"])
        clean = result.pop("signal", None)
        unmet = result.setdefault("unmet", [])
        warnings = result.setdefault("warnings", [])
        if not result.get("tables") and not result.get("plots") and not unmet:
            unmet.append("没有可报告的结果。")
        outputs = {}
        if method in CLEAN:
            original = signals[0]
            if clean is None and not unmet:
                unmet.append("未返回校正信号。")
            if unmet:
                # Failure cannot be mistaken for a successful cleanup by descendant methods.
                src = clean if clean is not None else original
                clean = replace(src, metadata={**src.metadata, "_fnirs_failed_cleanup": method})
            if (clean.signal_id != original.signal_id or clean.data.shape != original.data.shape
                    or clean.ch_names != original.ch_names or clean.sfreq != original.sfreq
                    or np.any(~np.isfinite(original.data) & np.isfinite(clean.data))):
                raise ValueError("校正结果改变了原有掩码、通道或时间轴")
            outputs["signal"] = clean
        ids = [sig.signal_id for sig in signals]
        result.update(method="fnirs." + method, signal_ids=ids, signal_id="、".join(ids),
                      title=METHODS[method][0], config=params["config"])
        outputs["result"] = jsonable(result)
        return ModuleResult(outputs=outputs, warnings=warnings + unmet,
                            metrics={"tables": len(result.get("tables", [])), "unmet": len(unmet)})


for _method in METHODS:
    get_registry().register(OpticalMethod(_method))
