"""Bind a declared feature schema to a separately trusted external model."""

from dataclasses import replace
from pathlib import Path

from ...capabilities.explain_ml import _explicit_trusted_inputs
from ...capabilities.util import BaseCapability, as_features
from ...contracts import CapabilitySpec, ModelResult, ModuleResult, PortSpec


def validate_declaration(request, params):
    path = request.metadata.get("external_model_path")
    if not isinstance(path, str) or not path.strip() or Path(path).suffix.lower() != ".joblib":
        raise ValueError("请独立指定 metadata.external_model_path 和同一路径的 --trust-model")
    for key, count in (("classes", 2), ("feature_names", 1)):
        values = params.get(key)
        if (not isinstance(values, list) or len(values) < count
                or any(not isinstance(x, str) or not x.strip() for x in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"外部验证要求 {key} 为至少 {count} 个不重复的非空字符串")
    return Path(path).expanduser()


class ExternalInput(BaseCapability):
    spec = CapabilitySpec(
        name="ml.external_input", version="1.0.0", stage="ml",
        title="独立验证输入", description="仅检查授权和特征，不加载模型文件",
        modalities=("EEG", "EMG", "ECG"),
        input_ports={"features": PortSpec("features", "features", True, "有标签的独立特征")},
        output_ports={"features": PortSpec("features", "features", True, "有序特征"),
                      "model": PortSpec("model", "model", True, "获授权的外部模型声明")},
        params_schema={"type": "object", "additionalProperties": False,
                       "required": ["classes", "feature_names"],
                       "properties": {"classes": {"type": "array"}, "feature_names": {"type": "array"}}},
    )

    def run(self, ctx, inputs, params):
        raw = validate_declaration(ctx.request, params)
        trusted = _explicit_trusted_inputs(ctx)
        if not trusted or raw.resolve() not in trusted:
            raise ValueError("独立验证必须通过 --trust-model 明确授权相同模型文件")
        path = raw.resolve(strict=True)
        if path not in trusted or not path.is_file() or path.suffix.lower() != ".joblib":
            raise ValueError("授权模型不是可用的 .joblib 文件")
        fs = as_features(inputs["features"])
        classes, names = params["classes"], params["feature_names"]
        if fs.y is None or not len(fs.y) or any(str(y) not in classes for y in fs.y):
            raise ValueError("外部事件标签缺失或与模型类别不一致")
        indices = {name: idx for idx, name in enumerate(fs.feature_names)}
        if len(indices) != len(fs.feature_names) or not set(names).issubset(indices):
            raise ValueError("外部数据缺少所需特征或含有重复列名")
        features = replace(fs, X=fs.X[:, [indices[name] for name in names]], feature_names=list(names))
        model = ModelResult(task="classification", model_name=path.stem, backend="joblib",
                            metrics={}, cv_folds=0, classes=list(classes),
                            metadata={"model_path": str(path), "feature_names": list(names)})
        return ModuleResult(outputs={"features": features, "model": model})
