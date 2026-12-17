"""Feature dimensionality reduction.

PCA here is for unsupervised inspection/visualization.  Supervised reduction in
the ML/DL path is fitted *inside* the cross-validation pipeline; this module is
not used to fit a reducer on the full labelled dataset before evaluation.
"""

from __future__ import annotations

import numpy as np

from ..contracts import CapabilitySpec, FeatureSet, ModuleResult, PortSpec, RunContext, SkipStep
from ..registry import register
from .util import BaseCapability, as_features, require_labels


@register("reduce.pca")
class PCA(BaseCapability):
    spec = CapabilitySpec(
        name="reduce.pca",
        version="1.0.0",
        title="PCA 降维/可视化",
        description="标准化后 PCA；输出变换特征与二维嵌入。仅为无监督用途，监督评估须在 CV 内拟合。",
        stage="reduce",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "输入特征")},
        output_ports={
            "features": PortSpec("features", "features", True, "PCA 变换后的特征"),
            "embedding": PortSpec("embedding", "any", True, "二维嵌入（n x 2）"),
            "model": PortSpec("model", "any", False, "解释方差等信息"),
        },
        params_schema={
            "type": "object",
            "properties": {
                "n_components": {"type": "integer", "minimum": 2},
                "whiten": {"type": "boolean"},
                "for_visualization": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        limitations=["无监督降维仍可能受批次/受试者结构影响；不能替代嵌套交叉验证"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        from sklearn.decomposition import PCA as SkPCA
        from sklearn.preprocessing import StandardScaler

        features = as_features(inputs["features"])
        n_samples, n_features = features.X.shape
        if n_samples < 2 or n_features < 2:
            raise SkipStep("PCA needs at least 2 samples and 2 features")
        n_components = int(params.get("n_components", min(2, n_features, n_samples)))
        n_components = max(1, min(n_components, n_features, n_samples - 1))
        X = StandardScaler().fit_transform(features.X)
        pca = SkPCA(n_components=n_components, whiten=bool(params.get("whiten", False)), random_state=ctx.seed)
        transformed = pca.fit_transform(X)
        embedding = transformed[:, : min(2, transformed.shape[1])]
        if embedding.shape[1] == 1:
            embedding = np.column_stack([embedding[:, 0], np.zeros(len(embedding))])
        out = FeatureSet(
            X=transformed,
            feature_names=[f"PC{i + 1}" for i in range(transformed.shape[1])],
            y=features.y,
            groups=features.groups,
            sample_ids=list(features.sample_ids),
            modality=features.modality,
            metadata={
                **features.metadata,
                "explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
                "fit_scope": "unsupervised_full_dataset_for_visualization_only",
            },
        )
        return ModuleResult(
            outputs={
                "features": out,
                "embedding": embedding,
                "model": {
                    "explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
                    "components": pca.components_.tolist(),
                },
            },
            metrics={"explained_variance": float(np.sum(pca.explained_variance_ratio_))},
        )


@register("reduce.lda")
class LDA(BaseCapability):
    spec = CapabilitySpec(
        name="reduce.lda",
        version="1.0.0",
        title="LDA 有监督降维",
        description="线性判别分析；仅在明确允许的探索模式下使用，不得在评估前对全量带标签数据拟合。",
        stage="reduce",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "输入特征")},
        output_ports={"features": PortSpec("features", "features", True, "LDA 变换后的特征")},
        params_schema={
            "type": "object",
            "properties": {"n_components": {"type": "integer", "minimum": 1}},
            "additionalProperties": False,
        },
        limitations=["高泄漏风险；默认计划不使用此步骤"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        features = as_features(inputs["features"])
        y = require_labels(features)
        n_classes = len(np.unique(y))
        n_components = int(params.get("n_components", max(1, n_classes - 1)))
        lda = LinearDiscriminantAnalysis(n_components=min(n_components, n_classes - 1))
        transformed = lda.fit_transform(features.X, y)
        out = FeatureSet(
            X=transformed,
            feature_names=[f"LD{i + 1}" for i in range(transformed.shape[1])],
            y=y,
            groups=features.groups,
            sample_ids=list(features.sample_ids),
            modality=features.modality,
            metadata={**features.metadata, "fit_scope": "supervised_full_dataset_exploratory_only"},
        )
        return ModuleResult(
            outputs={"features": out},
            warnings=["LDA was fitted on the full labelled dataset; do not use these features for unbiased evaluation"],
        )