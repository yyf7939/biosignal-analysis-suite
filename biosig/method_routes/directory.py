"""Pair registered capabilities with their opt-in entry points and export limits."""
from __future__ import annotations

from . import catalog
from ..fnirs_options import METHODS
from ..intents import INTENT_MAP
from ..exporting.graph import export_blocker

_TEMPLATES = {
    "feature.eeg_basic": "eeg.basic", "feature.emg_basic": "emg.basic",
    "feature.fnirs_basic": "fnirs.basic", "tf.welch": "eeg.resting_power",
    "feature.connectivity": "eeg.connectivity", "causal.granger": "eeg.causal",
    "feature.hrv": "ecg.hrv", "tf.hilbert": "emg.activation",
    "feature.emg_onset": "emg.activation", "feature.emg_fatigue": "emg.fatigue",
    "feature.ecg_morphology": "ecg.morphology", "feature.ecg_delineation": "ecg.morphology",
    "feature.erp": "eeg.erp", "feature.erp_components": "eeg.erp",
    "tf.ersp": "eeg.time_frequency", "source.locate": "eeg.source",
    "sleep.stage": "eeg.sleep", "seizure.detect": "eeg.seizure",
    "feature.microstates": "eeg.microstates", "feature.fooof": "eeg.spectral_parameterization",
}
_EXPLICIT = {
    "tf.itpc": "metadata.eeg_optional.itpc", "tf.multitaper": "metadata.eeg_optional.multitaper",
    "feature.dfa": "metadata.eeg_optional.dfa", "stats.max_t": "metadata.eeg_optional.max_t",
    "ml.spatial_eval": "运动想象分类 + CSP", "ml.train_eval": "运动想象分类或手势分类",
    "dl.train_eval": "运动想象分类 + 深度学习", "dl.cnn": "运动想象分类 + CNN",
    "reduce.pca": "运动想象分类 + PCA", "explain.attribution": "运动想象分类 + 归因",
    "stats.permutation_test": "运动想象分类 + 置换检验",
    "stats.trend": "肌肉疲劳 + 趋势检验", "stats.describe": "HRV + 描述统计",
    "stats.correlation": "表格与已完成特征使用 biosig stats，独立试次使用 trial_correlation",
}


def directory(registry):
    signals = catalog()
    rows = []
    for spec in registry.specs():
        name = spec.name
        routes = {k: v for k, v in signals.items() if v["capability"] == name}
        entries = [{"key": f"metadata.signal_methods.{k}", **v} for k, v in routes.items()]
        if name.startswith("fnirs.") and name[6:] in METHODS:
            entries.append({"key": name, "aliases": METHODS[name[6:]]})
        if name in _TEMPLATES:
            intent = INTENT_MAP[_TEMPLATES[name]]
            entries.append({"key": intent.intent_id, "aliases": intent.keywords})
        if name in _EXPLICIT:
            entries.append({"key": _EXPLICIT[name]})
        role = ("分析入口" if entries else "展示或汇集" if name.startswith(("viz.", "bundle.", "report."))
                else "依赖步骤或底层能力")
        rows.append({**spec.to_dict(), "entries": entries, "role": role,
                     "export": export_blocker(name) or "需对成功历史的实际依赖、端口及源码适配做导出预览",
                     "verification": "目录按注册信息生成，未声明运行验收通过"})
    return rows
