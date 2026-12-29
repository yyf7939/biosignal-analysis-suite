"""Intent catalogue and goal resolution.

Intent resolution is deliberately separate from method selection: a goal may
match several intents, and the selector decides how to compose them.  A rule
can add a *route hint* to this stage, but the selector still owns the plan.
"""

from __future__ import annotations

from typing import Iterable

from .fnirs_options import METHODS as OPTICAL_METHODS
from .selection import electrical_goal, mentions
from .contracts import Intent, IntentMatch, IntentResolution


INTENTS: list[Intent] = [
    # The dedicated selector authorizes these, independently of keyword scoring.
    *[Intent("fnirs." + k, "FNIRS", labels[0], [], "fnirs_advanced")
      for k, labels in OPTICAL_METHODS.items()],
    *[Intent(f"{m}.basic", m.upper(), title + "基础分析",
             ["基础", "常规", "basic", title + "基础", "基础" + title, m + " basic", "basic " + m, m + "基础", "基础" + m],
             m + "_basic") for m, title in (("eeg", "脑电"), ("emg", "肌电"), ("ecg", "心电"), ("fnirs", "功能性近红外"))],
    Intent(
        "eeg.resting_power",
        "EEG",
        "静息态功率谱",
        ["静息", "resting", "alpha", "功率", "power", "psd", "频谱"],
        "eeg_resting_power",
        ["psd", "band_power", "topomap"],
    ),
    Intent(
        "eeg.erp",
        "EEG",
        "事件相关电位",
        ["erp", "事件相关电位", "诱发电位", "evoked potential", "p300"],
        "eeg_erp",
        ["erp_waveform"],
        labels_required=True,
    ),
    Intent(
        "eeg.motor_execution",
        "EEG",
        "运动执行分类",
        ["运动执行", "motor execution", "执行动作", "movement execution"],
        "eeg_motor_execution",
        ["classification", "confusion_matrix"],
        labels_required=True,
    ),
    Intent(
        "eeg.motor_imagery",
        "EEG",
        "运动想象分类",
        ["运动想象", "motor imagery", "mi"],
        "eeg_motor_imagery",
        ["classification", "confusion_matrix"],
        labels_required=True,
    ),
    Intent(
        "eeg.connectivity",
        "EEG",
        "功能连接",
        ["连接", "connectivity", "功能连接", "相干", "coherence", "wpli", "plv"],
        "eeg_connectivity",
        ["connectivity_matrix", "network_plot"],
    ),
    Intent(
        "eeg.causal",
        "EEG",
        "因果连接",
        ["因果", "causal", "granger", "格兰杰", "定向连接", "有效连接"],
        "eeg_causal",
        ["causal_matrix"],
    ),
    Intent(
        "eeg.source",
        "EEG",
        "EEG 源成像",
        ["源定位", "source imaging", "source localization", "sloreta", "源空间", "dipole"],
        "eeg_source",
        ["source_estimate"],
    ),
    Intent(
        "eeg.microstates",
        "EEG",
        "EEG 微状态",
        ["微状态", "microstate", "microstates"],
        "eeg_microstates",
        ["microstate_summary"],
    ),
    Intent(
        "eeg.spectral_parameterization",
        "EEG",
        "频谱参数化",
        ["aperiodic", "1/f", "fooof", "specparam", "频谱参数", "非周期"],
        "eeg_aperiodic",
        ["aperiodic_exponent", "peaks"],
    ),
    Intent(
        "eeg.sleep",
        "EEG",
        "睡眠分期",
        ["睡眠分期", "sleep staging", "sleep stage"],
        "eeg_sleep",
        ["hypnogram", "stage_summary"],
        labels_required=True,
    ),
    Intent(
        "eeg.seizure",
        "EEG",
        "癫痫检测",
        ["癫痫检测", "seizure detection", "发作检测", "epileptiform", "棘波检测"],
        "eeg_seizure",
        ["seizure_events"],
        labels_required=False,
    ),
    Intent(
        "eeg.time_frequency",
        "EEG",
        "时频分析",
        ["时频", "time-frequency", "time frequency", "ersp", "事件相关谱扰动", "小波", "wavelet", " spectrogram"],
        "eeg_time_frequency",
        ["tfr", "ersp"],
    ),
    Intent(
        "eeg.qc",
        "EEG",
        "脑电质量与伪迹",
        ["伪迹", "artifact", "眼电", "eog", "质量", "quality", "预处理"],
        "eeg_qc",
        ["quality_report", "psd"],
    ),
    Intent(
        "emg.fatigue",
        "EMG",
        "肌肉疲劳",
        ["疲劳", "fatigue", "耐力分析"],
        "emg_fatigue",
        ["fatigue_trend", "median_frequency"],
    ),
    Intent(
        "emg.cohort_risk",
        "EMG",
        "EMG 队列/BBS 回归",
        ["bbs", "berg", "跌倒风险", "fall risk", "队列回归", "cohort regression"],
        "emg_cohort",
        ["cohort_model", "regression_metrics"],
        labels_required=True,
    ),
    Intent(
        "emg.activation",
        "EMG",
        "激活起始",
        ["激活", "onset", "发力起始", "activation"],
        "emg_activation",
        ["onset_times", "envelope"],
    ),
    Intent(
        "emg.gesture",
        "EMG",
        "肌电手势分类",
        ["手势识别", "手势分类", "gesture classification", "gesture recognition", "动作识别"],
        "emg_gesture",
        ["classification", "confusion_matrix"],
        labels_required=True,
    ),
    Intent(
        "emg.qc",
        "EMG",
        "肌电质量",
        ["肌电质量", "emg qc", "伪迹", "饱和", "基线漂移"],
        "emg_qc",
        ["quality_report"],
    ),
    Intent(
        "ecg.hrv",
        "ECG",
        "心率变异性",
        ["hrv", "心率变异", "heart rate variability", "rmssd"],
        "ecg_hrv",
        ["hrv_metrics", "tachogram", "hrv_psd"],
    ),
    Intent(
        "ecg.arrhythmia",
        "ECG",
        "心律失常检测",
        ["心律失常", "arrhythmia", "房颤", "afib", "早搏", "ectopic", "节律异常"],
        "ecg_arrhythmia",
        ["detection_metrics", "rr_plot"],
        labels_required=True,
    ),
    Intent(
        "ecg.morphology",
        "ECG",
        "心电形态",
        ["形态分析", "心电形态", "morphology", "qrs", "st segment", "t波"],
        "ecg_morphology",
        ["qrs_features", "beat_plot"],
    ),
    Intent(
        "ecg.qc",
        "ECG",
        "心电质量",
        ["心电质量", "ecg qc", "基线漂移", "导联", "噪声"],
        "ecg_qc",
        ["quality_report"],
    ),
    Intent(
        "multimodal.stress",
        "ANY",
        "多模态应激/情绪",
        ["压力", "stress", "情绪", "emotion"],
        "multimodal_stress",
        ["fusion_stats", "multimodal_report"],
    ),
    Intent(
        "generic.explore",
        "ANY",
        "通用探索",
        ["探索", "explore", "总结", "summary"],
        "generic_explore",
        ["quality_report", "psd", "summary"],
    ),
]


INTENT_MAP = {intent.intent_id: intent for intent in INTENTS}


def resolve_intents(
    goal: str,
    modalities: Iterable[str],
    hints: Iterable[str] = (),
) -> IntentResolution:
    hints = list(hints)
    available = set(modalities)
    from .method_routes import legacy_parts
    goal_lower, excluded = legacy_parts(electrical_goal(goal) if "FNIRS" in available else goal)
    matches: list[IntentMatch] = []
    matched_any = False

    for intent in INTENTS:
        if intent.modality != "ANY" and intent.modality not in available:
            continue
        text = goal_lower
        if intent.intent_id == "eeg.time_frequency" and (
                mentions(excluded, "ersp") or "事件相关谱扰动" in excluded):
            continue
        if intent.intent_id == "eeg.connectivity":
            # Directed connectivity does not imply an additional wPLI analysis.
            for phrase in ("因果连接", "有效连接", "定向连接", "causal connectivity", "effective connectivity"):
                text = text.replace(phrase, "")
        hits: list[str] = []
        score = 0.0
        for keyword in intent.keywords:
            key = keyword.lower()
            if mentions(text, key) and not mentions(excluded, key):
                hits.append(keyword)
                score += max(1.0, min(3.0, len(key) / 3.0))
        if score > 0:
            matched_any = True
            matches.append(
                IntentMatch(
                    intent_id=intent.intent_id,
                    modality=intent.modality,
                    score=score,
                    matched_keywords=hits,
                    source="goal",
                )
            )

    for hint in hints:
        hint_lower = str(hint).strip().lower()
        hint_key = hint_lower.replace("_", " ").replace("-", " ")
        for intent in INTENTS:
            if intent.modality != "ANY" and intent.modality not in available:
                continue
            if intent.intent_id == "eeg.connectivity" and hint_lower in {"plv", "wpli", "coherence", "相干"}:
                if mentions(excluded, hint_lower):
                    continue
            elif any(mentions(excluded, word) for word in intent.keywords):
                continue
            if hint_lower == intent.intent_id.lower() or hint_key in [
                k.lower().replace("_", " ").replace("-", " ") for k in intent.keywords
            ] or hint_lower == intent.title.lower():
                matches.append(
                    IntentMatch(
                        intent_id=intent.intent_id,
                        modality=intent.modality,
                        score=5.0,
                        matched_keywords=[hint],
                        source="hint",
                    )
                )

    # Collapse duplicates, keeping the highest score.
    collapsed: dict[tuple[str, str], IntentMatch] = {}
    for match in matches:
        key = (match.intent_id, match.modality)
        if key not in collapsed or match.score > collapsed[key].score:
            collapsed[key] = match

    # Expand ANY intents to the detected modalities.
    expanded: list[IntentMatch] = []
    for match in collapsed.values():
        if match.modality == "ANY":
            for modality in sorted(available):
                if modality in {"EEG", "EMG", "ECG"}:
                    expanded.append(
                        IntentMatch(
                            intent_id=match.intent_id,
                            modality=modality,
                            score=match.score,
                            matched_keywords=list(match.matched_keywords),
                            source=match.source,
                        )
                    )
        else:
            expanded.append(match)

    # Guarantee at least a generic intent for every detected modality.
    for modality in sorted(available):
        if modality not in {"EEG", "EMG", "ECG", "FNIRS"}:
            continue
        if not any(m.modality == modality for m in expanded):
            expanded.append(
                IntentMatch(
                    intent_id="fnirs.basic" if modality == "FNIRS" else "generic.explore",
                    modality=modality,
                    score=0.1,
                    matched_keywords=[],
                    source="fallback",
                )
            )

    # Motor execution and motor imagery are different paradigms even when both
    # use left/right hand labels.  A motor goal must not silently absorb the
    # resting-state template merely because T0 is described as "rest".
    motor_ids = {"eeg.motor_execution", "eeg.motor_imagery"}
    motor_matches = [m for m in expanded if m.modality == "EEG" and m.intent_id in motor_ids]
    if motor_matches:
        hint_text = " ".join(str(h) for h in hints).lower()
        goal_text = goal_lower
        execution = any(
            m.intent_id == "eeg.motor_execution" and m.score >= max(x.score for x in motor_matches)
            for m in motor_matches
        )
        imagery = any(
            m.intent_id == "eeg.motor_imagery" and m.score >= max(x.score for x in motor_matches)
            for m in motor_matches
        )
        text = hint_text + " " + goal_text
        if "execution" in text or "执行" in text:
            imagery = False
        elif "imagery" in text or "想象" in text:
            execution = False
        if execution or imagery:
            keep = "eeg.motor_execution" if execution else "eeg.motor_imagery"
            expanded = [
                m
                for m in expanded
                if not (m.modality == "EEG" and m.intent_id in motor_ids and m.intent_id != keep)
            ]
            expanded = [
                m
                for m in expanded
                if not (m.modality == "EEG" and m.intent_id == "eeg.resting_power")
            ]

    expanded.sort(key=lambda m: (m.modality, -m.score, m.intent_id))
    # Do not append generic exploration when a modality already has a specific
    # intent; otherwise every workflow gets extra QC/Hilbert branches.
    specific = {m.modality for m in expanded if m.intent_id != "generic.explore"}
    expanded = [m for m in expanded if m.intent_id != "generic.explore" or m.modality not in specific]
    return IntentResolution(
        matches=expanded,
        unmatched_goal=not matched_any,
        notes=[] if matched_any else ["目标未命中专用意图，使用通用探索流程"],
    )


def intent_ids() -> list[str]:
    return [intent.intent_id for intent in INTENTS]
