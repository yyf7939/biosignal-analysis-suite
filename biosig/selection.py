"""Explicit analysis scope. Neither file labels nor rule suggestions grant consent."""
from __future__ import annotations

import re

# Delimit English terms without making a Han character adjoining EEG a word boundary.
def mentions(text: str, term: str) -> bool:
    term = term.strip().lower()
    if not term:
        return False
    left = r"(?<![a-z0-9])" if term[0].isascii() and term[0].isalnum() else ""
    right = r"(?![a-z0-9])" if term[-1].isascii() and term[-1].isalnum() else ""
    return bool(re.search(left + re.escape(term) + right, text.lower()))


_NEGATION = re.compile(
    r"不(?:要|需(?:要)?|用|做|看|跑|加|启用|进行|包含|含|分析|考虑|想|允许|涉及|必|计算|输出|检测|执行|采用)?"
    r"|无需|禁止|取消|跳过|排除|禁用|关闭|去掉|避免|别做|勿|除去|先别|暂缓"
    r"|(?<![a-z])(?:no|not|without|exclude|excluding|skip|disable|don't|do not)(?![a-z])"
)
_CLAUSE = re.compile(r"(?:但是|但要|但做|改做|而是|改为)|(?<!不)(?=只做|仅做|只要|只看|仅看)|\b(?:but|instead)\b")
_NON_REQUEST = re.compile(
    r"[?？]|是否|能否|可否|可以吗|吗\s*$|要不要|需不需要|支持|怎么|如何|什么是|解释|介绍|例如|比如|以后|曾经|"
    r"历史|已做|已有|做过|可选|备选|文件名|已完成|已计算|数据包含|包含了|仅供|只是|已提供|"
    r"自带|含有|文件包含|用于|来源于|事件标签|标签为|标签是|标注为|标注是|标签\s*[:：]|标注\s*[:：]|"
    r"\b(?:what is|how to|explain|previous(?:ly)?|optional|already|later|labels?|filename)\b", re.I)
_FILENAME = re.compile(r"[\w./\\:-]+\.(?:csv|xlsx?|npz|edf|bdf|snirf|tsv|set|fif|mat)(?![a-z0-9_])", re.I)


def request_clauses(goal: str):
    """Keep question punctuation until mentions have been distinguished from requests."""
    for clause in re.split(r"[,，。;；!！\n]|(?<=[?？])", (goal or "").lower()):
        clause = _FILENAME.sub(" ", clause)
        if not _NON_REQUEST.search(clause) and not (
            re.search(r"标签|标注|数据集|数据文件|说明", clause)
            and not re.search(r"计算|分析|执行|运行|调用|评估|评价|训练|验证", clause)
        ):
            yield clause


def goal_parts(goal: str) -> tuple[str, str]:
    """Return affirmative and excluded terms; scope negation to its clause."""
    positive, negative = [], []
    for clause in (part for text in request_clauses(goal) for part in _CLAUSE.split(text)):
        match = _NEGATION.search(clause)
        if match:
            positive.append(clause[:match.start()])
            negative.append(clause[match.end():])
        else:
            positive.append(clause)
    return " ".join(positive), " ".join(negative)


def only_requested(goal: str) -> bool:
    return bool(re.search(
        r"(?:只|仅)(?:需要|要|做|跑|分析|看|算|执行|进行|输出|保留|计算|检查|限|提取|绘制|(?=\s*[a-z]))|仅限于|(?<![a-z])only(?![a-z])",
        re.sub(r"不只是|不仅仅?是?|不只|not only", "", " ".join(request_clauses(goal))),
    ))


_EXTRAS = {
    "classification": ("分类", "解码", "机器学习", "classification", "classify", "decode", "decoding", "ml", "machine learning"),
    "dl": ("深度学习", "神经网络", "dl", "mlp", "deep learning"),
    "cnn": ("cnn", "卷积神经网络"),
    "csp": ("csp", "共空间模式"),
    "pca": ("pca", "主成分分析"),
    "explain": ("归因", "特征重要性", "attribution", "feature importance"),
    "calibration": ("校准曲线", "calibration"),
    "permutation": ("置换检验", "置换统计", "permutation test", "fdr", "统计检验"),
    "trend": ("趋势检验", "斜率检验", "trend test", "统计检验"),
    "describe": ("描述统计", "置信区间", "descriptive statistics", "confidence interval"),
    "erp_components": ("p300", "n1", "erp 成分", "erp成分", "erp components"),
    "plv": ("plv",),
    "coherence": ("相干", "coherence"),
    "wpli": ("wpli",),
    "envelope": ("包络", "envelope"),
    "spatial": ("地形图", "空间分布", "topomap"),
    "amplitude": ("时域", "幅度", "rms", "mav", "iemg", "amplitude"),
    "heart": ("心率", "心搏", "r峰", "r 峰", "rr", "heart rate"),
    "rms": ("rms", "均方根"),
    "mav": ("mav", "平均绝对值"),
    "iemg": ("iemg", "积分肌电"),
    "mdf": ("mdf", "中值频率"),
    "mnf": ("mnf", "平均频率"),
    "psd": ("psd", "频谱", "功率", "welch", "spectrum", "spectral"),
}


def electrical_goal(goal):
    """Keep optical-only clauses out of electrical intent and feature selection."""
    clauses = request_clauses(goal)
    return "，".join(c for c in clauses
                    if not re.search(r"fnirs?|近红外", c, re.I)
                    or re.search(r"eeg|emg|ecg|脑电|肌电|心电", c, re.I))


def selection_for(request, protocol=None, *, optical=False):
    """A missing selection on an existing seed identifies the pre-scope recipe."""
    if protocol is not None:
        return protocol["protocol"]["config"].get("selection")
    mode = request.metadata.get("analysis_mode")
    if mode not in (None, "full", "only"):
        raise ValueError("metadata.analysis_mode must be 'full' or 'only'")
    from .method_routes import legacy_parts
    positive, excluded = legacy_parts(electrical_goal(request.goal) if optical else request.goal)
    hints = {str(h).strip().lower() for h in request.intent_hints}
    extras = {
        name for name, words in _EXTRAS.items()
        if (any(mentions(positive, word) for word in words)
            or name in {"plv", "wpli", "coherence"} and hints.intersection(words))
        and not any(mentions(excluded, word) for word in words)
    }
    if any(mentions(excluded, word) for word in _EXTRAS["wpli"]):
        if not extras.intersection({"plv", "coherence"}) and (
            any(mentions(positive, word) for word in ("连接", "connectivity"))
            or "eeg.connectivity" in hints
        ):
            raise ValueError("已排除默认 wPLI，请指定所需的连接方法")
    if "cnn" in extras and "卷积神经网络" in positive and "深度学习" not in positive:
        extras.discard("dl")
    only = mode == "only" if mode else only_requested(request.goal)
    return {"version": 1, "only": only, "extras": sorted(extras)}
