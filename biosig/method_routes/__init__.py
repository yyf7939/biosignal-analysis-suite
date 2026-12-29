"""Explicit signal specialists. Catalogue construction never runs a capability."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import re

from ..selection import electrical_goal, goal_parts, request_clauses


@lru_cache(maxsize=1)
def _index():
    from ..stats_bridge import routes
    from . import eeg, learning, peripheral, common

    methods, aliases = {}, {}
    for module in (eeg, routes, peripheral, learning, common):
        for name, desc in module.ROUTES.items():
            if name in methods:
                raise ValueError(f"专项编号重复 {name}")
            methods[name] = (desc, module.build)
            names = [] if name in {"multimodal", "scale", "compliance", "augment"} else [name]
            for alias in (*names, *desc["aliases"]):
                word = alias.strip().lower()
                if word and aliases.setdefault(word, name) != name:
                    raise ValueError(f"专项别名冲突 {word}")
    terms = []
    for word in sorted(aliases, key=len, reverse=True):
        left = r"(?<![a-z0-9_])" if word[0].isascii() and word[0].isalnum() else ""
        right = r"(?![a-z0-9_])" if word[-1].isascii() and word[-1].isalnum() else ""
        if word == "去趋势":
            right = r"(?!波动|涨落)"
        terms.append(left + re.escape(word) + right)
    return methods, aliases, re.compile("|".join(terms), re.I)


def catalog():
    return {k: deepcopy(v[0]) for k, v in _index()[0].items()}


def _hits(text):
    _, aliases, pattern = _index()
    return {aliases[m.group().lower()] for m in pattern.finditer(text)}


def residual(text):
    """Consume compound specialist phrases before older, broader intent matches."""
    named = _hits(text)
    rest = _index()[2].sub(" ", text)
    if named & {"stft", "cwt"} and not re.search(r"ersp|事件相关谱扰动", rest, re.I):
        rest = re.sub(r"时频|小波|time[ -]frequency|wavelet|spectrogram", " ", rest, flags=re.I)
    directed = {"psi", "pdc", "dtf", "spectral_granger", "transfer_entropy", "pcmci", "dynotears"}
    if named & directed:
        rest = re.sub(r"(?:有向|定向|有效|因果)连接|因果(?:发现|分析)?|"
                      r"(?:directed|effective|causal) connectivity|causal discovery", " ", rest, flags=re.I)
    if named & (directed | {"imag_coherence", "graph_metrics", "connectivity_test"}):
        rest = re.sub(r"功能连接|连接分析|连接|(?:functional )?connectivity", " ", rest, flags=re.I)
    return rest


def legacy_parts(goal):
    """A specialist qualifier consumes broader terms only within its own clause."""
    parts = [goal_parts(c) for c in request_clauses(goal)]
    positive = " ".join(residual(p) for p, _ in parts)
    negative = " ".join(residual(n) for _, n in parts)
    if "相干" in negative or re.search(r"(?<![a-z0-9_])coherence(?![a-z0-9_])", negative):
        negative += " 相干 coherence"
    return positive, negative


_STATISTICS = re.compile(
    r"广义线性模型|generali[sz]ed linear model|统计\s*glm|stats?\.glm|"
    r"斯皮尔曼|皮尔逊|肯德尔|偏相关|重复测量相关|方差分析|卡方检验|测量标准误|功效分析|样本量估算|"
    r"(?<![a-z0-9_])(?:spearman|pearson|kendall|rmcorr|anova|ancova|mann.whitney|"
    r"wilcoxon|kruskal|friedman|glmm|gee|manova|cox|icc|bland.altman)(?![a-z0-9_])", re.I)


def requested_eeg(request, config):
    """Require the same explicit parameters as the existing EEG entry points."""
    from ..selection import mentions
    words = {"dfa": ("dfa", "去趋势波动分析", "去趋势涨落分析"),
             "itpc": ("itpc", "跨试次相位一致性"),
             "multitaper": ("multitaper", "dpss", "多窗功率谱"),
             "max_t": ("max-t", "max_t", "最大 t 检验")}
    goal = electrical_goal(request.goal)
    positive, negative = goal_parts(goal)
    hints = {str(h).strip().lower() for h in request.intent_hints}
    for name, aliases in words.items():
        key = "dpss" if name == "multitaper" and "dpss" in config else name
        if any(mentions(negative, term) for term in aliases):
            if key in config and isinstance(config[key], dict):
                raise ValueError(f"{name} 同时被明确配置与排除")
            continue
        if any(mentions(positive, term) or term in hints for term in aliases):
            config.setdefault(key, {})
    return config


def resolve(request, modalities, *, replay=False):
    methods, aliases, _ = _index()
    config = request.metadata.get("signal_methods", {})
    if not isinstance(config, dict) or config.keys() - methods.keys():
        raise ValueError("signal_methods 应为方法编号到参数对象的映射，请查阅 biosig catalog --routes")
    if not all(isinstance(v, dict) for v in config.values()):
        raise ValueError("signal_methods 每项必须是参数对象")
    requested = set(config)
    if not replay:
        goal = electrical_goal(request.goal) if "FNIRS" in modalities else request.goal
        positive, negative = goal_parts(goal)
        stats_text = goal_parts(request.goal)[0] + " " + " ".join(
            str(h).strip().lower() for h in request.intent_hints if not str(h).lower().startswith("fnirs."))
        if "trial_correlation" in config:
            names = {"pearson": "pearson", "皮尔逊": "pearson", "spearman": "spearman", "斯皮尔曼": "spearman"}
            stated = {names[t] for t in names if t in stats_text}
            chosen = config["trial_correlation"].get("method")
            if (stated and stated != {chosen}) or any(t in negative and names[t] == chosen for t in names):
                raise ValueError("提示词与试次特征相关方法不一致")
            stats_text = re.sub("|".join(names), " ", stats_text)
        if _STATISTICS.search(residual(stats_text)):
            raise ValueError("表格或特征统计请使用 biosig stats preview 指定来源与变量，避免重复处理原始信号")
        optical = request.metadata.get("fnirs_advanced", {})
        optical_glm = "FNIRS" in modalities and (
            isinstance(optical, dict) and "glm" in optical
            or any(str(h).lower() == "fnirs.glm" for h in request.intent_hints))
        bare_glm = (re.search(r"(?<![a-z0-9_])glm(?![a-z0-9_])", positive)
                    or any(str(h).strip().lower() == "glm" for h in request.intent_hints))
        if bare_glm and modalities != {"FNIRS"} and not optical_glm:
            raise ValueError("请明确使用 biosig stats 的广义线性模型，或指定 fnirs.glm 光学任务模型")
        explicit = {aliases[h.strip().lower()] for h in request.intent_hints
                    if isinstance(h, str) and h.strip().lower() in aliases}
        if modalities != {"FNIRS"}:
            explicit.update(_hits(positive))
        excluded = _hits(negative)
        if requested & excluded:
            raise ValueError(f"专项配置与排除项冲突 {sorted(requested & excluded)}")
        requested |= explicit - excluded
    result = {}
    for name, (desc, _) in methods.items():
        if name not in requested:
            continue
        if not set(desc["modalities"]) & modalities and "ANY" not in desc["modalities"]:
            raise ValueError(f"{name} 缺少所需模态 {desc['modalities']}")
        result[name] = deepcopy(config.get(name, {}))
    return result


def apply(b, signal, last, phase):
    methods = _index()[0]
    for name, params in b.signal_methods.items():
        desc, build = methods[name]
        if desc.get("phase", "normal") != phase:
            continue
        label = "联合" if phase == "global" else signal.signal_id
        if phase != "global" and signal.modality not in desc["modalities"] and "ANY" not in desc["modalities"]:
            continue
        first = len(b.steps)
        updated = build(b, signal, last, name, deepcopy(params))
        if phase == "pre":
            if not updated or updated not in b._by_id:
                raise ValueError(f"{name} 未提供必需的预处理结果")
            last = updated
        b.route_steps.update(s.step_id for s in b.steps[first:])
        b.rationale.append(f"{label}/{name} · {desc['description']}")
        b.applied_methods.add(name)
    return last
