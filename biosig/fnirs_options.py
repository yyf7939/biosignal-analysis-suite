"""Only explicit, affirmative fNIRS requests may add specialist branches."""
from __future__ import annotations

import re
from copy import deepcopy

from .selection import goal_parts, mentions, only_requested, request_clauses

# Order is significant only for the cleanup chain. All analyses branch off its output.
METHODS = {
    "tddr": ("TDDR", "时间导数分布修复"),
    "wavelet": ("小波校正", "小波去噪", "wavelet correction", "wavelet denoising"),
    "spline": ("样条校正", "样条插值校正", "spline correction"),
    "short": ("短通道回归", "短距通道回归", "短距离通道回归", "短通道去噪", "短通道校正",
              "short channel regression", "short-channel regression", "short separation regression",
              "short-separation regression", "短距离回归"),
    "physio": ("生理回归", "心率回归", "呼吸回归", "生理信号回归", "physiological regression"),
    "block": ("分块平均", "块平均", "任务平均", "事件平均", "条件平均", "分块均值", "任务诱发",
              "诱发响应", "任务响应", "任务曲线", "事件相关平均", "任务相关平均", "任务区块平均", "区块平均",
              "block average", "block averaging", "event average", "evoked response", "task response"),
    "glm": ("一般线性模型", "glm", "general linear model", "任务激活建模"),
    "roi": ("ROI 汇总", "roi", "脑区汇总", "感兴趣区汇总"),
    "laterality": ("侧化指数", "偏侧化指数", "laterality index"),
    "registration": ("空间配准", "探头配准", "spatial registration"),
    "activation": ("激活图", "activation map"),
    "reconstruction": ("三维重建", "3d reconstruction", "dot reconstruction"),
    "alff": ("低频振幅", "alff"),
    "psd": ("功率谱", "psd", "power spectrum"),
    "connectivity": ("功能连接", "连接分析", "相关矩阵", "functional connectivity", "connectivity", "correlation matrix"),
    "coherence": ("相干矩阵", "相干分析", "coherence"),
    "dynamic": ("动态连接", "动态功能连接", "dynamic connectivity", "dynamic functional connectivity"),
    "graph": ("图指标", "网络指标", "图论指标", "graph metrics"),
    "compare": ("条件比较", "组间比较", "组内比较", "条件对比", "配对比较", "纵向比较", "组间差异",
                "条件差异", "group comparison", "paired comparison", "longitudinal comparison"),
    "synchrony": ("双人同步", "人际同步", "跨人同步", "脑间同步", "hyperscanning", "interbrain synchrony"),
    "multimodal": ("跨模态联合分析", "联合分析", "跨模态分析", "eeg-fnirs coupling", "multimodal analysis"),
    "classify": ("分类预测", "分类", "分类器", "classification", "classify"),
    "regress": ("回归预测", "回归建模", "预测回归", "regression prediction", "regression model"),
}
CLEAN = ("tddr", "wavelet", "spline", "short", "physio")
GROUP = ("compare", "synchrony", "multimodal", "classify", "regress")
SPACE = ("roi", "laterality", "registration", "activation", "reconstruction")
FIELDS = {
    "block": "conditions baseline response", "glm": "conditions contrasts inference hac_lags hrf_duration",
    "short": "mapping", "physio": "regressors", "tddr": "", "wavelet": "levels iqr", "spline": "threshold",
    "roi": "regions", "laterality": "regions left right", "registration": "landmarks target_mm frame",
    "activation": "condition baseline response", "reconstruction": "sensitivity voxels_mm regularization",
    "compare": "field levels paired metric inference", "synchrony": "lag_s", "multimodal": "lag_s eeg_channels",
    "classify": "metric", "regress": "metric", "dynamic": "interval band window_s step_s",
    "graph": "interval band threshold",
    **{k: "interval band" for k in ("psd", "alff", "connectivity", "coherence")},
}
INFERENCE = ("显著性检验", "显著性推断", "统计检验", "假设检验", "significance test", "inference", "p值")
_ID = re.compile(r"^fnirs\.([a-z_]+)$")


def _hits(text):
    # The same phrase must not opt in to a second, static connectivity analysis.
    hits = set()
    for word in sorted(METHODS["dynamic"], key=len, reverse=True):
        if mentions(text, word):
            hits.add("dynamic")
            text = text.replace(word, " ")
    for method, aliases in METHODS.items():
        if mentions(text, "fnirs." + method) or any(mentions(text, word) for word in aliases):
            hits.add(method)
    return hits


def _explicit_text(goal, exclusive):
    accepted = []
    _, negative = goal_parts(goal)
    for clause in request_clauses(goal):
        positive, _ = goal_parts(clause)
        if not exclusive and not any(w in positive for w in ("fnirs", "fnir", "近红外", "双人同步")):
            continue
        # Questions, proposals and provenance do not constitute a request.
        if re.search(r"[?？]|是否|能否|吗|需不需要|要不要|支持|提及|举例|举个例|例如|比如|什么是|是什么意思|如何|怎么|解释|介绍|打算|考虑|计划以后|以后再|"
                     r"暂缓|先别|先不|仅供|可选|备选|暂时不用|历史|已完成|做过|使用过|"
                     r"\b(?:what is|how to|explain|previous|possible|optional|already|later)\b", clause):
            continue
        # Ignore filenames and descriptions of labels, histories and available data.
        positive = re.sub(r"\S+\.(?:snirf|csv|tsv|npz)\b", " ", positive)
        if re.search(r"文件名|标签|标记|说明|仅作|仅为|只是|仅是|已做|已经|曾经|处理史|不代表|不要自动|filename|previously|labels?", clause):
            continue
        if re.search(r"(?:有|带|包含|含有|已有|提供|包含了|自带|含|with |has )\s*(?:glm|roi|分类|功能连接|短通道|tddr)", positive):
            continue
        if re.search(r"(?:glm|roi|分类|功能连接|tddr)\s*(?:数据|文件|信息|任务|结果)", positive):
            continue
        if re.search(r"(?:包含|用于|来自|自带|已有|类型为|实验为|数据为|数据是|附有|with |includes? )", positive):
            continue
        # A bare list of named methods is an explicit request. In longer prose
        # require an action, rather than treating every mention as consent.
        remainder = positive
        words = {w.lower() for aliases in METHODS.values() for w in aliases}
        for term in sorted(words | {"fnirs." + m for m in METHODS}, key=len, reverse=True):
            remainder = remainder.replace(term, " ")
        remainder = re.sub(r"fnirs|近红外|任务态|静息态|任务|分析|和|及|只|仅|与|以及|加|并|"
                           r"\b(?:only|and|analysis)\b|[\s、+&/：:。-]", "", remainder)
        if remainder and not re.search(
                r"做|执行|进行|运行|计算|开展|追加|绘制|生成|拟合|建模|启用|选用|调用|分析|比较|对比|看|要求|"
                r"\b(?:run|compute|include|perform|calculate|analyze|analyse|plot|fit|use|show|add)\b", clause):
            if not any(mentions(positive, t) for t in INFERENCE):
                continue
        accepted.append(positive)
    return " ".join(accepted), negative


def resolve(request, exclusive, *, replay=False):
    """Resolve only request-level settings. Never inspect files or record annotations."""
    supplied = request.metadata.get("fnirs_advanced", {})
    if not isinstance(supplied, dict):
        raise ValueError("metadata.fnirs_advanced 应为按专项编号组织的对象")
    unknown = set(supplied) - METHODS.keys()
    if unknown:
        raise ValueError(f"未知 fNIRS 专项 {sorted(unknown)}")
    options = deepcopy(supplied)
    if not replay:
        positive, negative = _explicit_text(request.goal, exclusive)
        selected, denied = _hits(positive), _hits(negative)
        if any(mentions(negative, w) for w in ("连接", "connectivity")) and "dynamic" not in denied:
            denied.update(("connectivity", "dynamic", "coherence", "graph"))
        if any(mentions(negative, w) for w in ("比较", "对比")):
            denied.add("compare")
        if "预测" in negative:
            denied.update(("classify", "regress"))
        if "去噪" in negative and not denied.intersection(CLEAN):
            denied.update(CLEAN)
        if "短通道" in negative:
            denied.add("short")
        if any(mentions(negative, w) for w in ("专项", "进阶", "高级分析", "advanced")):
            denied.update(METHODS)
        if "回归" == negative.strip():
            denied.update(("short", "physio", "regress"))
        if only_requested(request.goal):
            # "Only X" narrows structured settings too. An analysis_mode of
            # only with a generic goal still uses the explicitly supplied keys.
            if selected:
                denied.update(METHODS.keys() - selected)
            elif any(mentions(goal_parts(request.goal)[0], t) for t in
                     ("基础", "常规", "质控", "质量", "描述统计", "光密度", "od", "hb", "hbt", "sci",
                      "basic", "qc", "quality")):
                denied.update(METHODS)
        for hint in request.intent_hints:
            if exclusive and str(hint).strip().lower() == "glm":
                selected.add("glm")
            match = _ID.fullmatch(str(hint).lower())
            if match and match[1] in METHODS:
                selected.add(match[1])
        for method in selected:
            options.setdefault(method, {})
        for method in denied:
            options.pop(method, None)
        if any(mentions(positive, w) for w in ("血氧饱和度", "spo2")):
            raise ValueError("连续波 fNIRS 不能直接换算绝对血氧饱和度")
        if "预测" in positive and not options.keys() & {"classify", "regress"} and not denied & {"classify", "regress"}:
            raise ValueError("请明确选择 fNIRS 分类预测或回归预测")
        if "compare" in options and isinstance(options["compare"], dict):
            if "纵向" in positive or "longitudinal" in positive:
                options["compare"].setdefault("field", "visit")
            elif any(w in positive for w in ("条件", "组内", "配对", "paired")):
                options["compare"].setdefault("field", "condition")
        if "physio" in options and isinstance(options["physio"], dict):
            regs = [key for term, key in (("心率", "heart_rate"), ("呼吸", "respiration")) if term in positive]
            if regs:
                options["physio"].setdefault("regressors", regs)
        tests = options.keys() & {"glm", "compare"}
        if (any(mentions(negative, t) for t in (*INFERENCE, "检验", "显著性", "推断"))
                or re.search("只做描述|仅做描述|仅描述|只描述", request.goal)):
            for key in tests:
                if isinstance(options[key], dict):
                    options[key].pop("inference", None)
                    options[key].pop("hac_lags", None)
        elif any(mentions(positive, t) for t in INFERENCE):
            if len(tests) != 1:
                raise ValueError("请在单个 glm 或 compare 配置中明确指定 inference")
            item = options[next(iter(tests))]
            if isinstance(item, dict):
                item.setdefault("inference", True)
    for method, config in options.items():
        allowed = {"channels", *FIELDS[method].split()}
        if not isinstance(config, dict) or set(config) - allowed:
            raise ValueError(f"fnirs.{method} 参数应为对象，可用字段 {sorted(allowed)}")
        for k in ("inference", "paired"):
            if k in config and type(config[k]) is not bool:
                raise ValueError(f"fnirs.{method}.{k} 应为布尔值")
        if "channels" in config:
            names = config["channels"]
            if (not isinstance(names, list) or not names or not all(isinstance(v, str) and v.strip() for v in names)
                    or len(set(names)) != len(names)):
                raise ValueError("fnirs.channels 需要不重复的通道名数组")
    return {k: options[k] for k in METHODS if k in options}


def params_for(method, config):
    return {"config": deepcopy(config), **({"cohort": True} if method in GROUP else {})}


def add_steps(builder, options, optical_refs, eeg_refs, od_refs):
    """All cleanup precedes local and group endpoints. Never read arbitrary step IDs."""
    def add(method, inputs, label):
        cap = "fnirs." + method
        step_id = builder.add(cap, inputs, params_for(method, options[method]),
                              reason="显式指定 fNIRS 专项 · " + METHODS[method][0])
        if not step_id:
            raise ValueError(f"规则禁止了已请求的 {cap}")
        builder.output(f"{label}_{cap}", step_id, "result")
        return step_id

    for sid in optical_refs:
        for method in CLEAN:
            if method in options:
                step = add(method, {"signal": optical_refs[sid]}, sid)
                optical_refs[sid] = builder.ref(step, "signal")
                builder.output(sid + "_fnirs_clean", step, "signal")
        for method in options:
            if method not in GROUP and method not in CLEAN:
                inputs = {"signal": optical_refs[sid]}
                if method == "reconstruction" and not options.keys() & set(CLEAN):
                    inputs["od"] = od_refs[sid]
                add(method, inputs, sid)
    for method in GROUP:
        if method in options:
            refs = list(optical_refs.values())
            if method == "multimodal":
                refs.extend(eeg_refs.values())
            add(method, {f"record_{i}": ref for i, ref in enumerate(refs)}, "group")


def preview_options(options):
    import json
    defaults = {
        "block": {"baseline": [-2, 0], "response": [0, 15]},
        "glm": {"hrf_duration": 32, "inference": False},
        "compare": {"field": "group", "metric": "mean", "inference": False},
        "activation": {"baseline": [-2, 0], "response": [0, 15]},
        "dynamic": {"window_s": 100, "step_s": 10}, "graph": {"threshold": 0.5},
        "classify": {"metric": "std"}, "regress": {"metric": "std"},
        "wavelet": {"levels": 3, "iqr": 1.5}, "spline": {"threshold": 6},
    }
    lines = []
    for method, config in options.items():
        cfg = {**defaults.get(method, {}), **config}
        if method in ("alff", "connectivity", "dynamic", "coherence", "graph"):
            cfg.setdefault("band", [0.01, 0.1])
        if method == "dynamic" and "window_s" not in config:
            cfg["window_s"] = max(100, 1 / cfg["band"][0])
        if method == "compare":
            cfg.setdefault("paired", cfg["field"] != "group")
        if method == "short":
            cfg.setdefault("mapping", "仅自动匹配唯一同类型短通道，缺失则停止依赖分析")
        for key in ("sensitivity", "voxels_mm", "landmarks", "target_mm"):
            if key in cfg:
                cfg[key] = f"{len(cfg[key])} 行，按请求给定"
        desc = json.dumps(cfg, ensure_ascii=False, sort_keys=True) if cfg else "按数据条件核验"
        lines.append(f"{METHODS[method][0]} · fnirs.{method} · {desc}")
    return lines
