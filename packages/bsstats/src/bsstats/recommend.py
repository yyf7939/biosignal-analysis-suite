"""Conservative, inspectable recommendations based on declared design."""
import re

_NAMES = {
    "spearman": ("斯皮尔曼", "spearman"), "pearson": ("皮尔逊", "pearson"),
    "kendall": ("肯德尔", "kendall"), "partial": ("偏相关", "partial correlation"),
    "rmcorr": ("重复测量相关", "rmcorr"), "cross_correlation": ("互相关", "cross correlation"),
    "correlation_matrix": ("相关矩阵", "相关热力图"), "describe": ("描述统计", "描述性统计"),
    "shapiro": ("正态性检验", "shapiro"), "levene": ("方差齐性检验", "levene"),
    "brown_forsythe": ("brown-forsythe",), "student_t": ("student t", "等方差t检验"),
    "welch_t": ("welch t", "welch检验"), "paired_t": ("配对t检验", "配对 t 检验"),
    "permutation": ("置换检验",), "trend": ("斜率检验", "趋势检验"),
    "mann_whitney": ("mann-whitney", "秩和检验"), "wilcoxon": ("符号秩",),
    "kruskal": ("kruskal",), "friedman": ("friedman",),
    "anova": ("单因素方差分析", "one-way anova", "one way anova"),
    "factorial_anova": ("多因素方差分析", "factorial anova", "two-way anova"),
    "rm_anova": ("重复测量方差分析", "repeated measures anova", "repeated-measures anova"),
    "mixed_anova": ("混合设计方差分析", "mixed anova", "mixed-design anova"),
    "chi_square": ("卡方检验", "chi-square"), "fisher": ("fisher精确", "fisher 精确"),
    "effect_size": ("效应量分析",), "bootstrap": ("自助法",),
    "bonferroni": ("邦费罗尼",), "fdr_bh": ("bh校正", "bh 校正"),
    "games_howell": ("games-howell",),
    "linear_regression": ("线性回归", "linear regression"),
    "logistic_regression": ("逻辑回归", "logistic 回归", "logistic回归", "logistic regression"),
    "mixed_model": ("线性混合效应模型", "线性混合模型"),
    "ancova": ("协方差分析",),
    "icc": ("组内相关", "组内一致性"), "kappa": ("卡帕系数",),
    "bland_altman": ("bland-altman", "一致性界限"), "cronbach_alpha": ("cronbach", "内部一致性"),
    "sem": ("测量标准误",), "mdc": ("最小可检测变化",), "roc": ("受试者工作特征曲线", "auc"),
    "power": ("统计功效", "检验效能"), "sample_size": ("样本量估算", "样本量计算"),
    "kaplan_meier": ("kaplan-meier", "生存曲线"), "cox": ("比例风险模型",),
    "efa": ("探索性因子",), "cfa": ("验证性因子",), "mediation": ("中介效应",),
    "moderation": ("调节效应",), "manova": ("多元方差分析", "多变量方差分析"),
    "cca": ("典型相关",), "glm": ("广义线性模型",), "gee": ("广义估计方程",),
    "glmm": ("广义线性混合",),
}


def recommend(frame, design, request, methods):
    goal = request.get("goal", "")
    fields = request.get("variables", {})
    if not isinstance(goal, str) or not goal.strip() or not isinstance(fields, dict):
        raise ValueError("请用 goal 指明统计目标并用 variables 映射各变量，或显式填写 methods")
    if re.search(r"[?？]|能否|是否|解释|举例|考虑|以后|曾经|什么是|怎么|如何|吗\s*$", goal):
        raise ValueError("问题或举例不能作为分析授权，请明确指定统计目标")
    exclusion = re.compile(r"不做|不算|不用|不需要|不要|不进行|不分析|排除|禁止|跳过|无需|\b(?:no|not|without|exclude|skip)\b", re.I)
    clauses = re.split(r"[,，。;；\n]|\bbut\b", goal.lower())
    positive, excluded = [], []
    for clause in clauses:
        if re.search(r"历史|已做|做过|已完成|文件名|标签为|标签是|\b(?:previous|already|filename|labels?)\b", clause):
            continue
        clause = re.sub(r"[\w./\\:-]+\.(?:csv|xlsx?|tsv|npz|edf|snirf)(?![a-z0-9_])", " ", clause)
        parts = exclusion.split(clause, maxsplit=1)
        positive.append(parts[0])
        excluded.extend(parts[1:])
    goal = " ".join(positive)
    if re.search(r"fnirs\.glm|(?:光学|近红外|fnirs|任务)\s*glm|一般线性模型", goal):
        raise ValueError("光学任务 GLM 请在信号计划中指定 fnirs.glm，统计 glm 为广义线性模型")
    goal = goal.lower().replace("–", "-").replace("’", "'")

    def answer(name, why, params=None):
        return [{"method": name, "params": fields if params is None else params}], [why]

    def mentions(text, name):
        for term in (name, *_NAMES.get(name, ())):
            if not term.isascii():
                if term in text:
                    return True
            elif re.search(r"(?<![a-z0-9_])" + re.escape(term) + r"(?![a-z0-9_])", text):
                return True
        return False

    named = [name for name in methods if mentions(goal, name)]
    if excluded:
        if not named or any(mentions(" ".join(excluded), name) for name in named):
            raise ValueError("排除项与选择不清晰，请用 methods 明确列出保留的方法")
    if "anova" in named and set(named) & {"rm_anova", "mixed_anova", "factorial_anova"}:
        named.remove("anova")
    if "glmm" in named and "mixed_model" in named and "广义线性混合" in goal:
        named.remove("mixed_model")
    if "wilcoxon" in named and "mann_whitney" in named and "符号秩和检验" in goal:
        named.remove("mann_whitney")
    if "correlation_matrix" in named:
        coefficients = set(named) & {"pearson", "kendall", "spearman"}
        if len(coefficients) == 1:
            coefficient = coefficients.pop()
            if fields.get("coefficient", coefficient) != coefficient:
                raise ValueError("相关矩阵参数与目标冲突")
            fields = {**fields, "coefficient": coefficient}
            named.remove(coefficient)
    if len(named) > 1:
        raise ValueError(f"涉及多个方法 {named}，请用 methods 为每个方法分别指定参数")
    if named:
        return answer(named[0], "按目标中明确点名的方法预览，仅执行所选项")
    sid = design.get("subject", fields.get("subject"))
    if sid is not None and (not isinstance(sid, str) or sid not in frame):
        raise ValueError("请指定有效的被试编号列")
    repeated = bool(sid and frame[sid].astype("string").str.strip().duplicated().any())
    if "生存分析" in goal and {"duration", "event"} <= fields.keys():
        return answer("cox" if "predictors" in fields else "kaplan_meier", "根据事件、随访时间和预测变量选择生存分析方法")
    if ("回归" in goal or "regression" in goal) and "predictors" in fields:
        if "family" in fields:
            if repeated:
                raise ValueError("重复观测需明确总体平均效应 GEE 或被试条件效应 GLMM")
            return answer("glm", "按声明的响应分布选择广义线性模型")
        if design.get("scale") == "binary":
            return answer("logistic_regression", "二分类因变量，建议 Logistic 回归")
        if design.get("scale") == "continuous":
            if repeated:
                return answer("mixed_model", "连续因变量存在被试内重复，建议随机截距模型")
            return answer("linear_regression", "连续因变量和明确的预测变量，建议线性回归")
        raise ValueError("请声明 design.scale 或指定回归模型")
    ordinal = design.get("scale") == "ordinal"
    nonparam = ordinal or design.get("distribution") == "nonparametric" or "非参数" in goal
    if "相关" in goal or "correlat" in goal:
        if "x_columns" in fields and "y_columns" in fields:
            return answer("cca", "研究两组变量集合的线性关联，建议典型相关分析")
        if "columns" in fields:
            return answer("correlation_matrix", "多列共同分析，预览校正方法与比较范围",
                          {"coefficient": "spearman" if nonparam else "pearson", **fields})
        if "covariates" in fields:
            return answer("partial", "已指定控制变量，建议偏相关")
        if repeated:
            if nonparam:
                raise ValueError("重复测量等级变量不能按独立样本做秩相关，请明确汇总或模型")
            return answer("rmcorr", "同一被试有多条观测，若研究个体内的共同线性关系，可用重复测量相关")
        if nonparam or design.get("relationship") == "monotone":
            return answer("spearman", "等级或单调关系适合秩相关")
        return answer("pearson", "连续独立观测的线性关联，确认前请核对异常值和尺度")
    if not any(w in goal for w in ("比较", "差异", "对比", "compare", "difference")):
        raise ValueError("无法唯一定位统计方法，请明确研究问题和变量，或使用 methods")
    if "covariates" in fields and "group" in fields:
        return answer("ancova", "组间比较需控制协变量，建议协方差分析")
    if "within" in fields or "between" in fields:
        return answer("mixed_anova" if "between" in fields else "rm_anova",
                      "显式声明被试内条件，需核对每位被试各条件下的观测")
    if "factors" in fields:
        return answer("factorial_anova", "已指定多个组间因素，预览主效应与交互项")
    group = fields.get("group")
    if not group or group not in frame:
        raise ValueError("比较需要 variables.value 和 variables.group，组内设计还需被试编号")
    if group in frame.attrs.get("derived", ()):
        raise ValueError("汇总列在预览阶段没有实际值，不能用于推断分组水平")
    levels = fields.get("levels", frame[group].dropna().unique())
    if len(levels) < 2:
        raise ValueError("比较需要至少两个有效水平")
    paired = design.get("paired", fields.get("paired"))
    if paired is None:
        if repeated or "配对" in goal or "前后" in goal:
            raise ValueError("请用 design.paired 确认配对关系，并说明被试标识或重复观测处理方式")
        if not sid and not design.get("independent_rows"):
            raise ValueError("请明确 design.paired 或声明 independent_rows，不能从行数推断独立性")
    if "paired" in fields and "paired" in design and fields["paired"] != design["paired"]:
        raise ValueError("配对声明冲突")
    fields = {k: v for k, v in fields.items() if k != "paired"}
    if paired and not (sid or fields.get("subject")):
        raise ValueError("配对比较须明确指定被试编号列")
    if len(levels) == 2:
        if paired:
            return answer("wilcoxon" if nonparam else "paired_t", "两条件按同一被试配对，核对配对完整性和差值分布")
        return answer("mann_whitney" if nonparam else "welch_t", "两独立组，按指定尺度选择秩检验或 Welch 均值比较")
    if paired:
        if nonparam:
            return answer("friedman", "多条件重复测量的秩比较")
        params = fields.copy()
        params["within"] = params.pop("group")
        return answer("rm_anova", "多个条件来自同一被试，建议重复测量方差分析", params)
    return answer("kruskal" if nonparam else "anova", "多个独立组，核对尺度和组间方差假设")
