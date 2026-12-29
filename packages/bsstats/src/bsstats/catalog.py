"""Method discovery is local and explicit. Requests never supply import paths."""
from importlib import import_module
from importlib.util import find_spec
from copy import deepcopy

MODULES = ("correlation", "assumptions", "parametric", "rank", "permutation",
           "inference", "regression", "measurement", "design", "advanced", "generalized")


def registry():
    methods = {}
    for module in MODULES:
        impl = import_module(".methods." + module, package=__package__)
        for name, spec in impl.SPECS.items():
            if name in methods:
                raise RuntimeError(f"统计方法编号重复 {name}")
            methods[name] = (spec, impl)
    return methods


def catalog():
    return {name: {**deepcopy(spec), "missing_dependencies": [
        dep for dep in spec.get("dependencies", []) if find_spec(dep) is None
    ]} for name, (spec, _) in registry().items()}


def resolve(frame, design, request):
    from .recommend import recommend
    methods, calls = registry(), []
    chosen = request.get("methods")
    reasons = []
    if chosen is None:
        chosen, reasons = recommend(frame, design, request, methods)
    if not isinstance(chosen, list) or not chosen:
        raise ValueError("methods 必须是非空方法列表")
    for item in chosen:
        if isinstance(item, str):
            item = {"method": item, "params": request.get("variables", {})}
        if not isinstance(item, dict) or item.keys() - {"method", "params"}:
            raise ValueError("每项方法只接受 method、params")
        name = item.get("method")
        if not isinstance(name, str) or name not in methods:
            raise ValueError(f"未登记统计方法 {name}")
        spec, impl = methods[name]
        if frame.empty and not spec.get("no_data"):
            raise ValueError(f"{name} 需要观测数据，请提供 sources")
        params = item.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("params 必须是对象")
        missing = set(spec["required"]) - params.keys()
        extra = params.keys() - set(spec["required"]) - set(spec.get("optional", []))
        if missing or extra:
            raise ValueError(f"{name} 缺少参数 {sorted(missing)}，未知参数 {sorted(extra)}")
        # Preview knows the missing mask of aggregated measurements, never their labels.
        derived = set(frame.attrs.get("derived", ()))
        roles = ["group", "within", "between", "subject", "time", "label"]
        if name in {"kappa", "chi_square", "fisher"}:
            roles.extend(("x", "y"))
        for role in roles + ["categorical", "factors"]:
            fields = params.get(role, [])
            if isinstance(fields, str):
                fields = [fields]
            if isinstance(fields, list) and any(isinstance(c, str) and c in derived for c in fields):
                raise ValueError(f"{name} 的 {role} 不能使用预览中尚未计算的汇总指标")
        if design.get("paired") is True and name in {
            "student_t", "welch_t", "anova", "factorial_anova", "mann_whitney", "kruskal"
        }:
            raise ValueError(f"{name} 是独立样本方法，与配对设计不符")
        if design.get("paired") is False and name in {
            "paired_t", "wilcoxon", "friedman", "rm_anova", "mixed_anova", "rmcorr"
        }:
            raise ValueError(f"{name} 需要配对或重复测量设计")
        for key in ("subject", "paired"):
            if key in params and key in design and params[key] != design[key]:
                raise ValueError(f"{name} 的 {key} 与 design 冲突")
        for dep in spec.get("dependencies", []):
            if find_spec(dep) is None:
                raise ValueError(f"{name} 缺少可选依赖 {dep}，请安装对应扩展 bsstats[advanced]")
        sample = impl.validate(frame, name, params, design)
        call = {"method": name, "params": params, "title": spec["title"],
                "dependencies": spec.get("dependencies", [])}
        if sample is not None:
            call["sample"] = sample
        calls.append(call)
    return calls, reasons
