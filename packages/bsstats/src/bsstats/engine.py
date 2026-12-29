"""Data acquisition, plan binding and isolated result publication."""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import __version__
from .catalog import catalog, registry, resolve
from .io.history import read_history
from .io.tables import read_table
from .merge import prepare

_LEVELS = ("subject", "visit", "channel", "trial", "window")
_KEYS = {"sources", "operations", "design", "methods", "outputs", "goal", "variables"}
_DESIGN = {*_LEVELS, "unit", "condition", "time", "group", "missing", "alpha", "seed",
           "paired", "scale", "relationship", "distribution", "independent_rows"}


def _safe(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(doc):
    # Preserve order of contrasts, variables and column mappings.
    return json.dumps(_safe(doc), ensure_ascii=False, allow_nan=False, indent=2)


def _hash(doc):
    return hashlib.sha256(_json(doc).encode("utf-8")).hexdigest()


def _file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _runtime():
    packages = {}
    for name in ("numpy", "scipy", "pandas", "openpyxl", "matplotlib", "statsmodels",
                 "lifelines", "semopy", "factor-analyzer", "scikit-learn"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    root = Path(__file__).parent
    code = {f.relative_to(root).as_posix(): _file(f) for f in sorted(root.rglob("*.py"))}
    return {"bsstats": __version__, "python": platform.python_version(),
            "packages": packages, "code_sha256": _hash(code)}


def _strict_scalar(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("unsupported JSON value")


def _load(request, reader):
    if not isinstance(request, dict) or request.keys() - _KEYS:
        raise ValueError("统计请求字段无效，请检查 sources、operations、design、methods、outputs、goal 和 variables")
    try:
        json.dumps(request, allow_nan=False, default=_strict_scalar)
    except (TypeError, ValueError) as exc:
        raise ValueError("请求应仅包含 JSON 数据和路径，缺失值请用 null，禁止 NaN 或无穷值") from exc
    specs = request.get("sources")
    if "sources" not in request or specs == []:
        return {}, []
    if not isinstance(specs, list) or not specs:
        raise ValueError("sources 需要至少一项输入")
    frames, info = {}, []
    for spec in specs:
        if not isinstance(spec, dict) or sum(k in spec for k in ("path", "run", "records")) != 1:
            raise ValueError("每个来源应且仅应指定 path、run 或 records")
        allowed = {"alias", "id_columns", "rename", "units", "wide_to_long", "where", "columns"}
        allowed.update({"run", "step", "port", "view", "channel", "table_index"} if "run" in spec
                       else {"path", "sheet", "encoding", "missing_values"} if "path" in spec else {"records"})
        if spec.keys() - allowed:
            raise ValueError(f"来源字段无效 {sorted(spec.keys() - allowed)}")
        alias = spec.get("alias")
        if not isinstance(alias, str) or not alias.strip() or alias in frames:
            raise ValueError("每个来源需要唯一且非空的 alias")
        if "run" in spec:
            frame = reader(spec)
            provenance = frame.attrs.get("provenance")
            if not provenance:
                raise ValueError("历史特征缺少可核验来源")
        elif "path" in spec:
            before = _file(spec["path"])
            frame = read_table(spec)
            if before != _file(spec["path"]):
                raise ValueError("读取时文件发生变化，请重新预览")
            provenance = {"sha256": before}
        else:
            rows = spec["records"]
            if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
                raise ValueError("records 需要非空记录对象列表")
            frame = pd.DataFrame.from_records(rows)
            provenance = {"sha256": _hash(rows)}
        if frame.empty or not frame.columns.is_unique:
            raise ValueError(f"{alias} 数据为空或列名重复")
        count = len(frame)
        has_windows = bool({"window_time_s", "start_sample", "window_s", "window_id"} & set(frame))
        cols = spec.get("columns", list(frame.columns))
        if (not isinstance(cols, list) or not cols or len(set(cols)) != len(cols)
                or not set(cols).issubset(frame.columns)):
            raise ValueError(f"{alias} 提取列缺失或重复")
        frame = frame.loc[:, cols].copy()
        frame.attrs["units"] = {k: v for k, v in frame.attrs.get("units", {}).items() if k in cols}
        info.append({"alias": alias, "initial_rows": count, "rows": len(frame), "columns": list(frame.columns),
                     "provenance": provenance, "has_windows": has_windows})
        frames[alias] = frame
    return frames, info


def inspect_sources(request, *, history_reader=read_history):
    """Describe inputs without selecting or running any method."""
    frames, info = _load(copy.deepcopy(request), history_reader)
    for source in info:
        frame = frames[source["alias"]]
        source["units"] = frame.attrs.get("units", {})
        source["candidate_keys"] = [k for k in ("subject_id", "participant_id", "visit", "condition",
                                               "channel", "trial", "window_time_s") if k in frame]
        source["missing"] = {k: int(n) for k, n in frame.isna().sum().items() if n}
        source["matching_suggestions"] = []
        for alias, other in frames.items():
            if alias == source["alias"]:
                continue
            keys = [k for k in source["candidate_keys"] if k in other and k != "window_time_s"]
            if not ({"subject_id", "participant_id"} & set(keys)):
                continue
            multi_left, multi_right = frame.duplicated(keys).any(), other.duplicated(keys).any()
            relation = ("aggregate_first" if multi_left and multi_right else "many_to_one" if multi_left
                        else "one_to_many" if multi_right else "one_to_one")
            source["matching_suggestions"].append({"right": alias, "on": keys, "relation": relation,
                                                   "notice": "仅按同名候选键和重复情况建议，请核对标识及单位"})
    return _safe(info)


def _options(request):
    opts = request.get("outputs", {})
    if (not isinstance(opts, dict) or opts.keys() - {"report", "figures", "excel", "merged"}
            or not all(isinstance(v, bool) for v in opts.values())):
        raise ValueError("outputs 只支持 report、figures、excel、merged 布尔开关")
    if opts.get("figures") and importlib.util.find_spec("matplotlib") is None:
        raise ValueError("绘图需要安装 bsstats[plots]")
    return opts


def _repeated_source_rows(frame, info, sources):
    """Identify repeated measurements even when the caller projects out the time column."""
    wide = {s["alias"] for s in sources if "wide_to_long" in s}
    windows = {s["alias"] for s in info if s["has_windows"]}
    if not wide and not windows:
        return False
    seen = set()
    for line in frame.attrs.get("lineage", ()):
        keys = {(alias, row) for alias, row in line if alias in wide}
        keys.update((alias, None) for alias, _ in line if alias in windows)
        if not seen.isdisjoint(keys):
            return True
        seen.update(keys)
    return False


def _context(request, history_reader):
    frames, info = _load(request, history_reader)
    design = {"missing": "error", "alpha": 0.05, "seed": 42}
    provided = request.get("design", {})
    if not isinstance(provided, dict) or provided.keys() - _DESIGN:
        raise ValueError("design 包含未知字段")
    design.update(provided)
    if design["missing"] not in ("error", "drop"):
        raise ValueError("missing 仅支持 error 或 drop")
    if type(design["seed"]) is not int or design["seed"] < 0:
        raise ValueError("seed 须为非负整数")
    if type(design["alpha"]) not in (float, int) or not 0 < design["alpha"] < 1:
        raise ValueError("alpha 须在 0 和 1 之间")
    for flag in ("paired", "independent_rows"):
        if flag in design and type(design[flag]) is not bool:
            raise ValueError(f"{flag} 须为布尔值")
    for key, allowed in (("scale", {"continuous", "binary", "ordinal", "nominal", "count"}),
                         ("relationship", {"linear", "monotone"}),
                         ("distribution", {"parametric", "nonparametric"})):
        if key in design and design[key] not in allowed:
            raise ValueError(f"design.{key} 可选 {sorted(allowed)}")
    if design.get("paired") and design.get("independent_rows"):
        raise ValueError("配对与独立行声明冲突")
    ops = request.get("operations", [])
    if not isinstance(ops, list) or not all(isinstance(op, dict) for op in ops):
        raise ValueError("operations 必须为操作列表")
    opts = _options(request)
    if not frames and (ops or opts.get("merged")):
        raise ValueError("无数据的功效分析不能指定合并或明细输出")
    frame, audit = (prepare(frames, request["sources"], ops, design, preview=True)
                    if frames else (pd.DataFrame(), []))
    if "subject" not in design:
        known = [k for k in ("subject_id", "participant_id") if k in frame]
        if len(known) > 1:
            raise ValueError("有多个候选被试编号，请指定 design.subject")
        if known:
            design["subject"] = known[0]
            frame, audit = prepare(frames, request["sources"], ops, design, preview=True)
    roles = {}
    for key in (*_LEVELS, "condition", "time", "group"):
        if key in design:
            col = design[key]
            if not isinstance(col, str) or col not in frame:
                raise ValueError(f"缺少 {key} 对应列，请确认列映射")
            roles[key] = col
    hints = []
    historical = any("run" in s for s in request.get("sources", []))
    if "subject" not in roles and historical:
        hints.append("历史数据未指定被试编号。记录号、通道或时间窗不能作为独立被试")
    if "unit" not in design:
        candidates = [k for k in _LEVELS if k in roles]
        if candidates:
            design["unit"] = candidates[-1]
            hints.append(f"根据指定字段建议分析层级 {design['unit']}，可用 design.unit 调整")
        elif frames:
            hints.append("未声明被试字段，执行前请确认每行代表独立观测")
    if design.get("unit") is not None and design["unit"] not in _LEVELS:
        raise ValueError("unit 可选 subject、visit、channel、trial、window")
    if "subject" in roles:
        key = roles["subject"]
        subject_ids = frame[key].astype("string").str.strip()
        if subject_ids.isna().any() or subject_ids.eq("").any():
            raise ValueError("被试标识缺失，不能确认独立样本数")
        if subject_ids.duplicated().any():
            hints.append("同一被试有多行。请确认分析层级、汇总方式或重复观测模型")
            if "window" in roles or "window_time_s" in frame:
                hints.append("比较跨被试疲劳趋势时可按被试、访视和肌肉提取频率斜率。分析窗口变化须保留时间顺序和重叠信息")
            elif "visit" in roles or "condition" in roles:
                hints.append("比较同人条件可用配对或重复测量。跨人均值比较可指定每人汇总，偏态分布可考虑中位数")
            if design.get("independent_rows"):
                raise ValueError("同一被试重复出现，不能声明各行相互独立")
    if frame.attrs.get("derived"):
        hints.append("汇总列仅预览结构与缺失情况，确认后计算并核验实际数值")
    repeated_source = _repeated_source_rows(frame, info, request.get("sources", []))
    if repeated_source and "subject" not in roles:
        hints.append("来源包含多窗或宽转长的重复观测，须核对被试编号及有效独立样本数")
    calls, reasons = resolve(frame, design, request)
    for call in calls:
        params, method = call["params"], call["method"]
        sid = params.get("subject", design.get("subject"))
        if repeated_source and not sid and method not in {
            "describe", "cross_correlation", "trend", "power", "sample_size",
            "bonferroni", "holm", "fdr_bh", "p_adjust"
        }:
            raise ValueError(f"{method} 不能把多窗或宽转长的重复观测当成独立样本，请指定被试列或先汇总")
        if sid:
            ids = frame[sid].astype("string").str.strip()
            if ids.isna().any() or ids.eq("").any():
                raise ValueError(f"{method} 被试编号缺失，无法核对分析单位")
            if design.get("independent_rows") and ids.duplicated().any():
                raise ValueError("同一被试重复出现，不能声明各行相互独立")
        if method in {"spearman", "pearson", "kendall", "partial", "correlation_matrix"}:
            if sid and ids.duplicated().any():
                raise ValueError(f"{method} 有重复被试。先筛选或汇总至每人一行，或明确选择重复测量模型")
        if method == "correlation_matrix":
            count = len(params["columns"])
            call.update(comparison_family="当前矩阵上三角中可计算的变量对，每对计一次",
                        candidate_pairs=count * (count - 1) // 2,
                        correction=params.get("correction", "fdr_bh"))
        elif method in {"dunn", "tukey", "games_howell"}:
            call["comparison_family"] = "所选水平的两两比较"
        elif method in {"bonferroni", "holm", "fdr_bh", "p_adjust"}:
            call["comparison_family"] = "指定列中全部 p 值，须完整"
        call["unit"] = design.get("unit")
    if "subject" not in roles and historical:
        if any(not c["params"].get("subject") and c["method"] not in ("describe", "cross_correlation", "trend")
               for c in calls) and not design.get("independent_rows"):
            raise ValueError("历史推断需要被试列或经核对的 independent_rows 声明，可先按 signal_id 联接标识映射表")
    config = [{k: v for k, v in s.items() if k not in {"path", "run", "records"}}
              for s in request.get("sources", [])]
    plan = _safe({"schema": "bsstats.plan/1", "sources": info, "mapping": config,
                  "request_sha256": _hash(request), "runtime": _runtime(),
                  "operations": ops, "design": design, "audit": audit, "rows": len(frame),
                  "columns": list(frame.columns), "units": frame.attrs.get("units", {}),
                  "subjects": subject_ids.nunique() if "subject" in roles else None,
                  "methods": calls, "recommendations": reasons, "warnings": hints, "outputs": opts})
    plan["confirmation_token"] = _hash(plan)
    return plan, frames


def preview(request, *, history_reader=read_history):
    """Validate inputs and method choices without fitting any statistical model."""
    return _context(copy.deepcopy(request), history_reader)[0]


def _target(out, request):
    target = Path(out)
    if target.is_symlink() or target.exists():
        raise ValueError("结果目录必须是全新路径")
    target = target.resolve()
    if (any((parent / "run_state.json").exists() for parent in target.parents)
            or any(target.is_relative_to(Path(s["run"]).resolve())
                   for s in request.get("sources", []) if "run" in s)):
        raise ValueError("禁止将结果写入历史目录")
    return target


def _publish(target, plan, result, frame):
    from .presentation import write_outputs
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".bsstats-") as tmp:
        root = Path(tmp) / "new"
        root.mkdir()
        for filename, data in (("plan.json", plan), ("results.json", result)):
            (root / filename).write_text(_json(data), encoding="utf-8")
        write_outputs(root, result, plan["outputs"])
        if plan["outputs"].get("merged"):
            frame.to_json(root / "merged.json", orient="records", force_ascii=False, date_format="iso")
            (root / "lineage.json").write_text(_json(frame.attrs.get("lineage", [])), encoding="utf-8")
        files = {p.relative_to(root).as_posix(): _file(p) for p in sorted(root.rglob("*")) if p.is_file()}
        manifest = {"schema": "bsstats.run/1", "status": result["status"], "files": files,
                    "plan": plan["confirmation_token"], "runtime": plan["runtime"]}
        (root / "manifest.json").write_text(_json(manifest), encoding="utf-8")
        if target.exists() or target.is_symlink():
            raise ValueError("目标已存在，取消写入")
        root.rename(target)


def run(request, *, confirm_plan, out=None, history_reader=read_history):
    """Run the reviewed operations once, and optionally write a fresh results directory."""
    req = copy.deepcopy(request)
    plan, frames = _context(req, history_reader)
    if not confirm_plan or confirm_plan != plan["confirmation_token"]:
        raise ValueError("确认标识缺失或输入、版本、方法已变化，请重新预览")
    target = _target(out, req) if out is not None else None
    design = plan["design"]
    frame, audit = (prepare(frames, req["sources"], plan["operations"], design, preview=False)
                    if frames else (pd.DataFrame(), []))
    if (list(frame.columns) != plan["columns"] or len(frame) != plan["rows"]
            or _safe(audit) != plan["audit"]):
        raise ValueError("实际合并结果与预览结构不同，已停止")
    methods, results = registry(), []
    frame.attrs["repeated_source"] = _repeated_source_rows(frame, plan["sources"], req.get("sources", []))
    for call in plan["methods"]:
        name = call["method"]
        item = {"method": name, "warnings": [], "rows": [], "unit": call["unit"],
                "params": call["params"], "input_rows": len(frame)}
        try:
            impl = methods[name][1]
            payload = impl.compute(frame.copy(), name, copy.deepcopy(call["params"]), design.copy())
            if not payload.get("rows") and not payload.get("tables"):
                raise ValueError("方法未返回有效结果")
            item.update(_safe(payload))
            item["status"] = "partial" if any(row.get("issue") for row in item["rows"]) else "success"
        except (MemoryError, RecursionError):
            raise
        except Exception as exc:
            # Optional fitting backends also raise their own convergence and domain errors.
            item.update(status="failed", error=str(exc) or type(exc).__name__)
        results.append(item)
    states = {r["status"] for r in results}
    status = "complete" if states == {"success"} else "failed" if states == {"failed"} else "partial"
    result = _safe({"schema": "bsstats.results/1", "status": status, "results": results,
                    "warnings": plan["warnings"], "audit": audit})
    if target is not None:
        _publish(target, plan, result, frame)
    return result
