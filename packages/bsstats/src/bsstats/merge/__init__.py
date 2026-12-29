"""Plan and materialize explicit table operations, preserving source row identity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# Internal position names are reserved only while preparing a frame.
_ROW = "__bsstats_row__"
_RIGHT = "__bsstats_right__"
_STATUS = "__bsstats_match__"
_RESERVED = {_ROW, _RIGHT, _STATUS}
_LEVELS = ("subject", "visit", "channel", "trial", "window")
_TIME_KEYS = {"time", "time_s", "start_time_s", "window_time_s", "timestamp",
              "start_sample", "seconds", "onset", "onset_s"}


@dataclass
class _Table:
    frame: pd.DataFrame
    units: dict[str, str]
    lineage: list[tuple[tuple[str, int], ...]]
    # The values of these fields are deliberately unavailable during preview.
    derived: frozenset[str] = frozenset()
    time_keys: frozenset[str] = frozenset()


def _names(values, role):
    if isinstance(values, str):
        values = [values]
    if (not isinstance(values, list) or not values
            or not all(isinstance(v, str) and v.strip() and v not in _RESERVED for v in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{role} 须为非空、不重复的名称")
    return values


def _require(frame, columns):
    if not set(columns) <= set(frame):
        raise ValueError(f"缺少指定列 {sorted(set(columns) - set(frame))}")


def _combine_units(*maps):
    result = {}
    for units in maps:
        if not isinstance(units, dict):
            raise ValueError("units 应按列声明")
        for name, value in units.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError("单位须为非空字符串")
            value = value.strip()
            if name in result and result[name] != value:
                raise ValueError(f"{name} 单位冲突，需先明确换算")
            result[name] = value
    return result


def _source(raw, spec):
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        raise ValueError("输入须为包含数据的表格")
    _names(list(raw.columns), "输入列")
    alias = spec["alias"]
    positions = raw.attrs.get("source_rows", range(1, len(raw) + 1))
    if len(positions) != len(raw):
        raise ValueError("来源行编号与数据不一致")
    lineage = [((alias, int(i)),) for i in positions]
    rename = spec.get("rename", {})
    if not isinstance(rename, dict):
        raise ValueError("rename 须为原列名到目标列名的映射")
    _require(raw, rename)
    names = _names([rename.get(c, c) for c in raw], "重命名后的列")
    frame = raw.reset_index(drop=True).copy()
    frame.attrs.clear()
    if spec.get("id_columns"):
        ids = _names(spec["id_columns"], "id_columns")
        _require(frame, ids)
        for col in ids:
            frame[col] = frame[col].astype("string").str.strip()
    frame.columns = names
    units = _combine_units({rename.get(k, k): v for k, v in raw.attrs.get("units", {}).items()},
                           spec.get("units", {}))
    _require(frame, units)
    if "wide_to_long" in spec:
        cfg = spec["wide_to_long"]
        if not isinstance(cfg, dict) or cfg.keys() - {"id_vars", "value_vars", "var_name", "value_name"}:
            raise ValueError("wide_to_long 须包含标识列和测量列")
        ids = _names(cfg.get("id_vars"), "id_vars")
        values = _names(cfg.get("value_vars"), "value_vars")
        var, value = _names([cfg.get("var_name", "visit"), cfg.get("value_name", "value")], "宽表转换列")
        _require(frame, ids + values)
        if set(ids) & set(values) or {var, value} & set(frame):
            raise ValueError("宽表转换的标识列、测量列或新列重复")
        measured_units = {units.get(k) for k in values}
        if len(measured_units) != 1:
            raise ValueError("宽表转换的测量列单位缺失或不一致")
        units = {k: units[k] for k in ids if k in units}
        if None not in measured_units:
            units[value] = measured_units.pop()
        frame[_ROW] = np.arange(len(frame))
        frame = frame.melt(id_vars=[*ids, _ROW], value_vars=values, var_name=var, value_name=value)
        lineage = [lineage[i] for i in frame.pop(_ROW)]
    if "where" in spec:
        where = spec["where"]
        if not isinstance(where, dict) or not where:
            raise ValueError("where 须按列声明要保留的值")
        _require(frame, where)
        for name, values in where.items():
            choices = values if isinstance(values, list) else [values]
            if not choices or any(not isinstance(v, (int, float, str, bool)) for v in choices):
                raise ValueError("筛选值需为文本、数值、布尔值或由这些值组成的列表")
            frame = frame.loc[frame[name].isin(choices)]
        if frame.empty:
            raise ValueError("筛选条件未匹配任何观测")
        lineage = [lineage[i] for i in frame.index]
        frame = frame.reset_index(drop=True)
    time_keys = frozenset(rename.get(c, c) for c in raw if c.lower() in _TIME_KEYS)
    return _Table(frame, units, lineage, time_keys=time_keys.intersection(frame.columns))


def _audit(table, design):
    frame = table.frame
    details = {"rows": len(frame), "units": table.units.copy(),
               "missing": {col: int(n) for col, n in frame.isna().sum().items() if n}}
    for level in _LEVELS:
        field = design.get(level)
        if isinstance(field, str) and field in frame:
            values = frame[field].astype("string").str.strip() if level == "subject" else frame[field]
            details[f"{level}_count"] = int(values.nunique(dropna=True))
    return details


def _append(parts):
    names = list(parts[0].frame)
    if any(set(t.frame) != set(names) for t in parts):
        raise ValueError("追加时各表须具有相同列，请先映射字段")
    units = _combine_units(*(t.units for t in parts))
    if any(set(t.units) != set(units) for t in parts):
        raise ValueError("追加时部分表缺少对应单位声明")
    frame = pd.concat([t.frame[names] for t in parts], ignore_index=True)
    return _Table(frame, units, [line for t in parts for line in t.lineage],
                  frozenset().union(*(t.derived for t in parts)),
                  frozenset().union(*(t.time_keys for t in parts)))


def _keys(frame, columns):
    _require(frame, columns)
    invalid = frame[columns].isna().any(axis=1)
    for key in columns:
        invalid |= frame[key].astype("string").str.strip().eq("").fillna(True)
    if invalid.any():
        raise ValueError(f"匹配或分组字段有 {int(invalid.sum())} 条缺失记录，需补全或明确排除")


def _join(a, b, op, log, design):
    keys = _names(op.get("on"), "on")
    time_keys = a.time_keys | b.time_keys | {k for k in keys if k.lower() in _TIME_KEYS or k == design.get("time")}
    if "time_aligned" in op and type(op["time_aligned"]) is not bool:
        raise ValueError("time_aligned 需明确填写布尔值")
    if time_keys.intersection(keys) and "clock_id" not in keys and not op.get("time_aligned"):
        raise ValueError("按时间连接前需核对共同时间原点和单位，使用 clock_id 匹配或明确 time_aligned=true")
    if set(keys) & (a.derived | b.derived):
        raise ValueError("汇总产生的指标不能作为匹配键")
    how = op.get("how", "inner")
    cardinality = op.get("validate", "one_to_one")
    if how not in ("inner", "left", "right", "outer"):
        raise ValueError("how 须为 inner、left、right 或 outer")
    if cardinality not in ("one_to_one", "one_to_many", "many_to_one"):
        raise ValueError("仅支持一对一、一对多或多对一，请先处理多对多关系")
    left, right = a.frame.copy(), b.frame.copy()
    _keys(left, keys)
    _keys(right, keys)
    collision = (set(left) & set(right)) - set(keys)
    if collision:
        raise ValueError(f"同名非匹配列须提前重命名 {sorted(collision)}")
    units = _combine_units(a.units, b.units)
    for side, frame in (("left", left), ("right", right)):
        duplicates = int(frame.duplicated(keys, keep=False).sum())
        log[side + "_rows"] = len(frame)
        log[side + "_duplicate_rows"] = duplicates
        allow = "many_to_one" if side == "left" else "one_to_many"
        if duplicates and cardinality != allow:
            raise ValueError(f"{side} 有 {duplicates} 条记录的匹配键重复，与 {cardinality} 不符")
    left[_ROW], right[_RIGHT] = np.arange(len(left)), np.arange(len(right))
    try:
        # Audit unmatched observations independently of the requested join type.
        merged = left.merge(right, on=keys, how="outer", validate=cardinality, indicator=_STATUS)
    except (TypeError, ValueError) as exc:
        raise ValueError("匹配键类型或基数不兼容，请核对标识列与映射") from exc
    status = merged.pop(_STATUS)
    for state in ("both", "left_only", "right_only"):
        log[state] = int((status == state).sum())
    if not log["both"]:
        raise ValueError("没有共同匹配键，请核对标识列、访视和条件映射")
    if how != "outer":
        keep = status == "both"
        if how != "inner":
            keep |= status == how + "_only"
        merged = merged.loc[keep].copy()
    order = [_RIGHT, _ROW] if how == "right" else [_ROW, _RIGHT]
    merged = merged.sort_values(order, kind="stable").reset_index(drop=True)
    lineage = [(a.lineage[int(i)] if pd.notna(i) else ()) +
               (b.lineage[int(j)] if pd.notna(j) else ())
               for i, j in zip(merged.pop(_ROW), merged.pop(_RIGHT), strict=True)]
    return _Table(merged, units, lineage, a.derived | b.derived, a.time_keys | b.time_keys)


def _numeric(frame, column):
    values = frame[column]
    if (pd.api.types.is_complex_dtype(values) or pd.api.types.is_datetime64_any_dtype(values)
            or pd.api.types.is_timedelta64_dtype(values)):
        raise ValueError("汇总值和时间轴需为实数")
    converted = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if (np.isnan(converted) & values.notna().to_numpy()).any() or np.isinf(converted).any():
        raise ValueError(f"{column} 包含非数值或无穷值，请检查缺失值设置")
    return converted


def _aggregate(part, op, log, preview, drop_missing):
    frame = part.frame
    keys = _names(op.get("by"), "by")
    if set(keys) & part.derived:
        raise ValueError("汇总产生的指标不能作为分组键")
    _keys(frame, keys)
    specs = op.get("metrics")
    if not isinstance(specs, dict) or not specs:
        raise ValueError("metrics 须声明输出列与汇总规则")
    _names([*keys, *specs], "汇总后的列")
    units = {k: part.units[k] for k in keys if k in part.units}
    methods = {"mean": np.mean, "median": np.median, "min": np.min, "max": np.max,
               "sum": np.sum, "count": len, "std": lambda v: np.std(v, ddof=1)}
    groups = list(frame.groupby(keys, sort=False, observed=True, dropna=False).indices.values())
    result = frame.iloc[[idx[0] for idx in groups]][keys].reset_index(drop=True)
    lineage = [tuple(pair for row in idx for pair in part.lineage[row]) for idx in groups]
    log.update(input_rows=len(frame), omitted={}, insufficient_groups={})
    for name, cfg in specs.items():
        if not isinstance(cfg, dict) or cfg.keys() - {"column", "method", "time"}:
            raise ValueError("每个汇总规则须提供 column 与 method")
        method, col = cfg.get("method"), cfg.get("column")
        _names([col], "column")
        if not isinstance(method, str) or (method not in methods and method != "slope"):
            raise ValueError("未知汇总方法")
        _require(frame, [col])
        y = _numeric(frame, col)
        valid = np.isfinite(y)
        unit = part.units.get(col)
        if method == "slope":
            time = cfg.get("time")
            _names([time, col], "时间列和测量列")
            if time in part.derived:
                raise ValueError("汇总产生的指标不能作为时间轴")
            _require(frame, [time])
            x = _numeric(frame, time)
            valid &= np.isfinite(x)
            if unit:
                unit += "/" + part.units.get(time, time)
        if method == "count":
            unit = "1"
        if unit:
            units[name] = unit
        log["omitted"][name] = int((~valid).sum())
        if not drop_missing and not valid.all():
            raise ValueError(f"{name} 汇总输入有缺失，如需按指标剔除请指定 design.missing=drop")
        log["insufficient_groups"][name] = 0
        values = []
        for group in groups:
            idx = group[valid[group]]
            minimum = {"count": 0, "std": 2, "slope": 2}.get(method, 1)
            if len(idx) < minimum or (method == "slope" and np.ptp(x[idx]) == 0):
                log["insufficient_groups"][name] += 1
                values.append(np.nan)
            elif preview:
                # Keep the expected missing mask without fitting slopes or reducing values.
                values.append(0.0)
            elif method == "slope":
                tx = x[idx] - x[idx].mean()
                values.append(float(tx @ (y[idx] - y[idx].mean()) / (tx @ tx)))
            else:
                values.append(methods[method](y[idx]))
        result[name] = values
    return _Table(result, units, lineage, frozenset(specs), part.time_keys.intersection(keys))


def prepare(frames: dict[str, pd.DataFrame], sources: list[dict], operations: list[dict],
            design: dict, *, preview: bool) -> tuple[pd.DataFrame, list[dict]]:
    """Apply a directed sequence of operations. Only the final output is returned.

    Preview supplies shape and missingness only for aggregate columns. The caller
    must prepare again with preview=False before computing any statistical result.
    """
    if not isinstance(design, dict) or not isinstance(operations, list) or not isinstance(sources, list):
        raise ValueError("design 须为对象，sources 与 operations 须为列表")
    names = _names([s.get("alias") if isinstance(s, dict) else None for s in sources], "来源别名")
    if set(frames) != set(names):
        raise ValueError("数据表与来源别名不一致")
    tables, audit = {}, []
    for name, spec in zip(names, sources, strict=True):
        tables[name] = _source(frames[name], spec)
        audit.append({"op": "source", "alias": name, "input_rows": len(frames[name]),
                      **_audit(tables[name], design)})
    unused = set(names)
    final = names[0]
    for index, op in enumerate(operations, 1):
        if not isinstance(op, dict):
            raise ValueError("合并操作须为对象")
        kind = op.get("op")
        final = _names([op.get("as", f"step{index}")], "操作结果名")[0]
        if final in tables:
            raise ValueError("操作结果不能覆盖已有来源或步骤")
        log = {"op": kind, "alias": final}
        if kind == "join":
            allowed = {"left", "right", "on", "how", "validate", "time_aligned"}
            inputs = _names([op.get("left"), op.get("right")], "连接来源")
        elif kind == "append":
            allowed = {"sources"}
            inputs = _names(op.get("sources"), "追加来源")
        elif kind == "aggregate":
            allowed = {"source", "by", "metrics"}
            inputs = _names([op.get("source")], "汇总来源")
        else:
            raise ValueError("操作仅支持 join、append 或 aggregate")
        if op.keys() - allowed - {"op", "as"}:
            raise ValueError(f"{kind} 包含未识别的配置字段")
        if not set(inputs) <= tables.keys():
            raise ValueError("操作引用未知来源")
        if kind == "join":
            table = _join(tables[inputs[0]], tables[inputs[1]], op, log, design)
        elif kind == "append":
            table = _append([tables[k] for k in inputs])
        else:
            table = _aggregate(tables[inputs[0]], op, log, preview, design.get("missing") == "drop")
        tables[final] = table
        unused.difference_update(inputs)
        unused.add(final)
        audit.append({**log, "sources": inputs, **_audit(table, design)})
    if unused != {final}:
        raise ValueError("存在未合并来源或步骤，请明确追加、连接或汇总路径")
    result = tables[final]
    for level in (*_LEVELS, "condition", "time", "group"):
        name = design.get(level)
        if isinstance(name, str) and name:
            _require(result.frame, [name])
            if name in result.derived:
                raise ValueError("汇总产生的指标不能作为观测层级标识")
    result.frame.attrs.update(lineage=result.lineage, units=result.units,
                              derived=sorted(result.derived))
    return result.frame, audit


__all__ = ["prepare"]
