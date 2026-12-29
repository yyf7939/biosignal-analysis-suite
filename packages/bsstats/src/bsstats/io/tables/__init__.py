"""Read local, rectangular tables without interpreting identifiers as numbers."""
from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path
import re

import pandas as pd


def _excel_cell(cell):
    if cell.data_type in ("f", "e"):
        raise ValueError(f"Excel {cell.coordinate} 含公式或错误，请提供已核对的数值表")
    value = cell.value
    # A numeric cell may display a fixed-width identifier such as 00042.
    fmt = cell.number_format or ""
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and re.fullmatch(r"0{2,}", fmt) and value >= 0 and int(value) == value):
        return str(int(value)).zfill(len(fmt))
    return value


def _rows(path, spec):
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        if "sheet" in spec and spec["sheet"] not in (None, 0):
            raise ValueError("CSV/TSV 不支持选择工作表")
        try:
            with path.open(encoding=spec.get("encoding", "utf-8-sig"), newline="") as stream:
                yield from csv.reader(stream, delimiter="\t" if suffix == ".tsv" else ",", strict=True)
        except (csv.Error, UnicodeError, LookupError) as exc:
            raise ValueError("表格编码、引号或分隔符无效") from exc
        return
    if suffix != ".xlsx":
        raise ValueError("仅支持本地 CSV、TSV 或 XLSX 表格")
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ValueError("读取 XLSX 需要安装 openpyxl") from exc
    sheet = spec.get("sheet", 0)
    book = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        if type(sheet) is int and 0 <= sheet < len(book.worksheets):
            ws = book.worksheets[sheet]
        elif isinstance(sheet, str) and sheet in {w.title for w in book.worksheets}:
            ws = book[sheet]
        else:
            raise ValueError("工作表不存在，请指定名称或从 0 开始的索引")
        for cells in ws.iter_rows():
            yield [_excel_cell(cell) for cell in cells]
    finally:
        book.close()


def _convert(series, identifier):
    if identifier:
        return series.astype("string")
    observed = series.dropna()
    if observed.empty:
        return series
    # Do not destroy leading zeros or high precision when the table lacks a
    # declared identifier column. Explicit conversion can happen after mapping.
    if any(isinstance(v, bool) or not isinstance(v, (str, int, float, Decimal))
           or (isinstance(v, str) and re.match(r"^[+-]?(?:0\d|\d{16,})", v))
           for v in observed):
        return series
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().equals(series.isna()):
        return numeric
    return series


def read_table(spec: dict) -> pd.DataFrame:
    """Load one table. id_columns and missing_values refer to original input."""
    if not isinstance(spec, dict) or not isinstance(spec.get("path"), (str, Path)):
        raise ValueError("表格来源须提供 path")
    path = Path(spec["path"])
    if not path.is_file():
        raise ValueError("表格文件不存在")
    ids = spec.get("id_columns", [])
    missing = spec.get("missing_values", [])
    if (not isinstance(ids, list) or not all(isinstance(v, str) and v.strip() for v in ids)
            or len(set(ids)) != len(ids) or not isinstance(missing, list)
            or not all(isinstance(v, str) for v in missing)):
        raise ValueError("id_columns 和 missing_values 须为字符串列表，标识列不可重复")
    missing = {"", *missing}
    header, rows, numbers = None, [], []
    iterator = _rows(path, spec)
    try:
        for n, row in enumerate(iterator, 1):
            cells = [v.strip() if isinstance(v, str) else v for v in row]
            if not any(v is not None and v != "" for v in cells):
                continue
            if header is None:
                if path.suffix.lower() == ".xlsx":
                    while cells and cells[-1] in (None, ""):
                        cells.pop()
                if any(v in (None, "") for v in cells):
                    raise ValueError("表头存在空列名")
                header = [str(v) for v in cells]
                if len(set(header)) != len(header):
                    raise ValueError("表头列名重复")
                if not set(ids).issubset(header):
                    raise ValueError("表中缺少声明的标识列")
                continue
            if path.suffix.lower() == ".xlsx":
                if any(v not in (None, "") for v in cells[len(header):]):
                    raise ValueError(f"第 {n} 行有数据列缺少表头")
                cells = cells[:len(header)] + [None] * max(0, len(header) - len(cells))
            if len(cells) != len(header):
                raise ValueError(f"第 {n} 行列数与表头不一致")
            rows.append([None if v is None or v in missing else v for v in cells])
            numbers.append(n)
    finally:
        iterator.close()
    if not rows:
        raise ValueError("表格缺少表头或数据行")
    frame = pd.DataFrame(rows, columns=header, dtype=object)
    for name in header:
        frame[name] = _convert(frame[name], name in ids)
    frame.attrs["source_rows"] = numbers
    return frame


__all__ = ["read_table"]
