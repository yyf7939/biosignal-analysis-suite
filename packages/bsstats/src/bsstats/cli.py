"""Both CLI front ends use this command implementation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import _json, catalog, inspect_sources, preview, run
from .io.history import available_sources, read_history


def _request(path, current=None):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"请求字段重复 {key}")
            result[key] = value
        return result
    doc = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(doc, dict):
        raise ValueError("请求需要 JSON 对象")
    used = False
    for source in doc.get("sources", []):
        if not isinstance(source, dict):
            raise ValueError("来源须为对象")
        if source.get("run") == "$current":
            if current is None:
                raise ValueError("$current 需要 --from-run 指向已完成的运行目录")
            source["run"] = str(current.absolute())
            used = True
        for key in ("path", "run"):
            if key in source:
                source[key] = str(path.resolve().parent / source[key])
    if current is not None and not used:
        raise ValueError("--from-run 需要至少一项来源使用 run=$current")
    return doc


def main(argv=None, *, history_reader=read_history, prog="bsstats"):
    parser = argparse.ArgumentParser(prog=prog, description="独立统计分析，先预览再确认")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="列出方法和参数")
    for name in ("inspect", "preview", "run"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--request", type=Path, required=name != "inspect")
        cmd.add_argument("--from-run", type=Path, help="将 $current 绑定至已完成的运行目录")
        if name == "run":
            cmd.add_argument("--confirm-plan", required=True)
            cmd.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "catalog":
            data = catalog()
        elif args.command == "inspect" and not args.request:
            if not args.from_run:
                raise ValueError("inspect 请指定 --request 或 --from-run")
            data = available_sources(args.from_run)
        else:
            req = _request(args.request, args.from_run)
            if args.command == "inspect":
                data = inspect_sources(req, history_reader=history_reader)
            elif args.command == "preview":
                data = preview(req, history_reader=history_reader)
            else:
                data = run(req, confirm_plan=args.confirm_plan, out=args.out,
                           history_reader=history_reader)
        print(_json(data))
        return 2 if args.command == "run" and data["status"] != "complete" else 0
    except (ValueError, RuntimeError, LookupError, TypeError, OSError, ImportError) as exc:
        print(_json({"error": str(exc)}), file=sys.stderr)
        return 1
