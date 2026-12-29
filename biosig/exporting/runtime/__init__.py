"""Standalone algorithm runner. The CLI and Python entry point share all processing."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent


def _fixed_files():
    manifest = json.loads((_ROOT / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "biosig.export/1":
        raise ValueError("不支持的独立包版本")
    documents = []
    for name in ("pipeline.json", "config.json"):
        data = (_ROOT / name).read_bytes()
        if manifest["files"].get(name) != "sha256:" + sha256(data).hexdigest():
            raise ValueError(f"固定文件与导出清单不匹配 {name}")
        documents.append(json.loads(data))
    return documents


def _run(records, base, out):
    pipeline, params = _fixed_files()
    from .bindings import get_capability
    from .contracts import AnalysisRequest, RunContext, SkipStep
    from .inputs import prepare
    from .outputs import extract, write_results

    target = Path(out) if out is not None else None
    if target is not None and (target.exists() or target.is_symlink()
                               or any((p / "run_state.json").exists() for p in target.resolve().parents)):
        raise ValueError("输出须为历史运行目录以外的新路径")
    pool, roles, warnings = prepare(records, pipeline["sources"], base)
    seed = pipeline["seed"]
    request = AnalysisRequest("fixed", "fixed", roles, seed=seed)
    with TemporaryDirectory(prefix="fixed-pipeline-") as work:
        ctx = RunContext("fixed", request, work, seed, "fixed", "", rng=np.random.default_rng(seed))
        for step in pipeline["steps"]:
            key, name = step["step_id"], step["capability"]
            inputs = {port: pool[ref] for port, ref in step["inputs"].items()}
            capability = get_capability(name)
            config = params[key]
            check = capability.validate(inputs, config)
            if not check.ok:
                raise ValueError(f"{name}: {', '.join(check.errors)}")
            warnings.extend(check.warnings)
            try:
                result = capability.run(ctx, inputs, config)
            except SkipStep as exc:
                raise ValueError(f"{name}: 固定步骤无法执行，{exc}") from exc
            if result.metrics.get("fallback") == "passthrough" or result.metrics.get("unmet"):
                raise ValueError(f"{name}: 固定步骤回退或未完整交付")
            warnings.extend(result.warnings)
            for port, item in result.outputs.items():
                if isinstance(item, dict) and item.get("unmet"):
                    raise ValueError(f"{name}: {item['unmet']}")
                if getattr(item, "metadata", {}).get("_fnirs_failed_cleanup"):
                    raise ValueError(f"{name}: 光学校正未完成")
                pool[f"{key}.{port}"] = item
        outputs = {}
        for spec in pipeline["outputs"]:
            ref = f"{spec['step']}.{spec['port']}"
            if ref not in pool:
                raise ValueError(f"{spec['id']}: 本次输入未产出所选结果")
            outputs[spec["id"]] = extract(spec, pool[ref])

    response = {"outputs": outputs, "warnings": list(dict.fromkeys(map(str, warnings)))}
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=".fixed-results-") as work:
            folder = Path(work) / "results"
            folder.mkdir()
            write_results(response, folder, pipeline)
            if target.exists() or target.is_symlink():
                raise ValueError("输出目录已存在")
            folder.rename(target)
    return response


def run(records, *, out=None):
    """Return selected results in memory. Pass a new directory as out to also save files."""
    return _run(records, Path.cwd(), out)


def main(argv=None):
    parser = argparse.ArgumentParser(description="运行固定流程")
    parser.add_argument("--input", required=True, type=Path, help="输入 JSON，文件路径相对于清单所在目录")
    parser.add_argument("--out", required=True, type=Path, help="新建结果目录")
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            if set(data) != {"records"}:
                raise ValueError("输入 JSON 顶层对象仅接受 records")
            data = data["records"]
        _run(data, args.input.resolve().parent, args.out)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, ArithmeticError, IndexError) as exc:
        print(f"未交付：{exc}", file=sys.stderr)
        return 2
    print(args.out / "results.json")
    return 0
