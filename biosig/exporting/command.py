"""CLI integration and atomic publication of a fixed workflow."""
from __future__ import annotations

import json
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from ..contracts import checksum
from ..persistence import file_sha256


def add_parser(sub):
    export = sub.add_parser("export", help="从完整交付的历史运行独立导出算法")
    modes = export.add_subparsers(dest="operation", required=True)
    for op, help_text in (("inspect", "查看实际交付的算法端口"), ("preview", "预览流程和依赖"),
                          ("build", "写入全新的独立包目录")):
        parser = modes.add_parser(op, help=help_text)
        parser.add_argument("--from-run", type=Path, required=True, help="只读历史运行目录")
        parser.add_argument("--json", action="store_true", help="输出结构化信息")
        if op == "inspect":
            continue
        parser.add_argument("--source", type=Path, help="原版本的本地源码目录、ZIP 或 wheel")
        scope = parser.add_mutually_exclusive_group(required=True)
        scope.add_argument("--all", action="store_true", help="完整算法流程")
        scope.add_argument("--select", action="append", help="可重复指定输出编号、步骤、能力名或基础指标")
        parser.add_argument("--figures", action="store_true", help="附带结果绘图")
        parser.add_argument("--report", action="store_true", help="附带 Markdown 结果摘要")
        parser.add_argument("--format", choices=("source", "offline"), default="source")
        parser.add_argument("--wheelhouse", type=Path, help="可信的本地 wheel 目录，离线包必填")
        if op == "build":
            parser.add_argument("--out", type=Path, required=True, help="须为全新目录")


def _json(data):
    # Input order is significant for variadic methods.
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _license():
    local = Path(__file__).resolve().parents[2] / "LICENSE"
    if (local.parent / "pyproject.toml").is_file() and local.is_file():
        return local.read_text(encoding="utf-8")
    dist = metadata.distribution("biosignal-analysis-suite")
    for file in dist.files or ():
        if file.name == "LICENSE" and ".dist-info/" in file.as_posix():
            return dist.locate_file(file).read_text(encoding="utf-8")
    raise ValueError("找不到 BioSignal 的许可文件，不能生成可分发包")


def _guide(pipeline, dependencies):
    info = dependencies["target"]
    install = "python -m pip install "
    if dependencies["offline"]:
        install += "--no-index --find-links wheelhouse --require-hashes "
    lines = [
        "# 固定算法包", "",
        f"目标环境为 {info['system']} {info['machine']}，{info['implementation']} {info['python']}。",
        "在包根目录和隔离的 Python 环境中安装依赖。运行无需 BioSignal 主工程。", "",
        "```shell", install + "-r requirements.lock", "```", "",
        "## 输入", "",
        "复制 inputs.example.json，替换样例路径，按 pipeline.json 的 sources 顺序准备新记录。",
        "每条记录使用 path 或 data 之一。路径相对于输入清单。数组按通道 × 采样点排列。",
        "支持 NPY、NPZ、带表头的 CSV/TSV。fNIRS 也支持 SNIRF，须有相符的光学采集信息。",
        "若文件自身包含单位、采样率和通道信息，可省略对应字段。光学文件使用原始单位，",
        "归一化后的单位须符合 pipeline.json。事件以秒为单位，",
        "events 为含 onset、label、duration 的数组。按角色补齐 metadata_required 所列元数据。",
        "原始数据、受试者信息和事件序列须由调用者提供。", "",
        "## 调用", "", "```shell", "python main.py --input inputs.json --out new_results", "```", "",
        "```python", "import json", "from pathlib import Path", "from fixed_pipeline import run",
        'records = json.loads(Path("inputs.json").read_text(encoding="utf-8"))["records"]',
        'result = run(records)  # 也可为每条记录提供 data 数组，或指定 out="new_results"',
        "```", "", "函数中的相对路径从当前工作目录解析。指定 out 时使用新目录。",
        "results.json 中的 npz 字段指向 arrays.npz 的数组键。读取时使用 allow_pickle=False。",
        "运行者不能通过输入清单改动步骤或算法设置。结果仅供研究，分发前请核对通道名称、",
        "任务标识、条件名称、算法参数及各项许可。", "", "## 已选择的数值输出", "",
    ]
    for row in pipeline["outputs"]:
        lines.append(f"- `{row['id']}` · {row['capability']} · {', '.join(row['sources'])}")
    if pipeline["figures"]:
        lines.extend(["", "有适用的数值序列时输出 PNG 图。"])
    if pipeline["report"]:
        lines.extend(["", "输出 report.md 数值摘要。"])
    return "\n".join(lines) + "\n"


def _example(pipeline):
    records = []
    for role in pipeline["sources"]:
        row = {k: role[k] for k in ("signal_id", "modality", "sfreq", "ch_names", "units")}
        row["path"] = role["signal_id"] + (".snirf" if role["modality"] == "FNIRS" else ".npy")
        if role["modality"] == "FNIRS":
            # SNIRF units may differ from those of the normalized QC signal.
            row.pop("units")
        meta = {"task": role["task"]} if role["task"] else {}
        for name in role["metadata_required"]:
            parent = meta
            *parents, leaf = name.split(".")
            for key in parents:
                parent = parent.setdefault(key, {})
            parent.setdefault(leaf, None)
        row["metadata"] = meta
        if "event_labels_sha256" in role:
            row["events"] = []
        records.append(row)
    return {"records": records}


def _destination(root, out):
    if out.exists() or out.is_symlink():
        raise ValueError("导出目标须为新目录，不覆盖已有文件")
    target = out.resolve()
    if (target.is_relative_to(root.resolve()) or target.is_relative_to(Path(__file__).resolve().parents[1])
            or any((p / "run_state.json").exists() for p in target.parents)):
        raise ValueError("导出目录不可位于历史运行或程序源码内部")
    return target


def _publish(target, pipeline, config, files, deps, manifest):
    from .packaging import write_dependencies

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".biosig-export-", dir=target.parent) as temp:
        dest = Path(temp) / "bundle"
        dest.mkdir()
        for relative, text in files.items():
            path = dest / "fixed_pipeline" / relative
            if not path.resolve().is_relative_to((dest / "fixed_pipeline").resolve()):
                raise ValueError("独立模块路径无效")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        documents = {
            "pipeline.json": _json(pipeline),
            "config.json": _json(config),
            "inputs.example.json": _json(_example(pipeline)),
            "main.py": 'from fixed_pipeline import main\n\nif __name__ == "__main__":\n    raise SystemExit(main())\n',
            "README.md": _guide(pipeline, deps),
            "LICENSE": _license(),
        }
        for name, text in documents.items():
            (dest / name).write_text(text, encoding="utf-8", newline="\n")
        write_dependencies(dest, deps)
        inventory = {path.relative_to(dest).as_posix(): "sha256:" + file_sha256(path)
                     for path in sorted(dest.rglob("*")) if path.is_file()}
        (dest / "manifest.json").write_text(_json({**manifest, "files": inventory}),
                                             encoding="utf-8", newline="\n")
        if target.exists() or target.is_symlink():
            raise ValueError("目标目录已存在，取消发布")
        dest.rename(target)


def _execute(args):
    from . import graph
    from .source import load_run

    state = load_run(args.from_run)
    catalog = graph.catalog(state)
    source_hash = state["execution"]["package_sha256"]
    if args.operation == "inspect":
        return {"operation": "inspect", "package_sha256": source_hash, "outputs": catalog}

    from .adapters import collect
    from .archive import read_source
    from .packaging import resolve_dependencies, describe_dependencies
    from .portable import project

    target = _destination(args.from_run, args.out) if args.operation == "build" else None
    selected = graph.select(state, args.select or [], all_steps=args.all)
    pipeline, config = project(state, selected, figures=args.figures, report=args.report)
    code = read_source(state, args.source)
    files, packages = collect(code, pipeline, config)
    deps = resolve_dependencies(state, packages, offline=args.format == "offline", wheelhouse=args.wheelhouse)
    manifest = {
        "schema": "biosig.export/1", "package_sha256": source_hash,
        "source_reproduction_sha256": state["reproduction_sha256"],
        "source_plan_sha256": state["plan_sha256"],
        "workflow_sha256": checksum([pipeline, config]),
        "dependencies": describe_dependencies(deps),
    }
    explicit = {item["step"] for item in selected["outputs"]}
    kept = {s["step_id"] for s in selected["steps"]}
    # This mapping is shown locally only. Never include the original identifiers
    # or superseded configuration in the published manifest.
    original = {s["step_id"]: s["params"] for s in state["plan"]["steps"]}
    steps = []
    for old, new in zip(selected["steps"], pipeline["steps"], strict=True):
        key = old["step_id"]
        row = {"step": key, "fixed_step": new["step_id"], "capability": old["capability"],
               "required": key not in explicit, "params": config[new["step_id"]]}
        if original[key] != row["params"]:
            row["original_params"] = original[key]
        steps.append(row)
    sources = [{"original_signal_id": sid, **role}
               for sid, role in zip(selected["sources"], pipeline["sources"], strict=True)]
    result = {"operation": args.operation, **manifest, "sources": sources,
              "steps": steps, "outputs": [{"selected": old["id"], **new}
                                         for old, new in zip(selected["outputs"], pipeline["outputs"])],
              "excluded_steps": [s["step_id"] for s in state["plan"]["steps"] if s["step_id"] not in kept],
              "figures": args.figures, "report": args.report, "warnings": selected["warnings"]}
    if target is not None:
        _publish(target, pipeline, config, files, deps, manifest)
        result["out"] = str(target)
    return result


def run_command(args):
    try:
        result = _execute(args)
    except (ValueError, OSError, RuntimeError, LookupError, TypeError, SyntaxError, ImportError) as exc:
        if args.json:
            print(_json({"operation": args.operation, "error": str(exc)}), end="")
            return 1
        raise
    if args.json:
        print(_json(result), end="")
        return 0
    print("历史源码摘要", result["package_sha256"])
    for role in result.get("sources", []):
        print("输入", role["original_signal_id"], "→", role["signal_id"], role["modality"])
    for step in result.get("steps", []):
        print("必要依赖" if step["required"] else "选择步骤", step["step"], "→",
              step["fixed_step"], step["capability"])
        if "original_params" in step:
            print("已缩小计算范围，使用 --json 可查看原参数和固化参数")
    for row in result["outputs"]:
        print(row.get("selected", row["id"]), row["capability"],
              ("→ " + row["id"]) if "selected" in row else ", ".join(row["sources"]), row.get("blocked", ""))
    if "dependencies" in result:
        print("排除步骤", ", ".join(result["excluded_steps"]) or "无")
        print("依赖", ", ".join(p["name"] + "==" + p["version"] for p in result["dependencies"]["packages"]))
        print("图表", result["figures"], "报告", result["report"])
    for warning in result.get("warnings", []):
        print("提示", warning)
    if result.get("out"):
        print("已导出", result["out"])
    return 0
