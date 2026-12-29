"""Command-line interface for the BioSignal Analysis Suite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .contracts import AnalysisRequest, SignalRecord, checksum, jsonable
from .review import ConfirmationRequired
from .demo import build_demo_request, generate_demo_dataset, write_demo_request
from .identification import identify
from .ingest import NpzMigrationError, load_record, migrate_npz
from .intents import intent_ids
from .orchestrator import Orchestrator
from .registry import get_registry
from .rules.governance import RuleService
from .rules.models import RuleValidationError
from .rules.store import RuleStore, RuleStoreError


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["stats"]:
        from .stats_bridge import dispatch
        try:
            return dispatch(argv[1:])
        except (ValueError, ImportError) as exc:
            print(f"统计入口不可用，{exc}", file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(
        prog="biosig",
        description="EEG/EMG/ECG/fNIRS analysis suite: identify -> select -> compose -> execute -> report",
    )
    parser.add_argument("--version", action="version", version="biosig 0.4.0")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stats", help="独立统计包入口，查看方法、检查来源、预览与确认运行")

    from .exporting.command import add_parser as add_export_parser
    add_export_parser(sub)

    demo = sub.add_parser("demo", help="generate synthetic data and run the end-to-end demo")
    demo.add_argument(
        "--out",
        default=None,
        help="explicit new/empty output run directory; default unique runs/<run_id>",
    )
    demo.add_argument("--data", default="examples/data", help="synthetic data directory")
    demo.add_argument("--request", default="examples/e2e_request.json", help="request JSON output path")
    demo.add_argument("--regenerate", action="store_true", help="regenerate synthetic data")
    demo.add_argument("--fail-fast", action="store_true")

    run = sub.add_parser("run", help="run an analysis request")
    run.add_argument("--request", default=None, help="request JSON (required for a new run)")
    run.add_argument(
        "--out",
        default=None,
        help="explicit new/empty run directory; existing non-empty directories are refused",
    )
    run.add_argument(
        "--runs-dir",
        default=None,
        help="parent directory for an automatically named unique run (default: runs)",
    )
    run.add_argument(
        "--resume",
        default=None,
        metavar="RUN_DIR",
        help="resume a P2 checkpointed run directory; no --out or new --request is required",
    )
    run.add_argument("--fail-fast", action="store_true")
    run.add_argument("--json", action="store_true", help="print machine-readable summary")
    run.add_argument(
        "--require-complete",
        action="store_true",
        help=(
            "strict delivery exit codes: 0 only for a complete, verified delivery; "
            "1 for execution failure; 2 for partial/incomplete or unverifiable delivery"
        ),
    )
    run.add_argument(
        "--trust-model",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "explicitly trust one model file for this run (repeatable). Trust is a "
            "dedicated run parameter; request JSON metadata is never consulted. "
            "On --resume, repeat every originally trusted path; its saved SHA-256 "
            "is verified and no trust is inherited from run_state.json"
        ),
    )

    extend = sub.add_parser("extend", help="apply an existing protocol to original and additional records")
    extend.add_argument("--from-run", type=Path, required=True)
    extend.add_argument("--add", type=Path, required=True, help="JSON containing only additional signals")
    mode = extend.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="new/empty directory for a full rerun")
    mode.add_argument("--check-only", action="store_true", help="validate compatibility without executing")
    extend.add_argument("--trust-model", action="append", metavar="PATH")
    extend.add_argument("--json", action="store_true")

    reuse = sub.add_parser("reuse", help="run a saved analysis seed on independent data")
    reuse.add_argument("--seed", required=True, help="local seed code or .biosig.json file")
    reuse.add_argument("--data", required=True, type=Path, help="JSON containing only signals")
    reuse.add_argument("--changes", type=Path, help="JSON patch for a child protocol")
    reuse.add_argument("--labels", type=Path, help="new cohort label file, when required")
    reuse.add_argument("--external-model", type=Path, metavar="PATH",
                       help="declare the external validation model for this dataset, without granting trust")
    reuse.add_argument("--trust-model", action="append", metavar="PATH",
                       help="explicitly trust the declared external model for this run")
    reuse.add_argument("--json", action="store_true")
    reuse_mode = reuse.add_mutually_exclusive_group(required=True)
    reuse_mode.add_argument("--out", type=Path)
    reuse_mode.add_argument("--check-only", action="store_true")

    demo.add_argument("--json", action="store_true")
    for command in (run, demo, reuse, extend):
        command.add_argument("--confirm-plan", metavar="TOKEN",
                             help="confirm this exact preview after checking the proposed analysis")
    for command in (reuse, extend):
        command.add_argument("--label-map", type=Path, help="explicitly approved task/event/code aliases")
        command.add_argument("--label-reference", type=Path, help="independent experiment annotations")
        command.add_argument("--confirm-labels", metavar="TOKEN", help="confirm reviewed deviations on these inputs")
        command.add_argument("--label-report", type=Path, help="new path for a standalone alignment check")

    seeds = sub.add_parser("seed", help="manage local analysis protocols")
    actions = seeds.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    actions.add_parser("show").add_argument("key")
    actions.add_parser("import").add_argument("file", type=Path)
    export = actions.add_parser("export")
    export.add_argument("key", nargs="?")
    export.add_argument("--from-run", type=Path)
    export.add_argument("--out", type=Path, required=True)

    replay = sub.add_parser("reproduce", help="rerun a completed analysis and compare its outputs")
    replay.add_argument("--from-run", type=Path, required=True)
    replay.add_argument("--confirm-plan", metavar="TOKEN", help="confirm a replay that fits a model")
    replay.add_argument("--out", type=Path, required=True, help="new/empty independent directory")
    replay.add_argument("--trust-model", action="append", metavar="PATH", help="repeat each external model trust declaration")
    replay.add_argument("--json", action="store_true")

    plan = sub.add_parser("plan", help="resolve modalities and print the plan without executing")
    plan.add_argument("--request", required=True)
    plan.add_argument("--json", action="store_true")

    ident = sub.add_parser("identify", help="identify modality for one file")
    ident.add_argument("--file", required=True)
    ident.add_argument("--sfreq", type=float, default=None)
    ident.add_argument("--channels", default=None, help="comma-separated channel names")
    ident.add_argument("--hint", default=None)
    ident.add_argument("--json", action="store_true")

    migrate = sub.add_parser(
        "migrate-npz",
        help="convert one explicitly trusted legacy NPZ with pickled objects into a pickle-free NPZ",
    )
    migrate.add_argument("--input", required=True, help="legacy NPZ to read (trusted)")
    migrate.add_argument("--out", required=True, help="new NPZ path; must not exist")
    migrate.add_argument(
        "--trust-local-file",
        action="store_true",
        help="required confirmation that this local NPZ is trusted",
    )

    render = sub.add_parser(
        "render",
        help="re-render a completed run from saved artifacts without re-running analysis",
    )
    render.add_argument("--run", required=True, help="completed run directory (read-only)")
    render.add_argument("--out", required=True, help="new output directory (must not exist)")
    render.add_argument("--json", action="store_true", help="print machine-readable summary")

    qcfig = sub.add_parser(
        "qc-figures",
        help="export per-record PSD/topomap QC figures from a completed P2 run",
    )
    qcfig.add_argument("--from-run", required=True, help="completed run directory (read-only)")
    qcfig.add_argument("--out", required=True, help="new output directory (must not exist)")
    qcfig.add_argument(
        "--mode",
        choices=["abnormal", "all"],
        default="abnormal",
        help="abnormal: flagged records only (default); all: complete QC catalog",
    )
    qcfig.add_argument(
        "--signal-id",
        action="append",
        default=None,
        help="export only this signal/record (repeatable; explicit selector bypasses review filter)",
    )
    qcfig.add_argument(
        "--subject",
        action="append",
        default=None,
        help="export only this subject's records (repeatable; useful for a pair)",
    )
    qcfig.add_argument("--json", action="store_true", help="print machine-readable summary")

    catalog = sub.add_parser("catalog", help="print the capability catalogue")
    catalog.add_argument("--routes", action="store_true", help="列出分析入口和用途")

    rules = sub.add_parser("rules", help="rule lifecycle and audit commands")
    rsub = rules.add_subparsers(dest="rules_command", required=True)
    rlist = rsub.add_parser("list", help="list active rules")
    rlist.add_argument("--status", default=None)
    rshow = rsub.add_parser("show", help="show one active rule")
    rshow.add_argument("--id", required=True)
    rpropose = rsub.add_parser("propose", help="propose a rule from YAML/JSON")
    rpropose.add_argument("--file", required=True)
    rpropose.add_argument("--proposer", default="human")
    rpropose.add_argument("--rationale", default="")
    rvalidate = rsub.add_parser("validate", help="validate a proposal")
    rvalidate.add_argument("--id", required=True)
    revaluate = rsub.add_parser("evaluate", help="evaluate a proposal on rule benchmark cases")
    revaluate.add_argument("--id", required=True)
    revaluate.add_argument("--cases", default=None)
    rapprove = rsub.add_parser("approve", help="approve an evaluated proposal")
    rapprove.add_argument("--id", required=True)
    rapprove.add_argument("--approver", required=True)
    rapprove.add_argument("--note", default="")
    ractivate = rsub.add_parser("activate", help="activate an approved proposal")
    ractivate.add_argument("--id", required=True)
    ractivate.add_argument("--approver", required=True)
    ractivate.add_argument("--stage", choices=["shadow", "canary", "active"], default="shadow")
    ractivate.add_argument("--percent", type=int, default=None)
    ractivate.add_argument("--note", default="")
    rpromote = rsub.add_parser("promote", help="promote the active ruleset's activation stage")
    rpromote.add_argument("--stage", choices=["shadow", "canary", "active"], required=True)
    rpromote.add_argument("--approver", required=True)
    rpromote.add_argument("--percent", type=int, default=None)
    rrollback = rsub.add_parser("rollback", help="roll back to a previous version")
    rrollback.add_argument("--to", required=True)
    rrollback.add_argument("--approver", required=True)
    rrollback.add_argument("--note", default="")
    rdiff = rsub.add_parser("diff", help="diff two ruleset versions")
    rdiff.add_argument("--from", dest="from_version", required=True)
    rdiff.add_argument("--to", dest="to_version", required=True)
    rsub.add_parser("conflicts", help="list conflict records")
    rsub.add_parser("audit", help="show recent audit entries")
    rsub.add_parser("verify-audit", help="verify the audit hash chain")

    args = parser.parse_args(argv)
    args.analysis_preview = None
    try:
        if args.command == "export":
            from .exporting.command import run_command
            return run_command(args)
        if args.command == "demo":
            return _cmd_demo(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command in ("seed", "reuse"):
            return _cmd_seed(args)
        if args.command == "extend":
            return _cmd_extend(args)
        if args.command == "reproduce":
            from .reproduction import reproduce
            try:
                engine = Orchestrator()
                _notice_from_run(engine, args.from_run, args)
                comparison = reproduce(engine, args.from_run, args.out, args.trust_model)
                comparison["analysis_preview"] = args.analysis_preview
            except ConfirmationRequired as exc:
                return _pending(args, exc)
            except Exception as exc:
                if not args.json:
                    raise
                comparison = {"exit_code": 1, "matched": False, "error": str(exc)}
            if args.json:
                print(json.dumps(comparison, ensure_ascii=False, indent=2))
            else:
                print("reproduction:", "matched" if comparison["matched"] else "mismatch")
                print("comparison:", args.out / "reproduction.json")
                for problem in comparison["differences"]:
                    print(" -", problem)
            return comparison["exit_code"]
        if args.command == "plan":
            return _cmd_plan(args)
        if args.command == "identify":
            return _cmd_identify(args)
        if args.command == "migrate-npz":
            return _cmd_migrate_npz(args)
        if args.command == "render":
            return _cmd_render(args)
        if args.command == "qc-figures":
            return _cmd_qc_figures(args)
        if args.command == "catalog":
            if args.routes:
                from .method_routes.directory import directory
                print(json.dumps(directory(get_registry()), ensure_ascii=False, indent=2))
                return 0
            return _cmd_catalog()
        if args.command == "rules":
            return _cmd_rules(args)
    except ConfirmationRequired as exc:
        return _pending(args, exc)
    except (RuleValidationError, RuleStoreError, OrchestrationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 2


# Imported late to keep CLI help fast and avoid circular import at module load.
from .orchestrator import OrchestrationError  # noqa: E402


def _reviewer(args, *, parent=None, inherited=False):
    """Use the bound plan, with all rule overrides and inherited settings applied."""
    from .review import ConfirmationRequired, preview, render

    def review(seed, request, provenance, plan):
        data = args.analysis_preview = preview(
            seed, request, provenance, plan, parent=parent, inherited=inherited,
        )
        preview_only = getattr(args, "check_only", False) or args.command == "plan"
        if not (args.json and preview_only) and not (
            args.command == "reuse" and preview_only
        ):
            print("\n".join(render(data)), file=sys.stderr if args.json else sys.stdout, flush=True)
        token = data.get("confirmation_token")
        if token and (preview_only or token != getattr(args, "confirm_plan", None)):
            if not args.json and not (args.command == "reuse" and preview_only):
                print(f"请核对以上清单，确认后使用 --confirm-plan {token} 执行。", flush=True)
            if not preview_only:
                raise ConfirmationRequired("分析清单尚未确认或确认码已失效")

    return review


def _pending(args, exc):
    if args.json:
        print(json.dumps({"exit_code": 2, "status": "needs_confirmation", "error": str(exc),
                          "analysis_preview": args.analysis_preview}, ensure_ascii=False, indent=2))
    else:
        print(str(exc), file=sys.stderr)
    return 2


def _notice_from_run(engine, root, args):
    """Show the original method list without editing or regenerating a saved plan."""
    from .orchestrator import _plan_from_dict
    from .persistence import open_resume_directory
    state = engine._read_state(open_resume_directory(root))
    if not state or not state.get("analysis_seed"):
        raise ValueError("原运行缺少可核对的分析种子")
    _reviewer(args, inherited=True)(
        state["analysis_seed"], AnalysisRequest.from_dict(state["request"]),
        state["provenance"], _plan_from_dict(state["plan"]),
    )


def _published_seed(result):
    info = getattr(getattr(result, "plan", None), "metadata", {}).get("analysis_seed")
    if info and result.manifest.status == "success" and result.manifest.delivery_status == "complete":
        return {**info, "file": str(result.workdir / (info["code"] + ".biosig.json"))}
    return None


def _label_options(args, report):
    if args.label_report:
        if (args.label_report.is_symlink() or
                any((p / "run_state.json").exists() for p in args.label_report.resolve().parents)):
            raise ValueError("标签报告须写入历史运行以外的新文件")
        for root in (args.out, getattr(args, "from_run", None)):
            if root and args.label_report.resolve().is_relative_to(root.resolve()):
                raise ValueError("--label-report 请指定运行目录以外的新文件")
    if args.label_report and args.label_report.exists():
        raise ValueError(f"标签报告已存在，拒绝覆盖 {args.label_report}")
    return dict(label_map=args.label_map, reference=args.label_reference,
                confirm=args.confirm_labels, report=report)


def _alignment_result(args, report):
    from .persistence import atomic_write_json
    if args.label_report:
        atomic_write_json(args.label_report, report)
    if args.json or (args.command == "reuse" and args.check_only):
        return
    print(f"标签核对 {report['status']}，记录 {report['records']} 条，规范化 {len(report['normalized'])} 项")
    for item in report["issues"]:
        print(f"{item['signal_id']} {item.get('file') or ''} {item['message']}", file=sys.stderr)
    if report["suggestions"]:
        print("建议映射（待确认）", json.dumps(report["suggestions"], ensure_ascii=False), file=sys.stderr)
    if report["status"] == "needs_mapping":
        print("核对后用 --label-map 指定已确认的映射文件。", file=sys.stderr)
    if report.get("confirmation_token"):
        print("核对记录后如确认符合设计，可追加 --confirm-labels", report["confirmation_token"], file=sys.stderr)
    for note in report["limitations"]:
        print(note)


def _alignment_failure(args, exc):
    _alignment_result(args, exc.report)
    code = 1 if exc.report["status"] == "error" else 2
    if args.json or (args.command == "reuse" and args.check_only):
        print(json.dumps({"exit_code": code, "error": str(exc), "label_alignment": exc.report},
                         ensure_ascii=False, indent=2))
    return code


def _cmd_seed(args) -> int:
    from .label_alignment import AlignmentError
    from . import seeds
    from .persistence import atomic_write_json

    store = seeds.SeedStore()
    if args.command == "seed":
        if args.action == "list":
            result = store.entries()
        elif args.action == "show":
            result = store.resolve(args.key)
        elif args.action == "import":
            seed = seeds.read_file(args.file)
            result = {**seeds.summary(seed), "file": str(store.register(seed))}
        else:
            if bool(args.from_run) == bool(args.key):
                raise ValueError("请指定一个种子码或 --from-run")
            if args.out.exists():
                raise ValueError(f"目标文件已存在: {args.out}")
            seed = (seeds.from_run(Orchestrator(), args.from_run)
                    if args.from_run else store.resolve(args.key))
            atomic_write_json(args.out, seed)
            result = {**seeds.summary(seed), "file": str(args.out)}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    try:
        seed = store.resolve(args.seed)
        report = {}
        result = seeds.reuse(Orchestrator(), seed, args.data, args.out, args.changes, args.labels,
                             external_model=args.external_model, trusted_model_paths=args.trust_model,
                             review=_reviewer(args, parent=seed), **_label_options(args, report))
        _alignment_result(args, report)
        if args.check_only:
            payload = {"analysis_seed": seeds.summary(result), "check_only": True, "exit_code": 0}
        else:
            code, problems = _strict_delivery(result)
            if result.manifest.status == "degraded":
                code = 2
            payload = {"analysis_seed": _published_seed(result), "run_id": result.manifest.run_id,
                       "delivery": result.manifest.delivery_status, "workdir": str(result.workdir),
                       "check_only": False, "exit_code": code,
                       "problems": problems + list(result.manifest.delivery_reasons)}
        payload["label_alignment"] = report
        payload["analysis_preview"] = args.analysis_preview
    except ConfirmationRequired as exc:
        _alignment_result(args, report)
        return _pending(args, exc)
    except AlignmentError as exc:
        return _alignment_failure(args, exc)
    except Exception as exc:
        if not args.json:
            raise
        payload = {"exit_code": 1, "error": str(exc)}
    if args.json or args.check_only:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_run_summary(result)
    return payload["exit_code"]


def _cmd_demo(args) -> int:
    data_dir = Path(args.data)
    manifest = data_dir / "dataset.json"
    if args.regenerate or not manifest.exists():
        dataset = generate_demo_dataset(data_dir)
        print(f"generated synthetic data: {data_dir}", file=sys.stderr if args.json else sys.stdout)
    else:
        dataset = json.loads(manifest.read_text(encoding="utf-8"))
    request_path = Path(args.request)
    request = write_demo_request(request_path, dataset)
    orchestrator = Orchestrator()
    result = orchestrator.run(request, workdir=args.out, fail_fast=args.fail_fast, _review=_reviewer(args))
    if args.json:
        print(json.dumps({"analysis_preview": args.analysis_preview, "analysis_seed": _published_seed(result),
                          "status": result.manifest.status, "workdir": str(result.workdir)}, ensure_ascii=False))
    else:
        _print_run_summary(result)
    return 0 if result.manifest.status == "success" else 1


def _cmd_extend(args) -> int:
    from .extension import extend
    from .label_alignment import AlignmentError

    try:
        report = {}
        result = extend(Orchestrator(), args.from_run, args.add, args.out, args.trust_model,
                        review=_reviewer(args, inherited=True), **_label_options(args, report))
        _alignment_result(args, report)
        if args.check_only:
            payload = {**result, "check_only": True, "exit_code": 0}
        else:
            code, problems = _strict_delivery(result)
            if result.manifest.status == "degraded":
                code = 2
            payload = {**result.plan.metadata["extension"], "analysis_seed": _published_seed(result), "check_only": False,
                       "run_id": result.manifest.run_id, "workdir": str(result.workdir),
                       "delivery": result.manifest.delivery_status, "exit_code": code,
                       "problems": problems + list(result.manifest.delivery_reasons)}
        payload["label_alignment"] = report
        payload["analysis_preview"] = args.analysis_preview
    except ConfirmationRequired as exc:
        _alignment_result(args, report)
        return _pending(args, exc)
    except AlignmentError as exc:
        return _alignment_failure(args, exc)
    except Exception as exc:
        if not args.json:
            raise
        payload = {"exit_code": 1, "error": str(exc)}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"基准 {payload['baseline_records']} 条，新增 {len(payload['added'])} 条，"
              f"合计 {payload['total_records']} 条，共 {payload['steps']} 步")
        if payload["environment_changed"]:
            print("提示：代码或依赖与基准有差异，本次只核对分析流程。")
        if args.check_only:
            print("兼容性检查通过，尚未执行计算。")
        else:
            _print_run_summary(result)
            for problem in payload["problems"]:
                print(problem, file=sys.stderr)
    return payload["exit_code"]


def _cmd_run(args) -> int:
    if args.resume and args.out:
        print("error: --resume cannot be combined with --out", file=sys.stderr)
        return 2
    request = _load_request(Path(args.request)) if args.request else None
    if args.resume:
        engine = Orchestrator()
        _notice_from_run(engine, args.resume, args)
        result = engine.resume(
            args.resume,
            request=request,
            fail_fast=args.fail_fast,
            trusted_model_paths=list(args.trust_model or []),
        )
    else:
        if request is None:
            print("error: --request is required for a new run", file=sys.stderr)
            return 2
        result = Orchestrator().run(
            request,
            workdir=args.out,
            runs_dir=args.runs_dir,
            _review=_reviewer(args),
            fail_fast=args.fail_fast,
            trusted_model_paths=list(args.trust_model or []),
        )
    problems: list[str] = []
    if args.require_complete:
        code, problems = _strict_delivery(result)
    else:
        code = 0 if result.manifest.status == "success" else 1
    if args.json:
        payload = jsonable({
            "analysis_preview": args.analysis_preview,
            "analysis_seed": _published_seed(result),
            "run_id": result.manifest.run_id,
            "status": result.manifest.status,
            "delivery_status": result.manifest.delivery_status,
            "delivery_reasons": result.manifest.delivery_reasons,
            "workdir": str(result.workdir),
            "report": result.manifest.outputs.get("report"),
            "steps": [r.to_dict() for r in result.manifest.steps],
            "notes": result.manifest.notes,
            "resumed": bool(getattr(result, "resumed", False)),
            "require_complete": bool(args.require_complete),
            "exit_code": code,
            "strict_problems": problems,
        })
        store = getattr(result, "store", None)
        if store is not None:
            payload = store.compact(payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_run_summary(result)
    if args.require_complete:
        for problem in problems:
            print(f"strict-delivery: {problem}", file=sys.stderr)
        print(
            f"strict-delivery: status={result.manifest.status} "
            f"delivery={result.manifest.delivery_status} exit={code}",
            file=sys.stderr,
        )
    return code


def _cmd_migrate_npz(args) -> int:
    if not args.trust_local_file:
        print(
            "error: refusing to read a pickled NPZ without --trust-local-file",
            file=sys.stderr,
        )
        return 2
    try:
        summary = migrate_npz(args.input, args.out)
    except NpzMigrationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_render(args) -> int:
    from .render import RenderRefused, render_run

    try:
        result = render_run(args.run, args.out)
    except RenderRefused as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result.summary, ensure_ascii=False, indent=2))
    else:
        print(f"render: {result.source} -> {result.output}")
        print(f"figures: {result.figures}")
        print(f"flow: {result.flow_header}")
        print(f"flow_sha256: {result.flow_sha256}")
    return 0


def _cmd_qc_figures(args) -> int:
    from .qc_figures import QcFiguresError, generate_qc_figures

    try:
        result = generate_qc_figures(
            args.from_run,
            args.out,
            mode=args.mode,
            signal_ids=list(args.signal_id or []),
            subjects=list(args.subject or []),
        )
    except QcFiguresError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"qc-figures: {args.from_run} -> {args.out}")
        print(f"mode: {result['mode']}")
        print(f"records: {result['selected_records']}")
        print(f"figures: {result['figure_count']} {result['counts_by_kind']}")
        print(f"index: {Path(args.out) / 'qc_figure_index.json'}")
    return 0


def _cmd_plan(args) -> int:
    request = _load_request(Path(args.request))
    from .provenance import collect_run_provenance
    from .seeds import bind
    engine = Orchestrator()
    snapshot = engine.rule_store.load_active()
    plan, dataset, _ = engine.plan_only(request, run_id=request.request_id, snapshot=snapshot, record_conflicts=False)
    seed = bind(plan, dataset, request, snapshot, request.request_id)
    provenance, _ = collect_run_provenance(request, dataset, snapshot.version, snapshot.hash)
    _reviewer(args)(seed, request, provenance, plan)
    plan.metadata["analysis_preview"] = args.analysis_preview
    if args.json:
        print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"plan: {plan.plan_id}")
        print(f"ruleset: {plan.ruleset_version} ({plan.ruleset_hash})")
        for decision in plan.identification.streams:
            print(f"- {decision.signal_id}: {decision.primary} p={decision.confidence:.3f} needs_confirmation={decision.needs_confirmation}")
        print(f"steps: {len(plan.steps)}")
        for step in plan.steps:
            print(f"  {step.step_id:46s} {step.capability:24s} {step.inputs}")
        if plan.warnings:
            print("warnings:")
            for warning in plan.warnings:
                print(f"  - {warning}")
    return 0


def _strict_delivery(result) -> tuple[int, list[str]]:
    """Map a run to strict delivery exit codes and collect verifiable problems.

    Execution failure keeps exit code 1.  Everything short of a complete,
    artifact-consistent delivery is exit code 2 so callers can distinguish
    "the analysis ran but the requested target was not delivered" from a crash.
    The on-disk manifest, results and report are re-read instead of trusting
    only the in-memory result.
    """
    manifest = result.manifest
    workdir = Path(result.workdir)
    problems: list[str] = []

    documents: dict[str, dict] = {}
    for name in ("manifest.json", "results.json"):
        path = workdir / name
        if not path.is_file():
            problems.append(f"missing {name}")
            continue
        try:
            documents[name] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"unreadable {name}: {type(exc).__name__}: {exc}")

    expected = {
        "run_id": manifest.run_id,
        "status": manifest.status,
        "delivery_status": manifest.delivery_status,
        "delivery_reasons": list(manifest.delivery_reasons),
    }
    for name, document in documents.items():
        for field, value in expected.items():
            if document.get(field) != value:
                problems.append(
                    f"{name}.{field} does not match the run result "
                    f"({document.get(field)!r} != {value!r})"
                )

    manifest_doc = documents.get("manifest.json", {})
    results_doc = documents.get("results.json", {})
    if manifest_doc and results_doc and manifest_doc.get("outputs") != results_doc.get("outputs"):
        problems.append("manifest.json and results.json disagree on outputs")

    if manifest.delivery_status not in {"complete", "partial", "incomplete"}:
        problems.append(f"unknown delivery_status: {manifest.delivery_status!r}")
    if manifest.delivery_status == "complete" and manifest.status != "success":
        problems.append(
            f"delivery is marked complete but execution status is {manifest.status!r}"
        )

    failed_steps = [step for step in manifest.steps if step.status == "failed"]
    if manifest.delivery_status == "complete" and failed_steps:
        problems.append(
            "delivery is marked complete but steps failed: "
            + ", ".join(step.capability for step in failed_steps)
        )

    report_key = str((manifest.outputs or {}).get("report") or "")
    report_md = workdir / "report.md"
    report_html = workdir / "report.html"
    if not report_key:
        if manifest.delivery_status == "complete":
            problems.append("delivery is marked complete but manifest has no report output")
    elif manifest.delivery_status == "complete":
        if not report_md.is_file():
            problems.append("delivery is marked complete but report.md is missing")
        if not report_html.is_file():
            problems.append("delivery is marked complete but report.html is missing")

    if report_md.is_file():
        text = report_md.read_text(encoding="utf-8")
        expected_row = f"| 目标交付 | {manifest.delivery_status} |"
        if expected_row not in text:
            problems.append(
                f"report.md does not state the manifest delivery status "
                f"({manifest.delivery_status})"
            )

    if manifest.status == "failed":
        return 1, problems
    if manifest.delivery_status == "complete" and not problems:
        return 0, problems
    return 2, problems


def _cmd_identify(args) -> int:
    channels = args.channels.split(",") if args.channels else None
    record = SignalRecord(
        signal_id="inspect", path=args.file, sfreq=args.sfreq, ch_names=channels, modality_hint=args.hint
    )
    signal, warnings = load_record(record)
    result = identify([signal], {signal.signal_id: args.hint})
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        decision = result.streams[0]
        print(f"{decision.signal_id}: {decision.primary} confidence={decision.confidence:.3f}")
        if decision.needs_confirmation:
            print("needs_confirmation=True: 置信度偏低，运行前需人工确认 primary modality")
        print(f"scores: {decision.scores}")
        print(f"groups: {decision.channel_groups}")
        for line in decision.evidence:
            print(f"  evidence: {line}")
        for line in decision.conflicts:
            print(f"  conflict: {line}")
        for warning in warnings:
            print(f"  warning: {warning}")
    return 0


def _cmd_catalog() -> int:
    print(json.dumps(get_registry().catalog(), ensure_ascii=False, indent=2))
    return 0


def _cmd_rules(args) -> int:
    store = RuleStore()
    registry = get_registry()
    service = RuleService(store, registry, intent_ids=intent_ids(), allow_auto_activation=False)
    if args.rules_command == "list":
        print(json.dumps(service.list(args.status), ensure_ascii=False, indent=2))
    elif args.rules_command == "show":
        rule = store.get_rule(args.id)
        print(json.dumps(rule.to_dict(), ensure_ascii=False, indent=2))
    elif args.rules_command == "propose":
        payload = _load_structured(Path(args.file))
        proposal = service.propose(payload, proposer=args.proposer, rationale=args.rationale)
        print(json.dumps(proposal.to_dict(), ensure_ascii=False, indent=2))
    elif args.rules_command == "validate":
        print(json.dumps(service.validate(args.id).to_dict(), ensure_ascii=False, indent=2))
    elif args.rules_command == "evaluate":
        print(json.dumps(service.evaluate(args.id, args.cases).to_dict(), ensure_ascii=False, indent=2))
    elif args.rules_command == "approve":
        print(json.dumps(service.approve(args.id, args.approver, args.note).to_dict(), ensure_ascii=False, indent=2))
    elif args.rules_command == "activate":
        snapshot = service.activate(
            args.id, approver=args.approver, stage=args.stage, percent=args.percent, note=args.note
        )
        print(json.dumps({"version": snapshot.version, "activation": snapshot.activation}, ensure_ascii=False, indent=2))
    elif args.rules_command == "promote":
        snapshot = service.promote(args.stage, args.approver, percent=args.percent)
        print(json.dumps({"version": snapshot.version, "activation": snapshot.activation}, ensure_ascii=False, indent=2))
    elif args.rules_command == "rollback":
        snapshot = service.rollback(args.to, args.approver, args.note)
        print(json.dumps({"version": snapshot.version, "activation": snapshot.activation}, ensure_ascii=False, indent=2))
    elif args.rules_command == "diff":
        print(json.dumps(service.diff(args.from_version, args.to_version), ensure_ascii=False, indent=2))
    elif args.rules_command == "conflicts":
        print(json.dumps(store.list_conflicts(), ensure_ascii=False, indent=2))
    elif args.rules_command == "audit":
        print(json.dumps(store.read_audit(100), ensure_ascii=False, indent=2))
    elif args.rules_command == "verify-audit":
        ok, message = store.verify_audit()
        print(json.dumps({"ok": ok, "message": message}, ensure_ascii=False))
        return 0 if ok else 1
    return 0


def _load_request(path: Path) -> AnalysisRequest:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    # The same anonymous request needs a stable identity between plan and run.
    if not payload.get("request_id"):
        payload["request_id"] = "request_" + checksum(payload).split(":")[-1][:16]
    request = AnalysisRequest.from_dict(payload)
    base = path.resolve().parent
    model = request.metadata.get("external_model_path")
    if isinstance(model, str) and model.strip():
        request.metadata["external_model_path"] = str((base / Path(model).expanduser()).resolve())
    for record in request.signals:
        candidate = Path(record.path)
        if candidate.is_absolute():
            continue
        resolved = (base / candidate).resolve()
        if not resolved.exists() and candidate.exists():
            # Also accept paths relative to the current working directory, which
            # is convenient when a request was written from the repo root.
            resolved = candidate.resolve()
        record.path = str(resolved)
    return request


def _load_structured(path: Path):
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(text)
    return json.loads(text)


def _print_run_summary(result) -> None:
    print(f"run: {result.manifest.run_id}")
    seed = _published_seed(result)
    if seed:
        print(f"分析种子：{seed['code']} · 版本 {seed['version']} · {seed['file']}")
    print(f"status: {result.manifest.status}")
    print(f"delivery: {result.manifest.delivery_status}")
    print(f"workdir: {result.workdir}")
    print(f"report: {result.manifest.outputs.get('report', '-')}")
    step_counts: dict[str, int] = {}
    for record in result.manifest.steps:
        step_counts[record.status] = step_counts.get(record.status, 0) + 1
    print(f"steps: {step_counts}")
    for record in result.manifest.steps:
        if record.status == "failed":
            print(f"  FAILED {record.step_id} ({record.capability}): {record.error}")
    if result.manifest.notes:
        print("notes:")
        for note in result.manifest.notes[-10:]:
            print(f"  - {note}")


if __name__ == "__main__":
    raise SystemExit(main())
