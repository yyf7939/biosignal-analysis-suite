"""Verify a locally trusted, fully delivered run without resuming or replaying it."""
from __future__ import annotations

import json
from pathlib import Path

from ..contracts import checksum
from ..persistence import BlobStore, PersistenceError, STATE_SCHEMA_VERSION, open_resume_directory
from ..reproduction import ReproductionError, _check_reference, _expand_lists


def _read(root: Path, name: str) -> dict:
    path = root / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
        raise ValueError(f"历史记录缺失或路径异常 {name}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"历史记录格式不正确 {name}")
    return doc


def _verify_steps(state: dict, manifest: dict, results: dict) -> None:
    plan = state["plan"]
    ids = [s["step_id"] for s in plan["steps"]]
    if (not ids or len(set(ids)) != len(ids) or ids != state["step_ids"]
            or ids != [r["step_id"] for r in manifest["steps"]]
            or ids != [r["step_id"] for r in results["steps"]]
            or set(ids) != state["steps"].keys()):
        raise ValueError("历史运行的步骤编号、顺序或数量不一致")
    for step, record, result in zip(plan["steps"], manifest["steps"], results["steps"]):
        key = step["step_id"]
        if (not isinstance(key, str) or not key or "." in key or key.startswith("source:")
                or not isinstance(step.get("params"), dict) or not isinstance(step["inputs"], dict)):
            raise ValueError("执行计划的步骤格式异常")
        if any(row["status"] != "success" or row["capability"] != step["capability"]
               for row in (state["steps"][key], record, result)):
            raise ValueError(f"步骤 {key} 未成功执行或记录不一致")
        if (record["outputs"].keys() != state["steps"][key]["outputs"].keys()
                or record["metrics"] != result["metrics"] or record["metrics"] != state["steps"][key]["metrics"]):
            raise ValueError(f"步骤 {key} 的输出或执行指标不一致")
        for port in record["outputs"]:
            ref = f"{key}.{port}"
            artifact = manifest["artifacts"].get(ref)
            if (not artifact or artifact["step_id"] != key or artifact["port"] != port
                    or ref not in results["artifacts"] or artifact["path"] not in state["files"]
                    or artifact["summary"] != results["artifacts"][ref]):
                raise ValueError(f"步骤输出缺失或与历史记录不一致 {ref}")


def load_run(root: Path) -> dict:
    """Read JSON and verified numeric lists only. Source matching is a separate step."""
    try:
        root = open_resume_directory(root)
        state = _read(root, "run_state.json")
        if state.get("schema_version") != STATE_SCHEMA_VERSION:
            raise ValueError("不支持该历史运行记录版本")
        if state.get("phase") != "complete":
            raise ValueError("只允许从已成功完成并完整交付的历史运行导出")
        manifest = _read(root, "manifest.json")
        results = _read(root, "results.json")
        for name, doc in (("manifest", manifest), ("results", results)):
            if (doc.get("status"), doc.get("delivery_status")) != ("success", "complete"):
                raise ValueError("运行失败、降级或未完整交付，不能导出")
            if state.get(name + "_sha256") != state["files"].get(name + ".json"):
                raise ValueError(f"历史 {name}.json 摘要不一致")
        # The historical source tree may be supplied separately. Keep all the
        # built-in inventory, provenance, version and delivery checks in place.
        if (root / "blobs").is_symlink():
            raise ValueError("不允许链接到其他目录的历史数组")
        _check_reference(root, state, require_same_execution=False)
        if not state["execution"]["package_sha256"]:
            raise ValueError("缺少历史算法版本摘要")
        if (manifest["plan"] != state["plan"] or results["plan_id"] != state["plan"]["plan_id"]
                or state["request"]["seed"] != state["provenance"]["random_seed"]
                or manifest["provenance"] != state["provenance"]
                or results["provenance"] != state["provenance"]
                or manifest["provenance_sha256"] != state["provenance_sha256"]
                or results["provenance_sha256"] != state["provenance_sha256"]):
            raise ValueError("历史运行的计划或来源记录不一致")
        _verify_steps(state, manifest, results)
        # A large configuration (e.g. an optical sensitivity matrix) can be
        # stored as a verified list reference. Never create a missing blob dir.
        if (root / "blobs").is_dir():
            state["plan"] = _expand_lists(state["plan"], BlobStore(root))
        if checksum({k: v for k, v in state["plan"].items() if k != "created_at"}) != state["plan_sha256"]:
            raise ValueError("展开参数后执行计划与原运行不一致")
        state["manifest"] = manifest
        return state
    except (OSError, KeyError, TypeError, AttributeError, ReproductionError, PersistenceError) as exc:
        raise ValueError(f"无法核验历史运行，请检查记录完整性。{exc}") from exc
