"""Read a frozen BioSignal run without executing code or restoring models."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path, PureWindowsPath
import stat

import numpy as np


_IDENTITY = (
    "request_sha256", "plan_sha256", "rules", "activation", "evaluated_at",
    "routing_id", "execution", "config", "step_ids", "run_id", "provenance_sha256", "files",
)


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def checksum(value) -> str:
    # biosig.contracts.checksum uses default JSON separators on already-JSON values.
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("历史 JSON 对象包含重复键")
        result[key] = value
    return result


def _json(data):
    value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError("历史记录必须为 JSON 对象")
    return value


def _linked(path):
    info = path.lstat()
    return (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


class Run:
    """Check frozen files against a local, trusted run-state v1 inventory."""

    def __init__(self, path):
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError("run 须为历史运行目录")
        root = Path(path).absolute()
        if not root.is_dir() or any(_linked(part) for part in (*root.parents, root)):
            raise ValueError("历史目录不存在或包含链接")
        self.root = root.resolve(strict=True)
        raw = self.file("run_state.json").read_bytes()
        self.state_sha256 = digest(raw)
        state = self.state = _json(raw)
        if state["schema_version"] != "biosig.run-state/1" or state["phase"] != "complete":
            raise ValueError("只支持完整的 BioSignal run-state/1 运行")
        keys = _IDENTITY + (("analysis_seed", "seed_bound") if "analysis_seed" in state else ())
        if checksum({key: state[key] for key in keys}) != state["reproduction_sha256"]:
            raise ValueError("运行设置或文件清单未通过复现摘要校验")
        self.inventory = state["files"]
        if not {"report.md", "report.html"} <= self.inventory.keys():
            raise ValueError("历史运行交付文件不完整")
        for name, expected in self.inventory.items():
            # Hash-only verification for unrelated files, including any archived models.
            with self.file(name).open("rb") as stream:
                if "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("历史清单文件摘要不一致")
        self.manifest = self._document("manifest")
        self.results = self._document("results")
        if (self.manifest["plan"] != state["plan"]
                or self.results["plan_id"] != state["plan"]["plan_id"]
                or self.manifest["request"] != state["request"]):
            raise ValueError("历史计划或请求与运行记录不一致")
        for key in ("plan", "request", "provenance"):
            value = dict(state[key])
            if key == "plan":
                value.pop("created_at", None)
            if (checksum(value) != state[key + "_sha256"]
                    and checksum(self._expand(value)) != state[key + "_sha256"]):
                raise ValueError("历史计划、输入或来源摘要异常")
        self._steps()

    def file(self, name):
        if (not isinstance(name, str) or PureWindowsPath(name).anchor or "\\" in name
                or ":" in name or any(part in {"", ".", ".."} for part in name.split("/"))):
            raise ValueError("历史文件路径无效")
        path = self.root
        for part in name.split("/"):
            path = path / part
            if _linked(path):
                raise ValueError("不允许读取链接文件或目录")
        if not path.is_file() or not path.resolve(strict=True).is_relative_to(self.root):
            raise ValueError("历史文件缺失或不在运行目录内")
        return path

    def _document(self, name):
        data = self._read(name + ".json", self.state[name + "_sha256"])
        doc = _json(data)
        if ((doc["run_id"], doc["status"], doc["delivery_status"])
                != (self.state["run_id"], "success", "complete")
                or doc["provenance_sha256"] != self.state["provenance_sha256"]
                or doc["provenance"] != self.state["provenance"]):
            raise ValueError("只接受同一次成功且完整交付的历史分析")
        return doc

    def _read(self, name, expected, size=None):
        if self.inventory.get(name) != expected:
            raise ValueError("文件未绑定到运行清单")
        data = self.file(name).read_bytes()
        if digest(data) != expected or (size is not None and len(data) != size):
            raise ValueError("历史文件摘要或大小不匹配")
        return data

    def _expand(self, value):
        if isinstance(value, dict):
            if value.get("__array_ref__") is True and value.get("original_type") == "list":
                return self.array(value).tolist()
            return {key: self._expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._expand(item) for item in value]
        return value

    def array(self, ref) -> np.ndarray:
        """Decode numeric and Unicode arrays only, from the exact bytes checked."""
        dtype = np.dtype(ref["dtype"])
        shape = ref["shape"]
        if (dtype.kind not in "biufU" or dtype.hasobject or not isinstance(shape, list)
                or any(type(dim) is not int or dim < 0 for dim in shape)):
            raise ValueError("历史数组类型或维度无效")
        if ref.get("__array_ref__") is True:
            name = ref["path"]
            if name != "blobs/" + ref["sha256"].removeprefix("sha256:") + ".npy":
                raise ValueError("数组路径与内容摘要不符")
            data = self._read(name, ref["sha256"], ref["bytes"])
            if not data.startswith(b"\x93NUMPY"):
                raise ValueError("历史数组必须为 NPY 文件")
            arr = np.load(BytesIO(data), allow_pickle=False)
        elif ref.get("__inline_array__") is True:
            arr = np.asarray(ref["data"], dtype=dtype).reshape(tuple(shape))
        else:
            raise ValueError("仅支持历史检查点中的安全数组")
        if arr.dtype.str != dtype.str or list(arr.shape) != shape:
            raise ValueError("历史数组的形状或类型与记录不一致")
        return arr

    def _steps(self):
        self.origins = {}
        self.steps = {}
        plan = self.state["plan"]["steps"]
        ids = [step["step_id"] for step in plan]
        if (not ids or len(set(ids)) != len(ids) or self.state["step_ids"] != ids
                or self.state["steps"].keys() != set(ids)):
            raise ValueError("历史步骤清单不一致")
        for step, record, result in zip(plan, self.manifest["steps"], self.results["steps"], strict=True):
            key = step["step_id"]
            saved = self.state["steps"][key]
            if any(row["step_id"] != key or row["capability"] != step["capability"]
                   or row["status"] != "success" or row["metrics"] != record["metrics"]
                   for row in (saved, record, result)) or record["outputs"].keys() != saved["outputs"].keys():
                raise ValueError("历史步骤状态、指标或端口不一致")
            origins = set()
            for ref in step["inputs"].values():
                if ref.startswith("source:"):
                    origins.add(ref[7:])
                else:
                    parent, _, port = ref.partition(".")
                    if port not in self.steps[parent]["outputs"]:
                        raise ValueError("历史步骤的上游输出不存在")
                    origins.update(self.origins[parent])
            self.steps[key] = record
            self.origins[key] = origins

    def output(self, step, port):
        if step not in self.steps or port not in self.steps[step]["outputs"]:
            raise ValueError("该历史步骤或输出端口不存在")
        key = f"{step}.{port}"
        artifact = self.manifest["artifacts"][key]
        name = artifact["path"]
        if not name.startswith("artifacts/"):
            raise ValueError("历史结果路径不合法")
        sidecar = _json(self._read(name, self.inventory[name]))
        if (artifact["step_id"] != step or artifact["port"] != port or artifact["artifact_id"] != key
                or artifact["summary"] != self.results["artifacts"][key]
                or any(artifact[k] != sidecar[k] for k in ("step_id", "artifact_id", "port", "kind"))):
            raise ValueError("历史结果端口与运行清单不一致")
        info = self.state["checkpoints"][step]
        if info["step_id"] != step or not info["path"].startswith("checkpoints/"):
            raise ValueError("历史检查点未正确绑定到所选步骤")
        checkpoint = _json(self._read(info["path"], info["sha256"], info["bytes"]))
        if (checkpoint["schema_version"] != "biosig.checkpoint/1" or checkpoint["step_id"] != step
                or checkpoint["outputs"].keys() != self.steps[step]["outputs"].keys()):
            raise ValueError("历史检查点步骤或端口不符")
        value = checkpoint["outputs"][port]
        if not isinstance(value, dict) or artifact["kind"] != value.get("__dataclass__", "dict"):
            raise ValueError("所选结果不支持安全表格提取")
        return value, artifact["summary"]
