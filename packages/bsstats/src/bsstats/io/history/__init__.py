"""Read-only BioSignal history for the independently installable statistics package."""
from __future__ import annotations

import pandas as pd

from ._run import Run, checksum
from ._views import extract


def read_history(spec: dict) -> pd.DataFrame:
    """Read one frozen output, optionally selecting its channel or optical table.

    Required source fields are alias, run and step. A port defaults to features.
    Views are features, slopes, bands (spectral port) and table (summary or
    result port). table_index is zero-based. Repeated sources need unique aliases.
    Identifiers are supplied only when present in the original data.
    """
    if not isinstance(spec, dict):
        raise ValueError("历史来源须为对象")
    step, port = spec.get("step"), spec.get("port", "features")
    default = {"features": "features", "spectral": "bands", "result": "table", "summary": "table"}
    if not all(isinstance(key, str) and key.strip() for key in (spec.get("alias"), step, port)):
        raise ValueError("请为历史来源给出 alias、step 和有效的 port")
    view = spec.get("view", default.get(port))
    if view != "table" and "table_index" in spec:
        raise ValueError("table_index 仅适用于历史光学表格")
    try:
        run = Run(spec["run"])
        frame = extract(run, step, port, view, spec)
        frame.attrs["provenance"] = {
            "schema": run.state["schema_version"],
            "state_sha256": run.state_sha256,
            "run_sha256": run.state["reproduction_sha256"],
            "plan_sha256": run.state["plan_sha256"],
            "checkpoint_sha256": run.state["checkpoints"][step]["sha256"],
            "selection_sha256": checksum([step, port, view, spec.get("channel"), spec.get("table_index")]),
            "capability": run.steps[step]["capability"],
            "port": port,
            "view": view,
        }
        return frame
    except (KeyError, TypeError, OSError, AttributeError, IndexError, OverflowError, EOFError) as exc:
        raise ValueError("无法读取历史数据，请检查记录完整性、检查点、输出端口及视图") from exc


def available_sources(path):
    """List candidate numeric ports without loading any array or model."""
    try:
        run = Run(path)
        items = []
        for step, record in run.steps.items():
            capability = record["capability"]
            for port in record["outputs"]:
                kind = run.manifest["artifacts"][f"{step}.{port}"]["kind"]
                if kind == "FeatureSet":
                    views = ["features"]
                    if capability == "feature.emg_fatigue":
                        views.append("slopes")
                elif kind == "SpectralResult":
                    views = ["bands"]
                elif ((capability == "feature.fnirs_basic" and port == "summary")
                      or (capability.startswith("fnirs.") and port == "result")):
                    views = ["table"]
                else:
                    continue
                items.append({"step": step, "port": port, "capability": capability, "views": views})
        return {"run_sha256": run.state["reproduction_sha256"], "candidates": items,
                "notice": "这里只列候选端口。请用 inspect --request 核验选中表格与数组"}
    except (LookupError, TypeError, AttributeError) as exc:
        raise ValueError("历史记录结构不完整，无法列出端口") from exc


__all__ = ["read_history", "available_sources"]
