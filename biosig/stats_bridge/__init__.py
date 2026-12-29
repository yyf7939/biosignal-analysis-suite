"""Lazy bridge to the independently installed statistics package."""


def feature_source(alias, features, *, identifiers=None, units=None):
    """Take a JSON snapshot of an in-memory FeatureSet, without inferring subjects."""
    import numpy as np
    from ..contracts import FeatureSet

    if not isinstance(features, FeatureSet) or not isinstance(alias, str) or not alias.strip():
        raise ValueError("请指定来源别名和当前流程的 FeatureSet")
    names, x = features.feature_names, features.X
    if not len(x) or not names or len(names) != len(set(names)) or np.isinf(x).any():
        raise ValueError("当前特征为空、列名重复或含无穷值")
    cols = {key: x[:, i] for i, key in enumerate(names)}
    fields = [("sample_id", features.sample_ids if len(features.sample_ids) else None), ("label", features.y),
              ("sample_group", features.groups), *list((identifiers or {}).items())]
    for key, values in fields:
        if values is None:
            continue
        if key in cols or np.shape(values) != (len(x),):
            raise ValueError(f"当前特征列 {key} 重复或与行数不一致")
        cols[key] = list(values)
    def scalar(value):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and np.isnan(value):
            return None
        return value
    return {"alias": alias, "records": [
        {k: scalar(v[i]) for k, v in cols.items()} for i in range(len(x))
    ], "units": dict(units or {})}


def dispatch(argv):
    try:
        from bsstats.cli import main
    except ModuleNotFoundError as exc:
        if exc.name != "bsstats":
            raise
        raise ValueError("统计引擎尚未安装，请先安装工程中的 packages/bsstats 独立包") from exc
    from .history import read_history
    return main(argv, history_reader=read_history, prog="biosig stats")
