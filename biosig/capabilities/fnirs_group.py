"""Explicit cross-record CW-fNIRS analyses. Sampling points are never subjects."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import math
from sys import float_info
import warnings

import numpy as np
from scipy import stats

from ..contracts import Signal


class _Missing(ValueError):
    """Valid request, insufficient evidence for the method."""


_FIELDS = {
    "compare": {"field", "levels", "paired", "metric", "inference"},
    "synchrony": {"lag_s"},
    "multimodal": {"eeg_channels", "lag_s"},
    "classify": {"metric"},
    "regress": {"metric"},
}


def _number(x):
    return type(x) in (float, int) and abs(x) <= float_info.max


def _key(x):
    return (isinstance(x, str) and bool(x.strip())) or _number(x)


def validate(method, config):
    """Validate only explicit local method settings, without reading subject data."""
    cfg = config
    if method not in _FIELDS or not isinstance(cfg, dict) or set(cfg) - _FIELDS[method] - {"channels"}:
        raise ValueError("未知的 fNIRS 跨记录方法或参数")
    for k in ("channels", "eeg_channels", "levels"):
        if k not in cfg:
            continue
        v = cfg[k]
        if k == "levels":
            valid = isinstance(v, list) and len(v) == 2 and all(map(_key, v))
        else:
            valid = isinstance(v, list) and v and all(isinstance(x, str) and x.strip() for x in v)
        if not valid or len(set(str(x).strip() for x in v)) != len(v):
            raise ValueError(f"{k} 需要非空、无重复的列表，levels 必须恰有两个水平")
    for k in ("inference", "paired"):
        if k in cfg and not isinstance(cfg[k], bool):
            raise ValueError(f"{k} 必须为布尔值")
    if cfg.get("field", "group") not in ("group", "task", "condition", "visit"):
        raise ValueError("field 仅支持 group、task、condition、visit")
    if cfg.get("metric", "mean") not in ("mean", "std", "rms"):
        raise ValueError("metric 仅支持 mean、std、rms")
    if not _number(cfg.get("lag_s", 0)):
        raise ValueError("lag_s 必须为有限秒数")


def _meta(s):
    meta = s.metadata.get("request_metadata")
    if not isinstance(meta, dict) or not _key(meta.get("subject_id")):
        raise _Missing("每条记录需有明确的 subject_id，不能把采样点或记录当作独立被试。")
    return meta


def _subject(s):
    return str(_meta(s)["subject_id"]).strip()


def _channel_indices(s, names):
    if len(set(s.ch_names)) != len(s.ch_names) or not set(names).issubset(s.ch_names):
        raise _Missing("通道名重复或跨记录通道不匹配，请确认通道对应关系。")
    return s.channel_indices(names)


def _optical(signals, cfg):
    if not signals:
        raise _Missing("缺少 fNIRS 记录。")
    names = cfg.get("channels", signals[0].ch_names)
    if not names:
        raise _Missing("未选择可用 fNIRS 通道。")
    signatures = []
    rows = []
    for s in signals:
        if "channels" not in cfg and s.ch_names != names:
            raise _Missing("fNIRS 通道顺序不一致，请显式指定共用 channels。")
        idx = _channel_indices(s, names)
        opt = s.metadata.get("fnirs", {})
        table = opt.get("channels", [])
        if (s.modality != "FNIRS" or opt.get("kind") not in ("od", "hb")
                or len(table) != s.n_channels or s.units in ("", "unknown", "uV")):
            raise _Missing("跨记录分析需要已核实单位、通道表及层级的 ΔOD 或血红蛋白变化。")
        key = [(s.units, opt["kind"], opt.get("log_base"))]
        for i in idx:
            c = table[i]
            key.append((c.get("source"), c.get("detector"), c.get("wavelength_nm"),
                        c.get("chromophore"), c.get("short"), c.get("reference", opt.get("reference"))))
        signatures.append(key)
        rows.append(s.data[idx])
    if any(key != signatures[0] for key in signatures):
        raise _Missing("fNIRS 层级、单位、参考、波长、组分或源探对应不一致。")
    return names, rows


def _features(signals, cfg, metric):
    names, rows = _optical(signals, cfg)
    result = []
    for recording in rows:
        features = []
        for row in recording:
            x = row[np.isfinite(row)]
            if x.size < 2:
                raise _Missing("所选通道缺少有效数据，不能按被试提取可比特征。")
            value = np.mean(x) if metric == "mean" else np.std(x) if metric == "std" else np.sqrt(np.mean(x*x))
            if not np.isfinite(value):
                raise _Missing("通道特征非有限，请检查数据量纲。")
            features.append(float(value))
        result.append(features)
    return names, np.asarray(result)


def _test(a, b, paired):
    """Two-sided paired/Welch test, pointwise CI on the raw difference."""
    na, nb = len(a), len(b)
    if min(na, nb) < 2:
        return None
    diff = float(np.mean(a) - np.mean(b))
    if paired:
        sd = float(np.std(a - b, ddof=1))
        se = sd / math.sqrt(na)
        df = na - 1
    else:
        va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
        sd = math.sqrt(((na-1)*va + (nb-1)*vb) / (na+nb-2))
        u, v = va/na, vb/nb
        se = math.sqrt(u + v)
        if se == 0:
            return None
        df = 1 / ((u/(u+v))**2/(na-1) + (v/(u+v))**2/(nb-1))
    if not (math.isfinite(se) and se > 0 and sd > 0):
        return None
    t = diff/se
    width = float(stats.t.ppf(.975, df)) * se
    return [t, df, diff/sd, diff-width, diff+width, float(2*stats.t.sf(abs(t), df))]


def _compare(signals, cfg, out):
    field = cfg.get("field", "group")
    metric = cfg.get("metric", "mean")
    paired = cfg.get("paired", field != "group")
    by_level = defaultdict(list)
    for s in signals:
        level = _meta(s).get(field)
        if not _key(level):
            raise _Missing(f"比较需为每条记录提供 {field} 标签。")
        by_level[str(level).strip()].append(s)
    levels = [str(x).strip() for x in cfg.get("levels", sorted(by_level))]
    if len(levels) != 2 or not set(levels).issubset(by_level):
        raise _Missing("比较需要两个实际存在的水平，多于两个水平时请用 levels 指定对比。")
    first, second = levels
    chosen = by_level[first] + by_level[second]
    names, features = _features(chosen, cfg, metric)
    cells = {level: defaultdict(list) for level in levels}
    for s, row in zip(chosen, features):
        cells[str(_meta(s)[field]).strip()][_subject(s)].append(row)
    left, right = cells[first], cells[second]
    if paired and left.keys() != right.keys():
        raise _Missing("配对比较缺少同一被试的另一水平，请核实 subject_id 和配对完整性。")
    if not paired and left.keys() & right.keys():
        raise _Missing("独立组中有重复被试，不能按独立样本检验。")
    a, b = [np.array([np.mean(cell[k], axis=0) for k in sorted(cell)]) for cell in (left, right)]
    desc, tests = [], []
    for name, x, y in zip(names, a.T, b.T):
        desc.append([name, len(x), len(y), float(x.mean()), float(y.mean()), float(x.mean()-y.mean())])
        if cfg.get("inference", False):
            test = _test(x, y, paired)
            if test is None:
                out["unmet"].append(f"{name} 独立被试数不足或标准误为零，未完成推断。")
            else:
                tests.append([name, *test])
    out["tables"].append({
        "title": f"{field} · {'被试内配对' if paired else '独立组'} · {metric} ({chosen[0].units})",
        "columns": ["通道", f"{first} 人数", f"{second} 人数", first, second, f"{first} − {second}"],
        "rows": desc,
    })
    out["warnings"].append("以全程有效样本提取记录特征，同一被试同水平的重复记录等权平均。差异受参考和处理史影响。")
    if tests:
        q = stats.false_discovery_control([r[-1] for r in tests], method="bh")
        for row, value in zip(tests, q):
            row.append(float(value))
        out["tables"].append({
            "title": f"{'配对' if paired else 'Welch'}双侧 t 检验 · 差值 95% 逐通道区间 · BH 校正",
            "columns": ["通道", "t", "自由度", "Cohen dz" if paired else "Cohen d",
                        "差值下限", "差值上限", "p", "q"],
            "rows": tests,
        })


def _bin(signal, rows, start, width, count, power=False):
    # Every sample belongs to at most one bin. Gaps invalidate the entire bin.
    edges = np.ceil((start + np.arange(count + 1) * width) * signal.sfreq - 1e-8).astype(int)
    edges = np.clip(edges, 0, signal.n_samples)
    n = np.diff(edges)
    x = np.asarray(rows, float)
    ok = np.isfinite(x)
    x = np.where(ok, x, 0.)

    def totals(arr):
        cumulative = np.cumsum(arr, axis=1, dtype=float)
        return np.diff(np.pad(cumulative, ((0, 0), (1, 0)))[:, edges], axis=1)

    values = totals(x*x if power else x)/np.maximum(1, n)
    values[(totals(ok) != n) | (n == 0)] = np.nan
    return np.sqrt(np.maximum(values, 0.)) if power else values


def _pair(pair, multi, cfg, ordinal, out):
    if len(pair) != 2:
        raise _Missing("每个 pair_id 必须恰有两条记录。")
    if multi:
        if {s.modality for s in pair} != {"EEG", "FNIRS"} or _subject(pair[0]) != _subject(pair[1]):
            raise _Missing("联合分析要求同一被试的一条 EEG 和一条 fNIRS。")
        pair = sorted(pair, key=lambda s: s.modality)
    elif _subject(pair[0]) == _subject(pair[1]):
        raise _Missing("双人同步要求两个不同的 subject_id。")
    a, b = pair
    if multi:
        eeg_names = cfg.get("eeg_channels", a.ch_names)
        if not eeg_names or a.units in ("", "unknown"):
            raise _Missing("缺少 EEG 通道或单位。")
        x = a.data[_channel_indices(a, eeg_names)]
        optical_names, (y,) = _optical([b], cfg)
        pairs = [(i, j, left, right) for i, left in enumerate(eeg_names)
                 for j, right in enumerate(optical_names)]
    else:
        names, (x, y) = _optical(pair, cfg)
        pairs = [(i, i, name, name) for i, name in enumerate(names)]
    u, v = [_meta(s)["alignment"] for s in pair]
    if u["clock_id"] != v["clock_id"]:
        raise _Missing("两条记录没有共同的同步时钟。")
    # Positive lag compares A(t) with B(t+lag). Work relative to avoid loss at epoch times.
    delta = v["start_s"] - u["start_s"] - cfg.get("lag_s", 0)
    start, stop = max(0., delta), min(a.duration_s, b.duration_s+delta)
    width = max(1., 1/a.sfreq, 1/b.sfreq)
    count = math.floor((stop-start)/width + 1e-8)
    if count < 10:
        raise _Missing("共同时间段不足 10 个完整时间窗。")
    left = _bin(a, x, start, width, count, power=multi)
    right = _bin(b, y, start-delta, width, count)
    rows = []
    for i, j, n1, n2 in pairs:
        valid = np.isfinite(left[i]) & np.isfinite(right[j])
        p, q = left[i, valid], right[j, valid]
        if len(p) < 10 or np.ptp(p) == 0 or np.ptp(q) == 0:
            out["unmet"].append(f"第 {ordinal} 对 {n1} / {n2} 缺少至少 10 个有效窗或信号恒定。")
            continue
        value = float(np.corrcoef(p, q)[0, 1])
        if not np.isfinite(value):
            out["unmet"].append(f"第 {ordinal} 对 {n1} / {n2} 相关不可估。")
            continue
        rows.append([ordinal, n1, n2, width, len(p), cfg.get("lag_s", 0), value])
    return rows


def _sync(signals, multi, cfg, out):
    grouped = defaultdict(list)
    for s in signals:
        align = _meta(s).get("alignment")
        if (not isinstance(align, dict) or not _key(align.get("pair_id"))
                or not _key(align.get("clock_id")) or not _number(align.get("start_s"))):
            raise _Missing("请提供 alignment 的 pair_id、共同 clock_id 和首样本时间 start_s（秒）。")
        grouped[align["pair_id"]].append(s)
    rows = []
    for i, pair in enumerate(grouped.values(), 1):
        try:
            rows.extend(_pair(pair, multi, cfg, i, out))
        except _Missing as exc:
            out["unmet"].append(f"第 {i} 对：{exc}")
    if rows:
        out["tables"].append({
            "title": "EEG 窗内 RMS 与 fNIRS 均值" if multi else "双人同名 fNIRS 通道窗均值",
            "columns": ["配对序号", "通道 A", "通道 B", "窗长 (s)", "有效窗数", "滞后 (s)", "Pearson r"],
            "rows": rows,
        })
    out["warnings"].append("只在声明的共同时间轴上计算描述相关。共同刺激、运动及系统性生理变化亦可造成相关，不作因果推断。")


def _predict(signals, classify, cfg, out):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, r2_score
    from sklearn.model_selection import LeaveOneOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    metric = cfg.get("metric", "std")
    names, features = _features(signals, cfg, metric)
    labels, records, owners = {}, defaultdict(list), {}
    for s, row in zip(signals, features):
        subject = _subject(s)
        label = _meta(s).get("label")
        if not (_key(label) if classify else _number(label)):
            raise _Missing("分类需要每人一个类别，回归需要每人一个有限数值 label。")
        target = str(label).strip() if classify else float(label)
        if subject in labels and labels[subject] != target:
            raise _Missing("同一被试有多个不同标签，无法按独立被试验证。")
        labels[subject] = target
        # Guard against a repeated trial assigned a second participant ID.
        selected = np.ascontiguousarray(s.data[s.channel_indices(names)], dtype="<f8")
        selected[~np.isfinite(selected)] = np.nan
        content = sha256(selected.tobytes()).digest()
        if owners.setdefault(content, subject) != subject:
            raise _Missing("不同被试存在相同输入，疑似重复试次，停止预测。")
        records[subject].append(row)
    x = np.array([np.mean(rows, axis=0) for rows in records.values()])
    y = np.array([labels[k] for k in records])
    classes, counts = np.unique(y, return_counts=True)
    if len(y) < 4 or len(classes) < 2 or (classify and min(counts) < 2):
        raise _Missing("至少需要 4 名独立被试，分类须每类至少 2 人，目标须有变异。")
    preds, baseline = [], []
    for train, test in LeaveOneOut().split(x):
        if not np.any(np.ptp(x[train], axis=0)) or (not classify and np.ptp(y[train]) == 0):
            raise _Missing("部分训练折的全部特征或目标恒定，无法验证预测。")
        estimator = LogisticRegression(class_weight="balanced", max_iter=1000) if classify else Ridge(alpha=1.)
        model = make_pipeline(StandardScaler(), estimator)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(x[train], y[train])
            except ConvergenceWarning as exc:
                raise _Missing("逻辑回归未收敛，不报告预测得分。") from exc
        preds.append(model.predict(x[test])[0])
        if not classify:
            baseline.append(y[train].mean())
    columns = ["被试数", "记录数", "特征数", "留一折数"]
    values = [len(y), len(signals), len(names), len(preds)]
    if classify:
        columns += ["类别数", "准确率", "平衡准确率", "宏 F1"]
        values += [len(classes), float(accuracy_score(y, preds)), float(balanced_accuracy_score(y, preds)),
                   float(f1_score(y, preds, average="macro", zero_division=0))]
    else:
        columns += ["MAE", "RMSE", "R²", "训练均值基线 MAE"]
        values += [float(np.mean(abs(y-preds))), float(np.sqrt(np.mean((y-preds)**2))),
                   float(r2_score(y, preds)), float(np.mean(abs(y-baseline)))]
    out["tables"].append({
        "title": f"{'类别加权逻辑回归' if classify else '岭回归'} · {metric} · 按被试留一验证",
        "columns": columns, "rows": [values],
    })
    out["warnings"].append("同人多条记录先按通道等权平均特征，每折仅在训练被试上拟合标准化和模型。分数仅供内部验证。")


def analyze(signals: list[Signal], method: str, config: dict) -> dict:
    """Execute exactly one cross-record method, returning only aggregate evidence."""
    validate(method, config)
    result = {"tables": [], "warnings": [], "unmet": [], "plots": []}
    try:
        if not signals:
            raise _Missing("跨记录分析缺少输入信号。")
        if method == "compare":
            _compare(signals, config, result)
        elif method in {"synchrony", "multimodal"}:
            _sync(signals, method == "multimodal", config, result)
        else:
            _predict(signals, method == "classify", config, result)
    except _Missing as exc:
        result["unmet"].append(str(exc))
    return result
