"""Explicit region, lateralization, rigid registration, channel map and linear inverse."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..fnirs_options import FIELDS, SPACE
from .fnirs_task import event_window, trial_starts, validate as validate_task


def _matrix(x, name, width=None):
    try:
        data = np.asarray(x)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} 需要矩形数值数组") from exc
    if (data.ndim != 2 or not data.size or data.dtype.kind not in "iuf" or not np.isfinite(data).all()
            or (width and data.shape[1] != width)):
        raise ValueError(f"{name} 需要有限数值矩阵" + (f"，每行 {width} 个数" if width else ""))
    return data.astype(float)


def validate(method, cfg):
    if method not in SPACE or not isinstance(cfg, dict) or set(cfg) - {"channels", *FIELDS[method].split()}:
        raise ValueError("空间方法配置无效")
    for key in ("condition", "frame", "left", "right"):
        if key in cfg and (not isinstance(cfg[key], str) or not cfg[key].strip()):
            raise ValueError(f"{key} 应为非空字符串")
    if method in ("roi", "laterality"):
        regions = cfg.get("regions", {})
        if not isinstance(regions, dict):
            raise ValueError("regions 应为区域名到通道列表的映射")
        for name, rows in regions.items():
            if (not isinstance(name, str) or not name.strip() or not isinstance(rows, list) or not rows
                    or not all(isinstance(k, str) and k.strip() for k in rows) or len(set(rows)) != len(rows)):
                raise ValueError("区域通道须为不重复的非空名称列表")
    if method == "activation":
        validate_task("block", {k: v for k, v in cfg.items() if k in ("baseline", "response")})
    for key in ("landmarks", "target_mm", "voxels_mm", "sensitivity"):
        if key in cfg:
            _matrix(cfg[key], key, None if key == "sensitivity" else 3)
    if "regularization" in cfg:
        reg = cfg["regularization"]
        if type(reg) not in (float, int) or not np.isfinite(reg) or reg <= 0:
            raise ValueError("regularization 必须为有限正数")


def _regions(sig, method, cfg, info, data, out):
    regions = cfg.get("regions", {})
    if not regions:
        out["unmet"].append("缺少明确的 ROI 通道映射 regions。")
        return
    rows, series, types = [], {}, {}
    for name, channels in regions.items():
        if not set(channels) <= data.keys():
            out["unmet"].append(f"{name} 的通道缺失或未选中。")
            continue
        refs = [info[ch].get("reference", sig.metadata["fnirs"].get("reference")) for ch in channels]
        if any(r != refs[0] for r in refs):
            out["unmet"].append(f"{name} 所选通道的参考不一致。")
            continue
        keys = {_key(info[ch]) for ch in channels}
        if len(keys) != 1 or (len(channels) > 1 and next(iter(keys))[0] is None):
            out["unmet"].append(f"{name} 不能混合不同波长、组分或长短通道。")
            continue
        values = np.mean([data[ch] for ch in channels], axis=0)
        good = values[np.isfinite(values)]
        if not good.size:
            out["unmet"].append(f"{name} 缺少同步有效点。")
            continue
        series[name], types[name] = values, keys.pop()
        rows.append([name, channels, good.size, good.mean(), good.std()])
    if method == "roi":
        if rows:
            out["tables"].append(dict(title="ROI 同步有效样本", columns=[
                "区域", "通道", "有效点数", f"均值 ({sig.units})", f"标准差 ({sig.units})"], rows=rows))
            out["plots"].append(dict(title="区域均值时间序列", x=(np.arange(sig.n_samples)/sig.sfreq).tolist(),
                                     series={k:v.tolist() for k,v in series.items()}, xlabel="时间 (s)", ylabel=sig.units))
        return
    left, right = cfg.get("left"), cfg.get("right")
    if (left not in series or right not in series or types[left] != types[right] or types[left][0] is None
            or info[regions[left][0]].get("reference", sig.metadata["fnirs"].get("reference"))
            != info[regions[right][0]].get("reference", sig.metadata["fnirs"].get("reference"))
            or set(regions[left]) & set(regions[right])):
        out["unmet"].append("侧化需要两个明确、同类型且通道不重叠的 left / right 区域。")
        return
    a, b = series[left], series[right]
    good = np.isfinite(a) & np.isfinite(b)
    if not good.any():
        out["unmet"].append("左右区域没有同步有效点。")
        return
    l, r = (np.sqrt(np.mean(x[good] ** 2)) for x in (a, b))
    if l + r == 0:
        out["unmet"].append("左右 RMS 之和为零，侧化指数未定义。")
        return
    out["tables"].append(dict(title="全程 RMS 侧化（受信号参考影响）",
        columns=["左区", "右区", "左 RMS", "右 RMS", "(L−R)/(L+R)"], rows=[[left, right, l, r, (l-r)/(l+r)]]))


def _key(row):
    return (row.get("chromophore") or row.get("wavelength_nm"), row.get("short"))


def _registration(cfg, info, out):
    if not {"landmarks", "target_mm", "frame"} <= cfg.keys():
        out["unmet"].append("空间配准需要一一对应的三维标志点、目标坐标和坐标系名称。")
        return
    src, dst = (np.asarray(cfg[k], float) for k in ("landmarks", "target_mm"))
    x, y = src - src.mean(axis=0), dst - dst.mean(axis=0)
    if x.shape != y.shape or min(np.linalg.matrix_rank(z) for z in (x, y, y.T @ x)) < 2:
        out["unmet"].append("至少需要三对非共线且可配准的标志点。")
        return
    rot, error = Rotation.align_vectors(y, x)
    offset = dst.mean(axis=0) - rot.apply(src.mean(axis=0))
    rows = []
    for name, row in info.items():
        if (np.shape(row.get("position_mm")) != (3,)
                or not np.isfinite(row["position_mm"]).all()):
            out["unmet"].append(f"{name} 缺少三维位置。")
        else:
            rows.append([name, *(rot.apply(row["position_mm"]) + offset)])
    if rows:
        frame = cfg["frame"]
        out["transform"] = dict(frame=frame, rotation=rot.as_matrix().tolist(), translation_mm=offset.tolist())
        out["tables"].append(dict(title=f"{frame} 刚体配准 · 标志点 RMS 残差 {error/np.sqrt(len(x)):.4g} mm",
                                  columns=["通道", "X (mm)", "Y (mm)", "Z (mm)"], rows=rows))


def _activation(sig, cfg, info, data, out):
    condition = cfg.get("condition")
    events = sorted((e for e in sig.events if isinstance(e.label, str) and e.label.strip()
                     and 0 <= e.onset < sig.duration_s
                     and e.duration >= 0 and e.onset + e.duration <= sig.duration_s + 1e-9),
                    key=lambda e: e.onset)
    starts = trial_starts(events, condition, sig.sfreq)
    if not condition or not starts:
        out["unmet"].append("激活图需要指定 condition 及有效事件。")
        return
    window = event_window(sig, events, cfg, out)
    if window is None:
        return
    rows, maps = [], {}
    for name, y in data.items():
        pos = info[name].get("position_mm") or info[name].get("position_2d_mm")
        if not pos:
            out["unmet"].append(f"{name} 缺少可靠坐标。")
            continue
        values = []
        for start in starts:
            a, b, c, d = (start + offset for offset in window)
            if (0 <= a < b <= c < d <= sig.n_samples and np.isfinite(y[a:b]).all()
                    and np.isfinite(y[c:d]).all()):
                values.append(y[c:d].mean()-y[a:b].mean())
        if not values:
            out["unmet"].append(f"{name} 没有有效窗。")
            continue
        kind, short = _key(info[name])
        if kind is None:
            out["unmet"].append(f"{name} 缺少波长或组分信息。")
            continue
        label = "三维 XY 投影" if len(pos)==3 else "二维示意"
        key = (kind, short, label)
        rows.append([name, condition, len(values), *pos[:2], np.mean(values)])
        maps.setdefault(key, []).append([name, *pos[:2], np.mean(values)])
    if rows:
        out["tables"].append(dict(title="通道响应差值（描述性，无显著性推断）",
            columns=["通道", "条件", "有效事件", "X", "Y", f"响应减基线 ({sig.units})"], rows=rows))
        out["maps"] = [dict(title=f"{condition} · {k} · {'短距' if short else '常规或未标注'} · {label} · {sig.units}", points=v)
                       for (k, short, label), v in maps.items()]
        out["warnings"].append("仅表示观测通道的窗均值差，不能推断皮层位置或激活显著性。")


def _inverse(sig, cfg, info, data, out):
    if not {"channels", "sensitivity", "voxels_mm", "regularization"} <= cfg.keys():
        out["unmet"].append("需要按 channels 排列的光传播灵敏度矩阵、体素坐标和正则化系数。")
        return
    if sig.metadata["fnirs"]["kind"] != "od":
        out["unmet"].append("体素重建需要与光传播模型对应的 ΔOD。请指定使用光密度层。")
        return
    base = sig.metadata["fnirs"].get("log_base")
    if base not in ("10", "e"):
        out["unmet"].append("缺少 ΔOD 的 log_base，请确认与灵敏度矩阵使用相同对数底。")
        return
    a = np.array(cfg["sensitivity"], dtype=float)
    points = cfg["voxels_mm"]
    if (len(data) < 3 or a.shape != (len(data), len(points)) or np.linalg.matrix_rank(a) < 3
            or np.any(~a.any(axis=0)) or np.any(~a.any(axis=1)) or len({tuple(p) for p in points}) != len(points)
            or any(not ch.get("wavelength_nm") for ch in info.values())
            or len({_key(ch) for ch in info.values()}) != 1):
        out["unmet"].append("光传播矩阵维数、有效覆盖、通道类型或体素对应不满足要求。")
        return
    y = np.stack(list(data.values()))
    good = np.isfinite(y).all(axis=0)
    if not good.any():
        out["unmet"].append("缺少全通道同步有效点。")
        return
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    # Accumulate RMS in chunks to avoid a full voxel-by-time allocation.
    inverse = (vt.T * (s / (s**2 + cfg["regularization"]))) @ u.T
    valid = np.flatnonzero(good)
    energy = np.zeros(len(points))
    chunk = max(1, 1_000_000 // len(points))
    for start in range(0, len(valid), chunk):
        estimate = inverse @ y[:, valid[start:start + chunk]]
        energy += np.einsum("ij,ij->i", estimate, estimate)
    rms = np.sqrt(energy / len(valid))
    if not np.isfinite(rms).all():
        out["unmet"].append("体素逆解出现非有限值，请复核模型单位及正则化系数。")
        return
    out["volume"] = dict(voxels_mm=points, rms=rms.tolist(), valid_samples=int(good.sum()))
    out["tables"].append(dict(title=f"三维线性逆解 · log_base={base} · 体素 RMS（单位由输入光传播模型确定）",
                              columns=["X (mm)", "Y (mm)", "Z (mm)", "RMS"],
                              rows=[[*p, r] for p,r in zip(points,rms)]))
    out["warnings"].append("依赖提供的灵敏度与正则化参数，未验证个体解剖或定位精度。")


def analyze(signal, method, config):
    validate(method, config)
    out = dict(tables=[], plots=[], unmet=[], warnings=[])
    names = config.get("channels", signal.ch_names)
    optical = signal.metadata["fnirs"]
    if not set(names) <= set(signal.ch_names):
        out["unmet"].append("缺少指定空间通道。")
        return out
    ids = signal.channel_indices(names)
    info = {name: optical["channels"][i] for name,i in zip(names, ids)}
    data = {name: signal.data[i] for name,i in zip(names, ids)}
    if method == "registration":
        _registration(config, info, out)
    elif optical["kind"] not in ("od","hb") or signal.units in ("unknown","uV",""):
        out["unmet"].append("空间定量分析需要已确认的 ΔOD 或 Hb 及单位。")
    elif method in ("roi", "laterality"):
        _regions(signal, method, config, info, data, out)
    elif method == "activation":
        _activation(signal, config, info, data, out)
    else:
        _inverse(signal, config, info, data, out)
    return out
