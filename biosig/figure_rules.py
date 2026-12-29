"""Drawing and acceptance rules. Never re-fit or re-filter for illustration."""
from __future__ import annotations

from pathlib import Path
from hashlib import sha256
import json
import struct
import xml.etree.ElementTree as ET
import numpy as np

from .contracts import Signal, Figure, QualityReport, SpectralResult
from .figstyle import save_figure
from .persistence import atomic_write_json

INK, TEAL, OCHRE = "#16233b", "#0f6b73", "#b86418"
TASKS = ("背景", "心算")
STAGES = {"qc.signal_quality": "原始", "filter.bandpass": "带通",
          "filter.notch": "陷波", "preprocess.reference": "重参考", "artifact.ica": "ICA 后"}


def capture(ctx, step, result):
    """Copy only one short channel window per actual EEG processing stage."""
    if step.capability in {"tf.welch", "tf.multitaper"}:
        spec = result.outputs.get("spectral")
        if isinstance(spec, SpectralResult) and spec.metadata.get("signal_id"):
            signal_id = str(spec.metadata["signal_id"])
            ctx.metadata.setdefault("_welch_sources", {})[signal_id] = step.step_id
            ctx.metadata.setdefault("_spectral_sources", {}).setdefault(
                signal_id, {}
            )[step.step_id] = True
        return
    sig = result.outputs.get("signal")
    if step.capability not in STAGES or not isinstance(sig, Signal) or sig.modality != "EEG":
        return
    ch = next((c for c in sig.ch_names if c.upper() == "CZ"), sig.ch_names[0])
    n = min(sig.n_samples, int(4 * sig.sfreq))
    rec = ctx.metadata.setdefault("_figure_sources", {}).setdefault(sig.signal_id, {})
    entry = dict(channel=ch, fs=sig.sfreq, units=sig.units,
        samples=sig.data[sig.ch_names.index(ch), :n].copy(), step=step.step_id,
        capability=step.capability, inputs=dict(step.inputs),
        params=step.params, components=result.outputs.get("components"),
        signal_id=sig.signal_id)
    rec[step.capability] = entry
    # Keep every successful stage by step id.  A capability key such as
    # ``filter.bandpass`` is not unique (DFA adds a second band-pass branch
    # from the same signal), so the figure must trace the actual DAG instead
    # of selecting the last stage for a signal.
    ctx.metadata.setdefault("_figure_stage_records", {})[step.step_id] = entry


def _signal_input_ref(step):
    inputs = step.get("inputs") or {}
    for key in ("signal", "epochs", "data"):
        value = inputs.get(key)
        if value:
            return str(value)
    return str(next(iter(inputs.values()), "") or "")


def main_spectral_step(ctx, signal_id):
    """Return the spectrum step feeding the displayed PSD for this signal."""
    plan = (getattr(ctx, "metadata", {}) or {}).get("plan") or {}
    steps = {
        str(step.get("step_id")): step
        for step in (plan.get("steps") or [])
        if isinstance(step, dict) and step.get("step_id")
    }
    candidates = {
        str(key)
        for key in (
            (getattr(ctx, "metadata", {}) or {}).get("_spectral_sources", {})
            or {}
        ).get(str(signal_id), {})
    }
    for step in steps.values():
        if step.get("capability") != "viz.psd":
            continue
        reference = (step.get("inputs") or {}).get("spectral", "")
        step_id = str(reference).partition(".")[0]
        if step_id in candidates:
            return step_id
    if len(candidates) == 1:
        return next(iter(candidates))
    if candidates:
        return None
    # No per-step capture is available.  An implicit choice is safe only when
    # the plan itself contains exactly one static-spectrum step for this
    # signal; otherwise omit rather than pick by execution order.
    spectral_steps = [
        step for step in steps.values()
        if step.get("capability") in {"tf.welch", "tf.multitaper"}
    ]
    if len(spectral_steps) == 1:
        candidate = (
            (getattr(ctx, "metadata", {}) or {}).get("_welch_sources", {}) or {}
        ).get(str(signal_id))
        if candidate == spectral_steps[0].get("step_id"):
            return candidate
    return None


def trace_processing_chain(ctx, signal_id, spectral_step_id=None):
    """Trace one real captured signal chain back from its main spectral step.

    Only successful, captured stages are returned.  If an ancestor is a
    pass-through (not one of STAGES), it is followed without drawing a row.
    A missing/non-executed ancestor stops the trace; the caller must omit the
    figure or explain the omission instead of guessing a fixed stage order.
    """
    plan = (getattr(ctx, "metadata", {}) or {}).get("plan") or {}
    steps = {
        str(step.get("step_id")): step
        for step in (plan.get("steps") or [])
        if isinstance(step, dict) and step.get("step_id")
    }
    records = (getattr(ctx, "metadata", {}) or {}).get(
        "_figure_stage_records", {}
    ) or {}
    if not steps:
        return [], ["缺少执行计划"]
    spectral = spectral_step_id or main_spectral_step(ctx, signal_id)
    if not spectral or spectral not in steps:
        return [], ["未找到当前主谱步骤"]
    executed = set(
        (getattr(ctx, "metadata", {}) or {}).get("executed_step_ids") or []
    )
    if not executed:
        executed = set(records)
    chain_reversed = []
    missing = []
    seen = set()
    current = steps[spectral]
    while current is not None:
        step_id = str(current.get("step_id"))
        if step_id in seen:
            missing.append(f"处理链存在循环：{step_id}")
            break
        seen.add(step_id)
        ref = _signal_input_ref(current)
        if not ref or ref.startswith("source:"):
            break
        parent_id = ref.partition(".")[0]
        parent = steps.get(parent_id)
        if parent is None:
            missing.append(f"上游步骤不存在：{parent_id}")
            break
        if executed and parent_id not in executed:
            missing.append(f"上游步骤未执行：{parent_id}")
            break
        if parent.get("capability") in STAGES:
            entry = records.get(parent_id)
            if entry is None:
                missing.append(f"上游步骤缺少实际片段：{parent_id}")
                break
            if str(entry.get("signal_id")) != str(signal_id):
                missing.append(f"上游片段信号不一致：{parent_id}")
                break
            chain_reversed.append(entry)
        current = parent
    chain = list(reversed(chain_reversed))
    if len(chain) < 2:
        missing.append("可绘制的真实处理阶段不足")
    return chain, missing


def _event_count(ctx, signal_id):
    for item in (getattr(ctx, "metadata", {}) or {}).get("signals") or []:
        if str(item.get("signal_id")) != str(signal_id):
            continue
        try:
            return int(item.get("events", 0))
        except (TypeError, ValueError):
            return None
    return None


def _units(s):
    return str(s or "单位未提供").replace("uV", "µV").replace("^2", "²")


def _axes(ax, ylabel=""):
    ax.grid(axis="y", color="#dce3e5", lw=.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel(ylabel)


def _new(rows=1, cols=1, height=3.6, **kwargs):
    from matplotlib import pyplot as plt
    return plt.subplots(rows, cols, figsize=(9.6, height), squeeze=False, **kwargs)


def _qc(records, quality):
    if not records or any(s not in quality for s in records):
        return None
    values = [quality[s] for s in records]
    fig, axs = _new(3, height=5.2, sharex=True)
    metrics = [(np.array([q.metadata["duration_s"] for q in values]), "时长 (s)"),
               (np.array([len(q.bad_channels) for q in values]), "坏道数"),
               (np.array([q.metrics["line_noise_ratio"] for q in values])*100, "工频功率占比 (%)")]
    for j, (y, label) in enumerate(metrics):
        ax = axs[j, 0]
        for k in range(2):
            ax.scatter(np.arange(len(y)//2)+1+(-.11 if k==0 else .11), y[k::2], s=19,
                       color=(TEAL,OCHRE)[k], marker=("o","^")[k], label=TASKS[k])
        _axes(ax, label)
        ax.set_ylim(bottom=-.08 * (max(y) or 1), top=1.2 * (max(y) or 1))
        if not max(y):
            ax.set_ylim(-.5,.5)
            ax.set_yticks([0])
            ax.text(.5,.74,"所有记录均为 0",transform=ax.transAxes,ha="center",color=INK)
    axs[0,0].legend(ncol=2, loc="upper right", bbox_to_anchor=(1,1.37))
    axs[0,0].set_title("记录质量  /  有效配对", loc="left")
    axs[-1,0].set_xlabel("受试者序号（与明细表顺序一致）")
    axs[-1,0].set_xticks(np.arange(1,len(y)//2+1,max(1,len(y)//24)))
    return fig


def stage_label(entry):
    if (entry.get("components") or {}).get("converged") is False:
        return "ICA 未收敛"
    return STAGES[entry["capability"]]


def _wave(rec, sid):
    stages = [name for name in STAGES if name in rec]
    if len(stages)<2 or stages[0] != "qc.signal_quality":
        return None
    first = rec[stages[0]]
    if len({(v["channel"], v["fs"], v["units"],len(v["samples"])) for v in rec.values()}) != 1:
        return None
    data = np.stack([rec[k]["samples"] for k in stages])
    if not data.size or not np.isfinite(data).all():
        return None
    t = np.arange(data.shape[1]) / first["fs"]
    fig, axes = _new(len(stages), height=1.05*len(stages)+.65, sharex=True, sharey=True)
    for j, k in enumerate(stages):
        ax = axes[j,0]
        label = stage_label({"capability": k, "components": rec[k].get("components")})
        p = rec[k]["params"]
        if k == "filter.bandpass":
            label += f'\n{p["l_freq"]:g}–{p["h_freq"]:g} Hz'
        if k == "filter.notch":
            label += f'\n{p["freq"]:g} Hz'
        ax.plot(t,data[j],lw=.7,color=TEAL if j==len(stages)-1 else INK)
        ax.margins(x=0)
        _axes(ax)
        ax.set_ylabel(label,rotation=0,ha="right",va="center",labelpad=12)
    axes[0,0].set_title(f'{sid}   /   {first["channel"]}   ·   振幅 ({_units(first["units"])})   ·   {first["fs"]:g} Hz',loc="left")
    axes[-1,0].set_xlabel("时间 (s)")
    return fig


def _wave_chain(chain, sid):
    """Draw an explicitly ordered, actual-DAG chain without re-filtering."""
    if not isinstance(chain, list) or len(chain) < 2:
        return None
    if any(
        not isinstance(item, dict)
        or item.get("capability") not in STAGES
        or "samples" not in item
        for item in chain
    ):
        return None
    first = chain[0]
    if len(
        {
            (
                item.get("channel"),
                item.get("fs"),
                item.get("units"),
                len(item.get("samples", [])),
            )
            for item in chain
        }
    ) != 1:
        return None
    data = np.stack([item["samples"] for item in chain])
    if not data.size or not np.isfinite(data).all():
        return None
    t = np.arange(data.shape[1]) / float(first["fs"])
    fig, axes = _new(
        len(chain), height=1.05 * len(chain) + 0.65, sharex=True, sharey=True
    )
    for index, item in enumerate(chain):
        capability = item["capability"]
        params = item.get("params") or {}
        label = stage_label(item)
        if capability == "filter.bandpass":
            low = params.get("l_freq")
            high = params.get("h_freq")
            band = (
                f"{float(low):g}–{float(high):g} Hz"
                if isinstance(low, (int, float)) and isinstance(high, (int, float))
                else "参数缺失"
            )
            label += f"\n{band}"
        elif capability == "filter.notch":
            freq = params.get("freq")
            notch = f"{float(freq):g} Hz" if isinstance(freq, (int, float)) else "参数缺失"
            label += f"\n{notch}"
        axes[index, 0].plot(
            t,
            data[index],
            lw=0.7,
            color=TEAL if index == len(chain) - 1 else INK,
        )
        axes[index, 0].margins(x=0)
        _axes(axes[index, 0])
        axes[index, 0].set_ylabel(
            label, rotation=0, ha="right", va="center", labelpad=12
        )
    axes[0, 0].set_title(
        f'{sid}   /   {first["channel"]}   ·   振幅 ({_units(first["units"])})'
        f'   ·   {first["fs"]:g} Hz',
        loc="left",
    )
    axes[-1, 0].set_xlabel("时间 (s)")
    return fig


def _ica(sources, ids):
    for sid in ids:
        summary = sources.get(sid, {}).get("artifact.ica", {}).get("components")
        if not summary or summary.get("converged") is False:
            return None
    fig, axes = _new(cols=2, height=3.35)
    for ax,s,condition in zip(axes[0],ids,TASKS):
        entry = sources[s]["artifact.ica"]
        comp = entry["components"]
        values = comp["kurtosis"]
        removed = comp["removed_components"]
        ax.bar(range(len(values)),values,width=.65,color=[OCHRE if i in removed else TEAL for i in range(len(values))])
        for i in removed:
            ax.patches[i].set_hatch("///")
            ax.patches[i].set_edgecolor(INK)
        threshold = entry["params"].get("remove_kurtosis",5)
        ax.axhline(threshold,ls="--",lw=1,color=INK,label=f"筛选阈值 {threshold:g}")
        ax.axhline(0,lw=.65,color=INK)
        ax.set_title(f"{condition}  /  {s}   ·   剔除 {len(removed)} / {len(values)}",loc="left")
        ax.set_xticks(range(0,len(values),max(1,len(values)//10)))
        ax.set_xlabel(f"独立成分编号（从 0 开始）  ·  虚线为阈值 {threshold:g}")
        _axes(ax,"超额峰度")
    return fig


def _ica_wave_pairs(sources, ids, stages):
    """Resolve the exact input of each ICA step, including pass-throughs."""
    pairs = []
    for sid in ids:
        out = sources.get(sid, {}).get("artifact.ica", {})
        parent = (out.get("inputs") or {}).get("signal", "").partition(".")[0]
        before = stages.get(parent)
        if not before or not out.get("components"):
            return []
        if before["signal_id"] != sid or any(
            before[k] != out[k] for k in ("channel", "fs", "units")
        ):
            return []
        if len(before["samples"]) != len(out["samples"]) or not len(out["samples"]):
            return []
        pairs.append((before, out))
    return pairs


def _ica_wave_figure(pairs):
    if len(pairs) != 2:
        return None
    fig, axes = _new(rows=2, height=4.7)
    for ax, (before, out), task in zip(axes[:, 0], pairs, TASKS):
        comp = out["components"]
        status = ("未收敛，保留输入信号" if comp.get("converged") is False
                  else f"已收敛，剔除 {len(comp['removed_components'])} 个成分")
        t = np.arange(len(out["samples"])) / out["fs"]
        ax.plot(t, before["samples"], color=INK, lw=1.3, label="输入")
        ax.plot(t, out["samples"], color=OCHRE, lw=1, ls="--", label="输出")
        ax.set_title(f"{task}  /  {out['signal_id']}  ·  {out['channel']}  ·  {status}", loc="left")
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0, ncol=2)
        ax.margins(x=0)
        _axes(ax, f"振幅 ({_units(out['units'])})")
    axes[-1, 0].set_xlabel("时间 (s)")
    return fig


def _psd(pair, ids):
    if len(pair)!=2:
        return None
    traces=[]
    for spec in pair:
        used = [i for i,c in enumerate(spec.ch_names) if c.upper() not in {"A2-A1","A1-A2"}]
        f = spec.freqs
        y = np.mean(spec.psd[used],axis=0)
        ok = (f>0) & (f<=60) & np.isfinite(y) & (y>0)
        if ok.sum()<2:
            return None
        traces.append((f[ok],y[ok],len(used)))
    fig, axes = _new(height=3.65)
    ax = axes[0,0]
    for j,(x,y,count) in enumerate(traces):
        ax.semilogy(x,y,color=(TEAL,OCHRE)[j],ls=("-","--")[j],lw=1.5,
                    label=f"{TASKS[j]}  /  {ids[j]}  ·  {count} 通道")
    method = str(getattr(pair[0], "method", "welch"))
    label = "DPSS" if method.startswith("multitaper") else "Welch"
    ax.set_title(f"{label} 功率谱密度  /  通道均值",loc="left")
    ax.set_xlabel("频率 (Hz)")
    ax.set_xlim(0,min(x[-1] for x,_,_ in traces))
    _axes(ax,f'功率谱密度 ({_units(pair[0].metadata["units"])}²/Hz)')
    ax.legend(loc="upper right")
    return fig


def _alpha_values(pair, positions):
    channels = [
        {
            ch.upper(): float(v)
            for ch, v in zip(s.ch_names, s.band_power["alpha"])
            if ch.upper() in positions and np.isfinite(v)
        }
        for s in pair
    ]
    keys = sorted(set(channels[0]) & set(channels[1])) if len(channels) == 2 else []
    if len(keys) < 3:
        return None, [], None
    values = np.array([[c[k] for k in keys] for c in channels])
    limit = values.max()
    if limit <= 0 or values.min() < 0:
        return None, [], None
    return values, keys, float(limit)


def _maps(pair, ids):
    from .capabilities.viz import POSITIONS
    if len(pair)!=2 or any("alpha" not in s.band_power for s in pair):
        return None
    method = (
        "DPSS"
        if str(getattr(pair[0], "method", "")).startswith("multitaper")
        else "Welch"
    )
    values, keys, limit = _alpha_values(pair, POSITIONS)
    if values is None:
        return None
    fig, axes=_new(cols=2,height=4.25)
    scalp = {c.upper() for s in pair for c in s.ch_names if c.upper() not in {"A1-A2","A2-A1"}}
    fig.omitted_electrodes = sorted(scalp.difference(keys))
    shared_scatter = None
    for ax,vals,cond,s in zip(axes[0],values,TASKS,ids):
        scatter = electrode_panel(ax, keys, vals, limit, POSITIONS)
        ax.set_title(f"{method} {cond} · {len(keys)} 电极", loc="left", fontsize=10)
        if shared_scatter is None:
            shared_scatter = scatter
    if shared_scatter is not None:
        # The shared colorbar is deliberately outside both panels; the generic
        # tight-layout pass would move it back into the right panel.
        fig.tight_layout = lambda *args, **kwargs: None
        fig.subplots_adjust(left=.04, right=.78, bottom=.08, top=.86, wspace=.16)
        cax = fig.add_axes([.815, .17, .018, .64])
        fig.colorbar(
            shared_scatter,
            cax=cax,
            label=f'{method} Alpha [8, 13) Hz ({_units(pair[0].metadata["units"])}²)',
        )
        cax.tick_params(labelsize=9)
    return fig


def electrode_panel(ax, keys, values, limit, positions):
    """Schematic electrode positions only. Do not invent an interpolated field."""
    from matplotlib.patches import Circle
    xy=np.asarray([positions[k] for k in keys],float)
    xy=.84*xy/np.maximum(1,np.linalg.norm(xy,axis=1,keepdims=True))
    ax.add_patch(Circle((0,0),1,fill=False,color=INK,lw=1))
    ax.plot([-.11,0,.11],[1,1.12,1],color=INK,lw=1)
    scatter = ax.scatter(
        *xy.T,
        c=values,
        s=132,
        cmap="viridis",
        vmin=0,
        vmax=limit,
        edgecolors=INK,
        lw=.5,
    )
    for (x,y),label in zip(xy,keys):
        ax.annotate(
            label,
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
        )
    ax.set(xlim=(-1.1,1.1),ylim=(-1.07,1.18),aspect="equal")
    ax.axis("off")
    return scatter


def _paired_plot(paired):
    if not paired["group"] or paired["unit_status"]!="ok":
        return None
    fig, axes = _new(height=4.15)
    ax=axes[0,0]
    for j,band in enumerate(paired["bands"]):
        g=paired["group"][band]
        arr=np.array([p["bands"][band]["difference"] for p in paired["pairs"]])
        offset=((np.arange(len(arr))*.618033989)%1-.5)*.38
        ax.scatter(j+offset,arr,s=16,color=TEAL,alpha=.67,label="个体差值" if j==0 else None)
        ax.errorbar(j+.30,g["difference_mean"],yerr=g["difference_sd"],color=OCHRE,
                    fmt="D",capsize=4,lw=1.3,ms=5,label=("均值 ± SD" if len(arr)>1 else "均值") if j==0 else None)
    ax.axhline(0,ls="--",color=INK,lw=.9)
    ax.set_xticks(range(len(paired["bands"])),[b.capitalize() for b in paired["bands"]])
    ax.set_title(f'心算减背景  /  {paired["valid_pairs"]} 对',loc="left")
    ax.legend(loc="lower right",bbox_to_anchor=(1,1),ncol=2)
    _axes(ax,f'功率差 ({_units(paired["unit"])})')
    return fig


def _ica_removed_sentence(chain) -> str:
    entry = next(
        (item for item in chain if item.get("capability") == "artifact.ica"),
        None,
    )
    if entry is None:
        return "ICA 剔除数未提供。"
    if (entry.get("components") or {}).get("converged") is False:
        return "FastICA 未收敛，保留输入信号，ICA 实际剔除 0 个成分。"
    removed = ((entry.get("components") or {}).get("removed_components") or [])
    return f"ICA 实际剔除 {len(removed)} 个成分。"


def _ica_removed_total(sources, ids) -> int:
    total = 0
    for signal_id in ids:
        entry = ((sources or {}).get(signal_id) or {}).get("artifact.ica") or {}
        total += len((entry.get("components") or {}).get("removed_components") or [])
    return total


def paired_figures(ctx, bundle, paired):
    """Use the first complete subject in the ordered data table, never by effect size."""
    pairs = paired["pairs"]
    if not pairs or paired["unit_status"]!="ok":
        return [], ["无可比的完整配对，未绘制跨条件过程图。"]
    lookup = {s.metadata["signal_id"]:s for s in bundle.values() if isinstance(s,SpectralResult) and s.metadata.get("signal_id")}
    qc = {q.signal_id:q for q in bundle.values() if isinstance(q,QualityReport)}
    sources=ctx.metadata.get("_figure_sources",{})
    records=[p[k+"_signal_id"] for p in pairs for k in ("background","arithmetic")]
    ids=records[:2]
    pair=[lookup[s] for s in ids if s in lookup]
    prefix=f'示例 {pairs[0]["subject_id"]}。'
    pair_method = (
        "DPSS"
        if pair and str(getattr(pair[0], "method", "")).startswith("multitaper")
        else "Welch"
    )
    pair_units = _units(pair[0].metadata.get("units")) if pair else "单位未提供"
    pair_freq_max = (
        min(
            [float(spec.freqs[-1]) for spec in pair if len(spec.freqs)]
            or [60.0]
        )
        if pair
        else 60.0
    )
    pair_display_max = min(60.0, pair_freq_max)
    from .capabilities.viz import POSITIONS as _POSITIONS

    _, _, electrode_limit = (
        _alpha_values(pair, _POSITIONS) if pair else (None, [], None)
    )
    shared_scale_text = (
        f"共用色标 0–{electrode_limit:g} {pair_units}²；"
        if electrode_limit is not None
        else "共用色标；"
    )
    spectrum_caption = (
        prefix
        + f"两条件 {pair_method} 功率谱；显示 0–{pair_display_max:g} Hz，"
        f"单位 {pair_units}²/Hz，纵轴为对数刻度；曲线为 EEG 通道均值。"
        "排除 A2-A1 和 A1-A2。"
    )
    electrodes_caption = (
        prefix
        + f"{pair_method} Alpha [8, 13) Hz 频带功率（包含 8 Hz、不包含 13 Hz；"
        + (
            "DPSS 网格含 13 Hz 但积分不含"
            if pair_method == "DPSS"
            else "频率网格含 13 Hz 但积分不含"
        )
        + "），"
        + shared_scale_text
        + "仅显示两条件均能定位的电极；位置为示意，未作空间插值。"
    )
    pipeline_chain, pipeline_missing = trace_processing_chain(ctx, ids[0])
    if pipeline_missing:
        pipeline_chain = []
    if pipeline_chain:
        pipeline_first = pipeline_chain[0]
        pipeline_seconds = len(pipeline_first["samples"]) / float(pipeline_first["fs"])
        pipeline_events = _event_count(ctx, ids[0])
        if pipeline_events is None:
            event_text = "事件数未知"
        elif pipeline_events == 0:
            event_text = "无事件"
        else:
            event_text = f"{pipeline_events} 个事件"
        pipeline_caption = (
            prefix
            + f"背景记录前 {pipeline_seconds:g} 秒截取；{event_text}；"
            "图未叠加事件标记；各行共用时间和振幅坐标；"
            + _ica_removed_sentence(pipeline_chain)
        )
    else:
        pipeline_caption = prefix + "背景记录起始至多 4 秒，各行共用时间和振幅坐标。"
    ica_removed = _ica_removed_total(sources, ids)
    ica_caption = (
        prefix
        + "ICA 成分的超额峰度；"
        + (
            f"实际剔除 {ica_removed} 个成分，斜线为剔除项。"
            if ica_removed
            else "实际剔除 0 个成分，未绘制剔除斜线。"
        )
        + "两次分解的编号相互独立，纵轴分别定标。"
    )
    fallback_ids = [
        sid for sid in ids
        if (sources.get(sid, {}).get("artifact.ica", {}).get("components") or {}).get("converged") is False
    ]
    if fallback_ids:
        wave_pairs = _ica_wave_pairs(sources, ids, ctx.metadata.get("_figure_stage_records", {}))
        ica_caption = (
            prefix + "ICA 步骤输入与输出波形（起始至多 4 秒，实线为输入，虚线为输出）。"
            + "、".join(fallback_ids) + " 的 FastICA 未收敛，未剔除成分，输入与输出重合。"
        )
    jobs=[
        ("quality","有效配对记录的原始时长、坏道数与工频功率占比；横向轻微错位仅用于减少重叠。",lambda:_qc(records,qc),records),
        ("pipeline",pipeline_caption,lambda:_wave_chain(pipeline_chain,ids[0]) if pipeline_chain else None,ids[:1]),
        ("ica",ica_caption,lambda:_ica_wave_figure(wave_pairs) if fallback_ids else _ica(sources,ids),ids),
        ("spectrum",spectrum_caption,lambda:_psd(pair,ids),ids),
        ("electrodes",electrodes_caption,lambda:_maps(pair,ids),ids),
        ("differences","每点为一名受试者的频带功率差，菱形为均值；横向轻微错位仅用于减少重叠。至少两对时误差线为样本标准差。仅作描述。",lambda:_paired_plot(paired),records),
    ]
    figures,notes=[],[]
    for key,caption,draw,used in jobs:
        fig=draw()
        if fig is None:
            notes.append(f"{key} 未生成，缺少对应步骤、有效数值或电极信息。")
            continue
        if key == "electrodes" and fig.omitted_electrodes:
            caption += "以下通道缺少共同的有效坐标或功率值，未显示：" + "、".join(fig.omitted_electrodes) + "。"
        name=f"fig{len(figures)+2}_{key}"
        paths=save_figure(fig,ctx.path("figures",name))
        metadata={"svg":paths["svg"],"signal_ids":used,"modality":"EEG"}
        if key == "pipeline":
            metadata["source_steps"]=[item["step"] for item in pipeline_chain]
        elif key == "ica" and fallback_ids:
            metadata["source_steps"] = [entry["step"] for pair_entries in wave_pairs for entry in pair_entries]
        elif key in {"ica", "quality"}:
            cap = "artifact.ica" if key == "ica" else "qc.signal_quality"
            metadata["source_steps"]=[sources[s][cap]["step"] for s in used if cap in sources.get(s,{})]
        else:
            metadata["source_steps"]=[ctx.metadata["_welch_sources"][s] for s in used
                                      if s in ctx.metadata.get("_welch_sources",{})]
        figures.append(Figure(paths["png"],caption,key,metadata))
    return figures,notes


def figure_index(ctx, figures, notes):
    """Require readable PNG/SVG pairs for every figure in the actual report."""
    items=[]
    plan_steps = [
        step
        for step in (((getattr(ctx, "metadata", {}) or {}).get("plan") or {}).get("steps") or [])
        if isinstance(step, dict)
    ]

    def _provenance(figure: Figure) -> tuple[list[str], list[str]]:
        metadata = figure.metadata or {}
        signal_ids = [str(x) for x in (metadata.get("signal_ids") or [])]
        source_steps = [str(x) for x in (metadata.get("source_steps") or [])]
        if source_steps:
            return signal_ids, source_steps
        if figure.kind in {"psd", "topomap"}:
            capability = "viz.psd" if figure.kind == "psd" else "viz.topomap"
            signal_id = signal_ids[0] if signal_ids else ""
            candidates = [
                step
                for step in plan_steps
                if step.get("capability") == capability
                and (
                    not signal_id
                    or str((step.get("params") or {}).get("name", "")) == signal_id
                )
            ]
            if candidates:
                plot_step = candidates[0]
                producer = str(
                    (plot_step.get("inputs") or {}).get("spectral", "")
                ).split(".", 1)[0]
                source_steps = [x for x in (producer, str(plot_step.get("step_id"))) if x]
        elif figure.kind in {"spectrum", "electrodes"}:
            sources = (getattr(ctx, "metadata", {}) or {}).get("_welch_sources", {}) or {}
            source_steps = [
                str(sources[sid])
                for sid in signal_ids
                if sid in sources
            ]
        return signal_ids, source_steps

    for f in figures:
        png=Path(f.path)
        svg=Path(f.metadata.get("svg") or png.with_suffix(".svg"))
        raw=png.read_bytes()
        w,h=struct.unpack(">II",raw[16:24])
        if raw[:8]!=b"\x89PNG\r\n\x1a\n" or w<900 or h<400:
            raise ValueError(f"Invalid or undersized figure: {png.name}")
        tree=ET.parse(svg)
        if not tree.getroot().tag.endswith("svg") or not tree.findall(".//{*}text"):
            raise ValueError(f"SVG missing editable text: {svg.name}")
        signal_ids, source_steps = _provenance(f)
        items.append({"kind":f.kind,"caption":f.caption,
            "png":png.relative_to(ctx.workdir).as_posix(),"svg":svg.relative_to(ctx.workdir).as_posix(),
            "size_px":[w,h],"sha256":sha256(raw).hexdigest(),
            "signal_ids":signal_ids,"source_steps":source_steps})
    if len({row["png"] for row in items})!=len(items):
        raise ValueError("Duplicate figure reference")
    index={"run_id":ctx.run_id,"policy_version":"1.0","figures":items,"omissions":notes}
    atomic_write_json(Path(ctx.path("figure_index.json")), index)
