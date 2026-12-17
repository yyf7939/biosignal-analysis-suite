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

INK, TEAL, OCHRE = "#16233b", "#0f6b73", "#b86418"
TASKS = ("背景", "心算")
STAGES = {"qc.signal_quality": "原始", "filter.bandpass": "带通",
          "filter.notch": "陷波", "preprocess.reference": "重参考", "artifact.ica": "ICA 后"}


def capture(ctx, step, result):
    """Copy only one short channel window per actual EEG processing stage."""
    if step.capability == "tf.welch":
        spec = result.outputs.get("spectral")
        if isinstance(spec, SpectralResult) and spec.metadata.get("signal_id"):
            ctx.metadata.setdefault("_welch_sources", {})[spec.metadata["signal_id"]] = step.step_id
        return
    sig = result.outputs.get("signal")
    if step.capability not in STAGES or not isinstance(sig, Signal) or sig.modality != "EEG":
        return
    ch = next((c for c in sig.ch_names if c.upper() == "CZ"), sig.ch_names[0])
    n = min(sig.n_samples, int(4 * sig.sfreq))
    rec = ctx.metadata.setdefault("_figure_sources", {}).setdefault(sig.signal_id, {})
    rec[step.capability] = dict(channel=ch, fs=sig.sfreq, units=sig.units,
        samples=sig.data[sig.ch_names.index(ch), :n].copy(), step=step.step_id,
        params=step.params, components=result.outputs.get("components"))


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
        label = STAGES[k]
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


def _ica(sources, ids):
    if not all(sources.get(s,{}).get("artifact.ica",{}).get("components") for s in ids):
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
    ax.set_title("Welch 功率谱密度  /  通道均值",loc="left")
    ax.set_xlabel("频率 (Hz)")
    ax.set_xlim(0,min(x[-1] for x,_,_ in traces))
    _axes(ax,f'功率谱密度 ({_units(pair[0].metadata["units"])}²/Hz)')
    ax.legend(loc="upper right")
    return fig


def _maps(pair, ids):
    from .capabilities.viz import POSITIONS
    if len(pair)!=2 or any("alpha" not in s.band_power for s in pair):
        return None
    channels=[{ch.upper():float(v) for ch,v in zip(s.ch_names,s.band_power["alpha"])
               if ch.upper() in POSITIONS and np.isfinite(v)} for s in pair]
    keys=sorted(set(channels[0]) & set(channels[1]))
    if len(keys)<3:
        return None
    values=np.array([[c[k] for k in keys] for c in channels])
    limit=values.max()
    if limit<=0 or values.min()<0:
        return None
    fig, axes=_new(cols=2,height=4.25)
    scalp = {c.upper() for s in pair for c in s.ch_names if c.upper() not in {"A1-A2","A2-A1"}}
    fig.omitted_electrodes = sorted(scalp.difference(keys))
    for ax,vals,cond,s in zip(axes[0],values,TASKS,ids):
        electrode_panel(ax, keys, vals, limit, POSITIONS)
        ax.set_title(f"{cond}  /  {s}  ·  {len(keys)} 个电极",loc="left")
        fig.colorbar(ax.collections[0],ax=ax,shrink=.8,pad=.02,
                     label=f'Alpha 频带功率 ({_units(pair[0].metadata["units"])}²)')
    return fig


def electrode_panel(ax, keys, values, limit, positions):
    """Schematic electrode positions only. Do not invent an interpolated field."""
    from matplotlib.patches import Circle
    xy=np.asarray([positions[k] for k in keys],float)
    xy=.84*xy/np.maximum(1,np.linalg.norm(xy,axis=1,keepdims=True))
    ax.add_patch(Circle((0,0),1,fill=False,color=INK,lw=1))
    ax.plot([-.11,0,.11],[1,1.12,1],color=INK,lw=1)
    ax.scatter(*xy.T,c=values,s=132,cmap="viridis",vmin=0,vmax=limit,edgecolors=INK,lw=.5)
    for (x,y),label in zip(xy,keys):
        ax.annotate(label,(x,y),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8)
    ax.set(xlim=(-1.1,1.1),ylim=(-1.07,1.18),aspect="equal")
    ax.axis("off")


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
    jobs=[
        ("quality","有效配对记录的原始时长、坏道数与工频功率占比。",lambda:_qc(records,qc),records),
        ("pipeline",prefix+"背景记录起始至多 4 秒，各行共用时间和振幅坐标。",lambda:_wave(sources.get(ids[0],{}),ids[0]),ids[:1]),
        ("ica",prefix+"ICA 成分的超额峰度，斜线为实际剔除项。两次分解的编号相互独立，纵轴分别定标。",lambda:_ica(sources,ids),ids),
        ("spectrum",prefix+"两条件功率谱，纵轴为对数刻度。排除 A2-A1 和 A1-A2。",lambda:_psd(pair,ids),ids),
        ("electrodes",prefix+"Alpha（8–13 Hz）共用色标，仅显示两条件均能定位的电极。位置为示意，未作空间插值。",lambda:_maps(pair,ids),ids),
        ("differences","每点为一名受试者的频带功率差，菱形为均值。至少两对时误差线为样本标准差。仅作描述。",lambda:_paired_plot(paired),records),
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
            metadata["source_steps"]=[v["step"] for s in used for v in sources[s].values()]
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
        items.append({"kind":f.kind,"caption":f.caption,
            "png":png.relative_to(ctx.workdir).as_posix(),"svg":svg.relative_to(ctx.workdir).as_posix(),
            "size_px":[w,h],"sha256":sha256(raw).hexdigest(),
            "signal_ids":f.metadata.get("signal_ids",[]),"source_steps":f.metadata.get("source_steps",[])})
    if len({row["png"] for row in items})!=len(items):
        raise ValueError("Duplicate figure reference")
    index={"run_id":ctx.run_id,"policy_version":"1.0","figures":items,"omissions":notes}
    Path(ctx.path("figure_index.json")).write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding="utf8")
