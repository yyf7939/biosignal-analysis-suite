"""Visualization capabilities (matplotlib, headless-safe)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ..figure_rules import electrode_panel, _units

from matplotlib import font_manager

# Prefer a CJK-capable font when available so Chinese captions/titles render.
_available = {font.name for font in font_manager.fontManager.ttflist}
for _candidate in ("Microsoft YaHei", "SimHei", "Arial Unicode MS", "Noto Sans CJK SC", "DejaVu Sans"):
    if _candidate in _available:
        plt.rcParams["font.sans-serif"] = [_candidate, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False

from ..contracts import (
    CapabilitySpec,
    CausalResult,
    ConnectivityResult,
    Figure,
    ModelResult,
    ModuleResult,
    PortSpec,
    RunContext,
    Signal,
    SkipStep,
    SpectralResult,
    TimeFrequencyResult,
)
from ..registry import register
from ..figstyle import PALETTE, apply_style, save_figure
from .util import BaseCapability, as_signal

apply_style()


POSITIONS = {
    "FP1": (-0.95, 0.95), "FP2": (0.95, 0.95), "F7": (-1.0, 0.5), "F3": (-0.5, 0.5),
    "FZ": (0.0, 0.5), "F4": (0.5, 0.5), "F8": (1.0, 0.5), "FC1": (-0.25, 0.25),
    "FC2": (0.25, 0.25), "FC5": (-0.75, 0.25), "FC6": (0.75, 0.25), "T7": (-1.0, 0.0),
    "C3": (-0.5, 0.0), "CZ": (0.0, 0.0), "C4": (0.5, 0.0), "T8": (1.0, 0.0),
    "CP1": (-0.25, -0.25), "CP2": (0.25, -0.25), "CP5": (-0.75, -0.25), "CP6": (0.75, -0.25),
    "P7": (-1.0, -0.5), "P3": (-0.5, -0.5), "PZ": (0.0, -0.5), "P4": (0.5, -0.5),
    "P8": (1.0, -0.5), "O1": (-0.5, -1.0), "OZ": (0.0, -1.0), "O2": (0.5, -1.0),
    "FT9": (-1.0, 0.7), "FT10": (1.0, 0.7), "TP9": (-1.0, -0.7), "TP10": (1.0, -0.7),
}


def _save(
    ctx: RunContext,
    fig,
    name: str,
    caption: str,
    kind: str,
    metadata: dict[str, Any] | None = None,
) -> Figure:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "figure"
    if safe != name:
        from hashlib import sha256
        safe += "_" + sha256(name.encode()).hexdigest()[:10]
    reserved = ctx.metadata.setdefault("_figure_names", set())
    stem = safe
    count = 1
    while safe in reserved:
        count += 1
        safe = f"{stem}_{count}"
    reserved.add(safe)
    base = Path(ctx.path("figures", f"{safe}.png")).with_suffix("")
    paths = save_figure(fig, base, formats=("png", "svg"), dpi=300)
    return Figure(
        path=paths["png"],
        caption=caption,
        kind=kind,
        metadata={"svg": paths["svg"], **(metadata or {})},
    )


@register("viz.timeseries")
class TimeSeriesPlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.timeseries",
        version="1.0.0",
        title="时域波形图",
        description="多通道波形（带偏移）或包络/ERP 差异波。",
        stage="viz",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"signal": PortSpec("signal", "signal", True, "待绘制的信号")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {
                "max_channels": {"type": "integer", "minimum": 1, "maximum": 32},
                "duration_s": {"type": "number", "minimum": 0.1},
                "title": {"type": "string"},
            },
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        signal = as_signal(inputs["signal"])
        max_ch = int(params.get("max_channels", 8))
        duration = params.get("duration_s")
        n = signal.n_samples if not duration else min(signal.n_samples, int(duration * signal.sfreq))
        data = signal.data[:max_ch, :n]
        times = np.asarray(signal.metadata.get("times", np.arange(n) / signal.sfreq))[:n]
        fig, ax = plt.subplots(figsize=(11, 2.2 + 0.55 * len(data)))
        scale = np.median(np.std(data, axis=1)) if data.size else 1.0
        offset = 3.0 * (scale or 1.0)
        for i, row in enumerate(data):
            ax.plot(times, row + i * offset, lw=0.6)
            ax.text(times[0], i * offset + offset * 0.35, signal.ch_names[i], fontsize=7)
        ax.set_xlabel("Time (s)")
        ax.set_title(params.get("title", f"{signal.modality} time series"))
        ax.set_yticks([])
        ax.margins(x=0.01)
        fig.tight_layout()
        envelope = signal.metadata.get("transform") == "hilbert_envelope"
        sid = signal.signal_id.removesuffix("_envelope") if envelope else signal.signal_id
        contrast = signal.metadata.get("contrast") if "times" in signal.metadata else None
        role = "Hilbert 包络" if envelope else "时域波形"
        if contrast:
            role = f"ERP 差异波（{contrast[0]} − {contrast[1]}）"
        unit = _units(signal.units)
        caption = f"{sid} · {role}（{n / signal.sfreq:g} 秒，{len(data)} 通道，{unit}）"
        return ModuleResult(outputs={"figure": _save(
            ctx, fig, f"timeseries_{signal.signal_id}", caption, "timeseries",
            {"signal_ids": [sid], "modality": signal.modality, "envelope": envelope, "erp": bool(contrast)},
        )})


@register("viz.psd")
class PSDPlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.psd",
        version="1.0.0",
        title="功率谱图",
        description="逐通道 PSD 曲线。",
        stage="viz",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"spectral": PortSpec("spectral", "spectral", True, "频谱结果")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {
                "max_channels": {"type": "integer", "minimum": 1, "maximum": 32},
                "logx": {"type": "boolean"},
                "name": {"type": "string"},
            },
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        spectral: SpectralResult = inputs["spectral"]
        signal_id = str(spectral.metadata.get("signal_id", ""))
        method_value = str(getattr(spectral, "method", "welch"))
        method = "DPSS" if method_value.startswith("multitaper") else "Welch"
        channels = list(spectral.ch_names[: int(params.get("max_channels", 8))])
        max_freq = float(spectral.freqs[-1]) if len(spectral.freqs) else 60.0
        modality = spectral.metadata.get("modality", "")
        limit = spectral.metadata.get("band_hz", [20., 450.])[1] if modality == "EMG" else 60.
        display_max = min(limit, max_freq)
        unit = _units(spectral.metadata.get("units"))
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, ch in enumerate(channels):
            positive = np.ma.masked_less_equal(spectral.psd[i], 0)
            ax.semilogy(spectral.freqs, positive, lw=1, label=ch)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(f"PSD ({unit}²/Hz)")
        ax.set_xlim(0, display_max)
        ax.set_title(f"{method} PSD  /  {signal_id}", loc="left")
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1,1))
        fig.tight_layout()
        channel_text = ", ".join(channels)
        range_text = f"显示 0–{display_max:g} Hz"
        if max_freq > display_max + 1e-9:
            range_text += f"（频率轴至 {max_freq:g} Hz）"
        caption = (
            f"{signal_id} 的 {method} 功率谱；{len(channels)} 个通道（{channel_text}）；"
            f"{range_text}；单位 {unit}²/Hz；每通道一条曲线"
        )
        return ModuleResult(
            outputs={
                "figure": _save(
                    ctx,
                    fig,
                    f"psd_{params.get('name', 'signal')}",
                    caption,
                    "psd",
                    {
                        "signal_ids": [signal_id],
                        "method": method,
                        "modality": modality,
                        "channels": channels,
                        "display_range_hz": [0.0, display_max],
                        "spectral_range_hz": [0.0, max_freq],
                        "units": unit,
                    },
                )
            }
        )


@register("viz.topomap")
class Topomap(BaseCapability):
    spec = CapabilitySpec(
        name="viz.topomap",
        version="1.0.0",
        title="地形图",
        description="已知电极的频带功率示意，不做空间插值。",
        stage="viz",
        modalities=("EEG", "ANY"),
        input_ports={"spectral": PortSpec("spectral", "spectral", True, "频谱结果")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {
                "band": {"type": "string"},
                "title": {"type": "string"},
                "name": {"type": "string"},
            },
            "required": ["band"],
            "additionalProperties": False,
        },
        limitations=["仅支持内置 10-20 子集；自定义导联需提供 montage"],
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        spectral: SpectralResult = inputs["spectral"]
        band = params["band"]
        if band not in spectral.band_power:
            raise SkipStep(f"band '{band}' is not available in spectral result")
        values = np.asarray(spectral.band_power[band], dtype=np.float64)
        known = {ch.upper().strip(): float(v) for ch,v in zip(spectral.ch_names, values)
                 if ch.upper().strip() in POSITIONS and np.isfinite(v)}
        if len(known)<3 or max(known.values())<=0 or min(known.values())<0:
            raise SkipStep("requires three mapped electrodes with valid band power")
        fig, ax = plt.subplots(figsize=(5.4,4.6))
        electrode_panel(ax, list(known), list(known.values()), max(known.values()), POSITIONS)
        sid = str(spectral.metadata.get("signal_id", ""))
        method_value = str(getattr(spectral, "method", "welch"))
        method = "DPSS" if method_value.startswith("multitaper") else "Welch"
        bands = spectral.metadata.get("bands") or {}
        band_hz = bands.get(band)
        if not (
            isinstance(band_hz, (list, tuple))
            and len(band_hz) == 2
            and float(band_hz[0]) < float(band_hz[1])
        ):
            band_hz = None
        band_text = (
            f"{band} [{float(band_hz[0]):g}, {float(band_hz[1]):g}) Hz"
            if band_hz
            else f"{band} 频带"
        )
        unit = _units(spectral.metadata.get("units"))
        ax.set_title(
            f"{band_text} · {method} · {len(known)} 电极",
            loc="left",
            fontsize=11,
        )
        cbar = fig.colorbar(ax.collections[0], ax=ax, fraction=.05, pad=.02)
        cbar.set_label(f"功率 ({unit}²)", fontsize=9)
        cbar.ax.tick_params(labelsize=9)
        caption = (
            f"{sid} 的 {method} {band_text} 频带功率；仅显示 {len(known)} 个已知位置的电极"
            f"（{', '.join(known)}）；电极坐标为示意图、未做空间插值；"
            f"本图独立色标 0–{max(known.values()):g} {unit}²，不与其他图共用色标"
        )
        if band_hz:
            grid_source = "DPSS 网格含" if method == "DPSS" else "频率网格含"
            caption += (
                f"；积分区间 {band_text} 包含 {float(band_hz[0]):g} Hz、"
                f"不包含 {float(band_hz[1]):g} Hz（{grid_source} "
                f"{float(band_hz[1]):g} Hz，但该端点不进入积分）"
            )
        return ModuleResult(
            outputs={
                "figure": _save(
                    ctx,
                    fig,
                    f"topomap_{band}_{params.get('name', 'signal')}",
                    caption,
                    "topomap",
                    {
                        "signal_ids": [sid],
                        "method": method,
                        "band": band,
                        "band_hz": list(band_hz) if band_hz else None,
                        "channels": list(known),
                        "units": unit,
                        "independent_color_scale": True,
                        "interpolation": "none",
                    },
                )
            }
        )


@register("viz.connectivity")
class ConnectivityPlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.connectivity",
        version="1.0.0",
        title="连接矩阵图",
        description="通道 x 通道连接矩阵热图。",
        stage="viz",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"connectivity": PortSpec("connectivity", "connectivity", True, "连接结果")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        result: ConnectivityResult = inputs["connectivity"]
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(result.matrix, cmap="viridis", vmin=0, vmax=max(1e-9, float(np.nanmax(result.matrix))))
        ax.set_xticks(range(len(result.ch_names)))
        ax.set_yticks(range(len(result.ch_names)))
        ax.set_xticklabels(result.ch_names, rotation=90, fontsize=7)
        ax.set_yticklabels(result.ch_names, fontsize=7)
        ax.set_title(params.get("title", f"{result.method.upper()} {result.band or ''}"))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        return ModuleResult(outputs={"figure": _save(ctx, fig, "connectivity", "功能连接矩阵", "connectivity")})


@register("viz.causal")
class CausalPlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.causal",
        version="1.0.0",
        title="因果矩阵图",
        description="target x source 的因果强度热图。",
        stage="viz",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"causal": PortSpec("causal", "causal", True, "因果结果")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        result: CausalResult = inputs["causal"]
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        im = ax.imshow(result.matrix, cmap="magma")
        ax.set_xticks(range(len(result.ch_names)))
        ax.set_yticks(range(len(result.ch_names)))
        ax.set_xticklabels(result.ch_names, fontsize=8)
        ax.set_yticklabels(result.ch_names, fontsize=8)
        ax.set_xlabel("source")
        ax.set_ylabel("target")
        for i in range(result.matrix.shape[0]):
            for j in range(result.matrix.shape[1]):
                ax.text(j, i, f"{result.matrix[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w")
        ax.set_title(params.get("title", f"{result.method} causality"))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        return ModuleResult(outputs={"figure": _save(ctx, fig, "causal", "Granger 因果矩阵", "causal")})


@register("viz.confusion")
class ConfusionPlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.confusion",
        version="1.0.0",
        title="混淆矩阵",
        description="分类模型的混淆矩阵热图。",
        stage="viz",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"model": PortSpec("model", "model", True, "模型结果")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        model: ModelResult = inputs["model"]
        if model.confusion_matrix is None:
            raise SkipStep("model has no confusion matrix")
        cm = np.asarray(model.confusion_matrix)
        fig, ax = plt.subplots(figsize=(4.6, 4))
        im = ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center")
        ax.set_xticks(range(len(model.classes)))
        ax.set_yticks(range(len(model.classes)))
        ax.set_xticklabels(model.classes)
        ax.set_yticklabels(model.classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(params.get("title", f"{model.model_name} confusion matrix"))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        return ModuleResult(outputs={"figure": _save(ctx, fig, "confusion", "分类混淆矩阵", "confusion")})


@register("viz.feature_importance")
class FeatureImportancePlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.feature_importance",
        version="1.0.0",
        title="特征重要性",
        description="模型特征重要性条形图。",
        stage="viz",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"model": PortSpec("model", "model", True, "模型结果")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {"top_n": {"type": "integer", "minimum": 1, "maximum": 50}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        model: ModelResult = inputs["model"]
        if not model.feature_importance:
            raise SkipStep("model has no feature importance")
        items = sorted(model.feature_importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[: int(params.get("top_n", 15))]
        labels = [k for k, _ in items][::-1]
        values = [v for _, v in items][::-1]
        fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(labels))))
        ax.barh(labels, values, color="#3b6ea5")
        ax.set_xlabel("Importance")
        ax.set_title("Top feature importance")
        fig.tight_layout()
        return ModuleResult(outputs={"figure": _save(ctx, fig, "feature_importance", "特征重要性排序", "importance")})


@register("viz.feature_scatter")
class FeatureScatter(BaseCapability):
    spec = CapabilitySpec(
        name="viz.feature_scatter",
        version="1.0.0",
        title="特征散点图",
        description="二维特征空间散点，按标签着色。",
        stage="viz",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "至少两列特征")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = inputs["features"]
        if features.X.shape[1] < 2:
            raise SkipStep("need at least two feature columns")
        fig, ax = plt.subplots(figsize=(5, 4))
        if features.y is None:
            ax.scatter(features.X[:, 0], features.X[:, 1], s=18)
        else:
            for label in np.unique(features.y):
                mask = np.asarray(features.y) == label
                ax.scatter(features.X[mask, 0], features.X[mask, 1], s=18, label=str(label))
            ax.legend(fontsize=8)
        ax.set_xlabel(features.feature_names[0])
        ax.set_ylabel(features.feature_names[1])
        ax.set_title(params.get("title", "Feature space"))
        fig.tight_layout()
        return ModuleResult(outputs={"figure": _save(ctx, fig, "feature_scatter", "特征空间二维投影", "scatter")})


@register("viz.fatigue")
class FatiguePlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.fatigue",
        version="1.0.0",
        title="疲劳趋势图",
        description="RMS 与中值频率随时间变化。",
        stage="viz",
        modalities=("EMG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "EMG 逐窗特征")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = inputs["features"]
        times = np.asarray(features.metadata.get("window_times_s", np.arange(features.X.shape[0])))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
        channel_colors = {
            "VL": PALETTE["blue_main"],
            "BF": PALETTE["teal"],
            "TA": PALETTE["violet"],
            "LG": PALETTE["neutral_mid"],
        }
        for name in features.feature_names:
            channel = name.split("_", 1)[0]
            color = channel_colors.get(channel, PALETTE["neutral_dark"])
            if name.endswith("_rms"):
                axes[0].plot(times, features.X[:, features.feature_names.index(name)], label=f"{channel} RMS", color=color, lw=1.2)
            if name.endswith("_median_frequency_hz"):
                axes[1].plot(times, features.X[:, features.feature_names.index(name)], label=f"{channel} MF", color=color, lw=1.2)
        axes[0].set_ylabel(f"RMS ({_units(features.metadata.get('units'))})")
        axes[1].set_ylabel("Median frequency (Hz)")
        for ax in axes:
            ax.set_xlabel("Time (s)")
            ax.legend(fontsize=7)
        task = features.metadata.get("task") or features.metadata.get("signal_id") or "EMG"
        title = params.get("title") or f"EMG fatigue — {task}"
        fig.suptitle(title)
        fig.tight_layout()
        fig_obj = _save(ctx, fig, f"fatigue_{features.metadata.get('signal_id', 'emg')}", f"EMG 疲劳趋势：{task}（RMS 与中值频率）", "fatigue")
        fig_obj.metadata.update({"task": task, "signal_id": features.metadata.get("signal_id", ""),
                                 "signal_ids": [features.metadata.get("signal_id", "")], "modality": "EMG"})
        return ModuleResult(outputs={"figure": fig_obj})


@register("viz.hrv")
class HRVPlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.hrv",
        version="1.0.0",
        title="HRV 图",
        description="RR 间期序列与 HRV 功率谱。",
        stage="viz",
        modalities=("ECG", "ANY"),
        input_ports={"features": PortSpec("features", "features", True, "HRV 特征（含 RR/PSD 元数据）")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        features = inputs["features"]
        rr = np.asarray(features.metadata.get("rr_ms", []), dtype=np.float64)
        times = np.asarray(features.metadata.get("rr_times_s", []), dtype=np.float64)
        freqs = np.asarray(features.metadata.get("psd_freqs", []), dtype=np.float64)
        power = np.asarray(features.metadata.get("psd_power", []), dtype=np.float64)
        if not len(rr) or len(rr) != len(times):
            raise SkipStep("HRV metadata has no usable RR series")
        spectrum = len(freqs) > 1 and len(freqs) == len(power)
        fig, grid = plt.subplots(1, 2 if spectrum else 1, figsize=(10 if spectrum else 6, 3.6), squeeze=False)
        axes = grid[0]
        axes[0].plot(times, rr, marker="o", ms=2, lw=0.6)
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("RR (ms)")
        axes[0].set_title("RR tachogram")
        if spectrum:
            axes[1].plot(freqs, power)
            for name, color, limits in (("lf", "tab:blue", [.04, .15]), ("hf", "tab:orange", [.15, .4])):
                axes[1].axvspan(*features.metadata.get(name, limits), color=color, alpha=0.15, label=name.upper())
            axes[1].set_xlim(0, max(.5, features.metadata.get("hf", [.15, .4])[1]))
            axes[1].set_xlabel("Frequency (Hz)")
            axes[1].set_ylabel("PSD (ms²/Hz)")
            axes[1].legend(fontsize=7)
        fig.suptitle(params.get("title", "HRV") if spectrum else "RR")
        fig.tight_layout()
        sid = str(features.metadata.get("signal_id", ""))
        caption = f"{sid} · RR 间期序列" + ("与心率变异性功率谱" if spectrum else "")
        return ModuleResult(outputs={"figure": _save(ctx, fig, "hrv", caption, "hrv",
                                                     {"signal_ids": [sid], "modality": "ECG"})})


@register("viz.tfr")
class TFRPlot(BaseCapability):
    spec = CapabilitySpec(
        name="viz.tfr",
        version="1.0.0",
        title="时频图",
        description="单通道时频功率热图。",
        stage="viz",
        modalities=("EEG", "EMG", "ECG", "ANY"),
        input_ports={"tfr": PortSpec("tfr", "tfr", True, "时频结果")},
        output_ports={"figure": PortSpec("figure", "figure", True, "PNG 图")},
        params_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}, "channel": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    def run(self, ctx: RunContext, inputs, params) -> ModuleResult:
        tfr: TimeFrequencyResult = inputs["tfr"]
        channel = params.get("channel") or tfr.ch_names[0]
        idx = tfr.ch_names.index(channel) if channel in tfr.ch_names else 0
        fig, ax = plt.subplots(figsize=(7, 4))
        mesh = ax.pcolormesh(tfr.times, tfr.freqs, tfr.power[idx], shading="auto", cmap="RdBu_r")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(params.get("title", f"TFR {channel}"))
        fig.colorbar(mesh, ax=ax, label="Power")
        fig.tight_layout()
        return ModuleResult(outputs={"figure": _save(ctx, fig, "tfr", "时频功率图", "tfr")})
