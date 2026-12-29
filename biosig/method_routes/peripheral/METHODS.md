# 肌电与心电的显式专项

请求的 `metadata.signal_methods` 使用下表编号。每个专项只读取匹配模态的记录。各分支共享质控、带通和可用的陷波步骤。只需要专项时使用 `metadata.analysis_mode = "only"`。需要参考值、标注或精确参数时请使用结构化请求。

| 编号与提示词 | 能力与输出 | 参数示例 | 输入限制 |
| --- | --- | --- | --- |
| `mvc`，MVC 归一化 | `feature.emg_mvc.signal` | `{"mvc_uv":250}` | EMG 使用同一微伏参考值。V、mV 先经 `preprocess.scale` 转换。其他单位需先核实 |
| `hd_emg`，运动单位分解 | `feature.hd_emg.features` | `{"n_components":4,"spike_sd":3,"random_state":42}` | 至少 3 通道，成分数 2–30 且不超过去均值后的秩。缺省为通道数和 8 中的较小值 |
| `nonlinear_hrv`，非线性 HRV | `feature.hrv.features` | `{"correction":"kubios","rr_min_ms":300,"rr_max_ms":2000}` | 至少 5 个有效 RR 间期，还须满足原 HRV 插值与频谱条件 |
| `aami`，逐搏分类评估 | `feature.aami_input.features` → `ecg.aami_eval.aami` | `{"match_window_ms":150}` | 每条心电记录各自提供已配对的标签。窗口范围 20–500 ms |

MVC 保留极性，按每个采样值除以参考值再乘 100。参考值需要在可比的姿势和电极设置下得到。此入口不从任意通道或时间段估计 MVC。HD-EMG 是 FastICA 加尖峰阈值的简化估计，输出单位数、放电率均值和标准差。秩不足、分解未收敛或产生无效分量时停止该步骤。

非线性 HRV 同时包含时域、频域和 Poincaré 的 `sd1_ms`、`sd2_ms`、`sd1_sd2_ratio`。默认使用 `adaptive_qrs` 检测。可指定 `fs_interp`、`lf`、`hf`、`remove_ectopic`、`correction`、`r_detector`。RR 上下限仅适用于 `kubios` 式局部校正。短记录可能不足以稳定估计频谱。

## 逐搏评价请求示意

下列片段仅说明字段布局，实际时间以每条 ECG 的记录起点为零，单位为秒。

```json
{
  "metadata": {"analysis_mode": "only", "signal_methods": {"aami": {"match_window_ms": 150}}},
  "signals": [{
    "signal_id": "ecg1", "modality_hint": "ECG", "path": "ecg.npz",
    "metadata": {"aami": {
      "reference_labels": ["N", "V", "S"],
      "predicted_labels": ["N", "N", "S"],
      "r_peaks_s": [1.0, 1.8, 2.7],
      "predicted_r_peaks_s": [1.01, 1.84, 2.7]
    }}
  }]
}
```

各数组非空且等长。时间轴严格递增且位于记录内。预测时间可省略，此时预测与参考共用一条 R 峰时间轴。提供预测时间时，逐对检查时间差是否在窗口内，禁止跨行补配。不会从本条 ECG 自动训练预测器。结构化请求缺标注时会报错，纯文字提出 AAMI 而没有任何标注时保留未交付提示。

符号区分大小写。N 组接受 N、L、R、e、j，S 组接受 A、a、J、S，V 组接受 V、E，F 组接受 F，Q 组接受 /、f、Q、?。其余符号需要调用者先明确映射。分母为零的逐类比率未定义。FPR 按 FP/(FP+TN) 计算，总体值按五类一对其余的计数作微平均。此处只评估已配对的逐搏分类，不评估独立检测序列的漏搏或多检，也不代表通过 EC57 基准验证。

## 已有主流程

肌电基础指标及包络沿用 `feature.emg_basic` 和 `tf.hilbert`。疲劳、激活、手势和队列已有专门流程。心电平均心率与基础 HRV 继续使用 `feature.hrv` 的基础模式，边界和形态已有 `feature.ecg_delineation` 与 `feature.ecg_morphology`。这些入口不要求提供 AAMI 标注。
