# 公共专项方法

适用于 EEG、EMG、ECG。将所需方法的键与参数对象放入 `metadata.signal_methods`。系统先检查信号质量，再按信号类型完成常规预处理，最后执行所选方法。

| 方法 | 终端能力 | 参数示例 | 执行条件 |
| --- | --- | --- | --- |
| 去趋势 `detrend` | `preprocess.detrend` | `{"type":"linear"}` | 逐通道去线性趋势，设为 `constant` 时只去除均值。 |
| 带阻滤波 `bandstop` | `filter.bandstop` | `{"l_freq":28,"h_freq":32,"order":4}` | 频率为 Hz，必须满足 `0 < l_freq < h_freq ≤ 0.49 × 采样率`。应核对常规预处理带通范围。 |
| 单位换算 `scale` | `preprocess.scale` | `{"to_unit":"uV"}` | 仅支持 `uV`、`mV`、`V`。单独运行，避免后续阈值继续使用原始单位。 |
| 重采样 `resample` | `preprocess.resample` | `{"target_sfreq":128}` | 整赫兹多相重采样。目标采样率 1–20000 Hz 且低于原采样率的两倍。底层按整赫兹计算比例，非整数采样率会被拒绝。 |
| 线性判别分析 `lda` | `reduce.lda` | `{"exploratory":true,"n_components":1}` | 基于事件分段的时域特征，用全部带标签样本拟合。至少两类有效事件，每类至少两个完整试次。输出单独保存，不连接训练或评估。 |
| 合规检查 `compliance` | `report.compliance` | `{"framework":"both"}` | 本次运行仅汇总一次。可单选 `cobidas` 或 `tripod`，也可用 `both` 同时检查两项。缺项需要人工核实，不会因此启动额外分析。 |

## 组合方式

- `detrend` 和 `bandstop` 可与分析方法组合。二者都选择时先去趋势，后带阻。请求顺序不改变该顺序。
- `scale` 和 `resample` 仅支持 `metadata.analysis_mode="only"`，每次只选一项。后续模板在规划阶段仍从原始信号读取单位、采样率和长度，因此暂不串接其他方法。
- LDA 的窗口、基线和标签映射沿用 `metadata.epoch`。必须明确提供 `exploratory=true`。输出具有全样本监督拟合偏差，不能用来报告分类性能。
- 合规清单是简化的报告自查表。COBIDAS MEEG 面向脑电研究，TRIPOD+AI 面向预测模型研究。报告中可核实的内容取自运行结果，采集背景、研究群体和适用性仍需人工复核。
