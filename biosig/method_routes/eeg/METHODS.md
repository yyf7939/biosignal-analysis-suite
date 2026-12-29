# 连续信号与脑电空间处理

每行给出显式选择的方法名、实际能力和方法参数示例。预处理方法返回更新后的连续信号。时频方法输出逐通道功率矩阵，不自动绘图。信号使用常规预处理后的采样率和频带，超出上游滤波通带的谱值需谨慎解释。

| 方法名 | 能力 | 参数示例 | 输入与限制 |
|---|---|---|---|
| bad_channels | preprocess.bad_channels | `{"bad_channels":["F3"],"method":"nearest","neighbors":3}` | EEG 标准电极。省略坏道列表时按标准差比检测，可设 z_limit。手动坏道必须存在，至少保留 3 个有坐标的好道。rbf 不可用时报告最近邻回退。额外输出 report。 |
| rest_reference | preprocess.rest | `{"regularization":0.000001,"n_sources":256}` | EEG 至少 4 个标准位置，模板导联场近似。英文用 REST reference，单独 rest 表示静息态，不选此方法。 |
| asr | artifact.asr | `{"calibration_s":10,"cutoff":5,"window_s":0.5,"overlap":0.5}` | EEG 至少 2 通道，校准取开头，按 2 秒下限和半段长度上限截取，至少 8 个校准点。 |
| iclabel | artifact.iclabel | `{"n_components":4,"threshold":0.6,"max_remove":2,"random_state":42}` | EEG 至少 3 通道。FastICA 后启发式分类，需人工复核。额外输出 labels。未收敛时保留原输入并告警。 |
| csd | preprocess.csd | `{"neighbors":4}` | EEG 至少 4 个标准位置，输出局部表面拉普拉斯近似。 |
| stft | tf.stft | `{"nperseg":256,"noverlap":128}` | EEG、EMG、ECG 连续信号。重叠点数小于实际窗长。 |
| cwt | tf.cwt | `{"freqs":[4,8,12,20],"n_cycles":5}` | EEG、EMG、ECG 连续信号。Morlet 频率以 Hz 计，需递增、小于采样率一半。 |
