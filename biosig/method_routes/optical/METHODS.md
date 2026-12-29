# fNIRS 专项入口对照

23 项均沿用 `biosig/fnirs_options.py` 解析和规划，通过 `capabilities/fnirs_advanced.py` 注册与分派。请求用 `metadata.fnirs_advanced` 中的短编号，或 `intent_hints` 中的完整 `fnirs.*` 编号。混合模态的文字请求请明确写出 fNIRS。相同名称的表格统计及电信号分析有各自入口。

例如只做短通道校正及动态连接，可提供以下请求片段。

```json
{
  "metadata": {
    "analysis_mode": "only",
    "fnirs_advanced": {
      "short": {},
      "dynamic": {"band": [0.01, 0.1], "window_s": 100, "step_s": 10}
    }
  }
}
```

下表为专项参数，另可用 `channels` 指定不重复的光学通道名。所有方法输出 `result`，校正方法另输出 `signal`。启用多种校正时按表中前五行顺序串联，后续方法读取校正后的信号。校正失败会标记未交付并阻止依赖分析。

| 能力 | 操作与主要限制 | 专项参数 |
| --- | --- | --- |
| `fnirs.tddr` | 时间导数分布修复，需要连续有效片段 | 无 |
| `fnirs.wavelet` | 小波校正，最低片段长度取决于分解层数 | levels, iqr |
| `fnirs.spline` | 样条校正 | threshold |
| `fnirs.short` | 短通道回归，无法唯一匹配同类型参照时需指定映射 | mapping |
| `fnirs.physio` | 生理回归，需要记录的 physio 参照 | regressors |
| `fnirs.block` | 事件分块平均，核对刺激前后窗 | conditions, baseline, response |
| `fnirs.glm` | 任务一般线性模型，推断默认关闭 | conditions, contrasts, inference, hac_lags, hrf_duration |
| `fnirs.roi` | ROI 均值与时间序列，区域内部通道类型须一致 | regions |
| `fnirs.laterality` | 同类型、无重叠左右区域的全程 RMS 侧化 | regions, left, right |
| `fnirs.registration` | 探头空间配准，至少三对非共线三维标志点 | landmarks, target_mm, frame |
| `fnirs.activation` | 指定条件下刺激前后响应的空间分布 | condition, baseline, response |
| `fnirs.reconstruction` | ΔOD 三维重建，需要与通道对应的灵敏度矩阵及体素坐标 | sensitivity, voxels_mm, regularization |
| `fnirs.alff` | 低频振幅，需要足够的低频周期 | interval, band |
| `fnirs.psd` | 功率谱密度，频带受奈奎斯特频率约束 | interval, band |
| `fnirs.connectivity` | 同组分或同波长通道的 Pearson 相关矩阵 | interval, band |
| `fnirs.coherence` | 频带平均幅值平方相干矩阵 | interval, band |
| `fnirs.dynamic` | 滑窗连接，至少两个完整窗口，不自动增加静态连接 | interval, band, window_s, step_s |
| `fnirs.graph` | 绝对相关阈值无向图，输出度、聚类系数和密度 | interval, band, threshold |
| `fnirs.compare` | 两水平独立或配对比较，推断默认关闭 | field, levels, paired, metric, inference |
| `fnirs.synchrony` | 不同被试的两条同步光学记录，比较同名通道 | lag_s |
| `fnirs.multimodal` | 同一被试的一条 EEG 和一条 fNIRS，计算分窗 EEG 均方根与光学信号均值的相关 | lag_s, eeg_channels |
| `fnirs.classify` | 逻辑回归，按被试留一验证，每类至少两人 | metric |
| `fnirs.regress` | 岭回归，按被试留一验证，数值目标需有变异 | metric |

## 输入与实现位置

基础分析负责读取 SNIRF、CSV、TSV 或 NPZ 后的光学层级。校正与网络分析见 `capabilities/fnirs_network.py`，任务事件见 `fnirs_task.py`，空间方法见 `fnirs_space.py`。重建在未选择校正时可以读取基础步骤输出的 ΔOD，选择校正后只能使用符合重建要求的校正结果。

表中最后五项由 `capabilities/fnirs_group.py` 处理，需要各记录的 `metadata.subject_id`。两种同步分析还需要 `metadata.alignment` 提供 `pair_id`、共同 `clock_id` 和以秒为单位的首样本时间 `start_s`。每对至少十个有效共同窗口。分类和回归需要一致的被试级 `metadata.label` 和至少四名独立被试。多条记录按被试汇总后再留一验证。
