# 可选 EEG 分析

在 `metadata.eeg_optional.<name>` 中配置参数。新请求明确点名方法时，规划器也会识别名称。DPSS 可使用默认值，ITPC、DFA 和 max-T 必须补齐下列参数。配置无效时，计划或命令行检查失败并返回 `1`。配置有效但输入不足时，仍会生成报告并列明未交付原因，`--require-complete` 返回 `2`。

```json
{
  "metadata": {
    "eeg_optional": {
      "itpc": {
        "freqs_hz": [8, 10, 12],
        "n_cycles": 5,
        "n_resamples": 100,
        "epoch_tmin_s": -0.2,
        "epoch_tmax_s": 0.8
      },
      "dfa": {"band_hz": [8, 13], "scales_s": [0.05, 0.1, 0.2]},
      "multitaper": {"nw": 3, "k": 5, "nperseg": 256},
      "max_t": {
        "contrast": ["background", "arithmetic"],
        "bands": ["alpha", "beta"],
        "n_permutations": 4096
      }
    }
  }
}
```

## `itpc`

- 需要真实事件锁定的试次及条件标签。没有标签且仅使用 `window_s` 的固定滑窗（没有 `tmin/tmax`）不能代替事件试次。
- 必须显式指定 `freqs_hz`。频率严格递增，且低于奈奎斯特频率。`n_cycles` 默认为 5，`n_resamples` 默认为 100。
- `epoch_tmin_s` 和 `epoch_tmax_s` 可选。省略时，计划器复用已登记的 `metadata.epoch`，或使用标准事件分段窗口。
- 单条件至少有两个有效试次，结果用于描述。多条件按最少的有效试次数平衡样本，每个条件使用由 `ctx.seed` 派生的独立随机数流。
- 报告列出实际试次和频率范围、各条件的总试次／有效试次／抽样试次、上游实际使用的基线、ITPC／ERP／功率解释及 Morlet 的 3σ 边缘规则。解释限定在有效掩膜之内，两端 3σ 边缘内的数据不作解读。
- ERP 是实际输入试次的均值，保留上游已有的基线校正。Morlet 功率不额外做时频基线归一化。本方法不输出 p 值或条件差异推断。
- 至少一个条件可展示时，报告从保存的数组中生成一张三联图，展示同一通道和同一频率点的 ITPC、ERP 及未经时频基线归一化的 Morlet 功率。优先选择 Cz，否则使用首个有可展示数据的通道。以所请求频率的中位数映射到实际计算网格，选择不取决于效应大小。
- 完整数组通过常规产物机制保存，报告仅显示摘要表。

## `dfa`

- 计划器依次插入使用 `band_hz` 的 `filter.bandpass`、`tf.hilbert` 和 `feature.dfa`。`feature.dfa` 接收上游包络，避免重复滤波或重新提取包络。
- `scales_s` 必须严格递增。参与拟合的每个尺度至少需要两个无重叠窗口。报告列出实际频带、可用尺度、每通道的 α 和 R²、各尺度对应的采样点数及窗口数。
- 结果用于描述，不提供 p 值、因果解释或临床解释。

## `multitaper`

- 显式选用时，请求中的静态 `tf.welch` 步骤替换为 `tf.multitaper`，沿用原频谱端口。现有 PSD、质控和报告继续读取该端口，报告将估计方法标为 DPSS。
- `dpss` 可作为 `multitaper` 的别名，同一请求只填写其一。
- `nw` 默认 3，`k` 默认 5，`nperseg` 可选。报告显示实际段长、采样率、NW/K、频率范围和单位。
- 配对分析的两种条件使用一致的采样率与实际窗口长度。无法建立共同频率轴时，计划器拒绝替换为 DPSS。

## `max_t`

- `stats.max_t` 从已产出的 `SpectralResult` 中读取实际频谱结果。必须显式指定 `contrast`、`bands` 和 `n_permutations`。
- 每条信号必须带有 `metadata.subject_id` 和 `metadata.task`。两个对比条件下，每位受试者每个条件须恰有一条独立的 EEG 记录。至少需要两个完整配对。
- 报告展示对比、频带检验族、配对表、穷举或蒙特卡洛方法、实际 t 值、原始 p 值、max-T 校正 p 值、效应、效应量及配对数。
- 效应与 t 统计量按**目标条件减基线条件**的方向报告。请求的 `[baseline, target]` 排列用于配置。
- 明确启用配对比较后，`paired_spectral` 节单独报告描述统计，包括均值、标准差和**心算减背景**的差值。max-T 推断在独立章节展示。

## 验证命令

在项目根目录运行。首个请求依赖 `examples/data/eeg_motor_imagery.npz`，可先用 `python -m biosig demo --regenerate` 生成合成输入，看到清单后停止，无需执行多模态示例。`confirmed_run.py` 会先展示新分析清单，输入 `yes` 后才开始计算。

```powershell
python -m unittest -v tests.test_eeg_optional_tf tests.test_eeg_optional_stats
python -m unittest -v tests.test_eeg_optional_integration
python -m biosig plan --request examples/eeg_optional_request.json --json
python examples/confirmed_run.py --request examples/eeg_optional_request.json --out runs/eeg_optional_example

# 可复现的配对 max-T 请求，脚本会生成 NPZ 输入
python examples/eeg_optional_paired_demo.py --out runs/eeg_optional_paired_demo --force
python examples/confirmed_run.py --request runs/eeg_optional_paired_demo/request.json --out runs/eeg_optional_paired_demo/run
```
