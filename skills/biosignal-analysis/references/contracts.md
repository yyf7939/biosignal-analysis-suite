# 数据与模块契约

模块间共享的数据类型定义在 `biosig/contracts.py`。只要保持 `CapabilitySpec` 及输入、输出端口和数据类型不变，就可以调整模块内部实现。

## 信号（Signal）

```python
Signal(
  data: np.ndarray,      # 通道 × 采样点，类型为 float64
  sfreq: float,
  ch_names: list[str],
  units: "uV" | "mV" | "V",
  modality: "EEG" | "EMG" | "ECG" | "FNIRS" | "UNKNOWN",
  signal_id: str,
  events: list[Event],
  metadata: dict,
)
```

约束条件

- `data.ndim == 2`。
- `len(ch_names) == data.shape[0]`。
- `sfreq > 0`。
- 必须显式标注单位。系统不会隐式转换单位。

## 试次分段（Epochs）

```python
Epochs(
  data: np.ndarray,      # 试次 × 通道 × 时间采样点
  times: np.ndarray,
  sfreq: float,
  ch_names: list[str],
  labels: np.ndarray | None,
  sample_ids: list[str],
  modality: str,
  metadata: dict,
)
```

## 特征集（FeatureSet）

```python
FeatureSet(
  X: np.ndarray,          # 样本 × 特征
  feature_names: list[str],
  y: np.ndarray | None,
  groups: np.ndarray | None,   # 供 GroupKFold 使用的受试者或组别 ID
  sample_ids: list[str],
  modality: str,
  metadata: dict,
)
```

## 结果类型

| 结果类型 | 主要内容 | 对应字段 |
|---|---|---|
| `QualityReport` | 质量指标、坏道、告警与异常片段 | `metrics`、`bad_channels`、`flags`、`segments` |
| `SpectralResult` | 频率、功率谱密度与频带功率 | `freqs`、`psd`、`ch_names`、`method`、`band_power` |
| `TimeFrequencyResult` | 时频功率、时间轴与基线 | `power`、`freqs`、`times`、`ch_names`、`method`、`baseline` |
| `ConnectivityResult` | 连接矩阵、频带与显著性 | `matrix`、`ch_names`、`method`、`band`、`pvalues` |
| `CausalResult` | 有向矩阵、滞后与行列方向 | `matrix`、`ch_names`、`method`、`pvalues`、`lag`、`metadata.matrix_orientation` |
| `StatsResult` | 检验统计量、校正前后的 p 值与效应量 | `test`、`statistic`、`pvalue`、`corrected_pvalue`、`effect_size`、`per_feature` |
| `ModelResult` | 模型、交叉验证、预测与特征重要性 | `task`、`model_name`、`backend`、`metrics`、`cv_folds`、`predictions`、`probabilities`、`confusion_matrix`、`feature_importance` |
| `Figure` | 图像路径、图注与类型 | `path`、`caption`、`kind` |
| `ReportResult` | 报告路径、标题与章节 | `markdown_path`、`html_path`、`title`、`sections` |

## 输入与输出端口

`PortSpec.kind` 的可选值

`signal | epochs | features | quality | spectral | tfr | connectivity | causal | model | stats | figure | report | bundle | any`

能力声明示例

```python
CapabilitySpec(
  name="filter.bandpass",
  version="1.0.0",
  title="带通滤波",
  description="...",
  stage="filter",
  modalities=("EEG", "EMG", "ECG", "ANY"),
  input_ports={"signal": PortSpec("signal", "signal", True, "...")},
  output_ports={"signal": PortSpec("signal", "signal", True, "...")},
  params_schema={...},
  deterministic=True,
  cost="low",
  limitations=[...],
)
```

## 分析计划

```json
{
  "plan_id": "plan_...",
  "request_id": "...",
  "identification": {"streams": [{"signal_id": "eeg01", "primary": "EEG", "confidence": 0.746}]},
  "intents": {"matches": [{"intent_id": "eeg.motor_imagery", "modality": "EEG"}]},
  "steps": [
    {
      "step_id": "demo_qc_signal_quality_01",
      "capability": "qc.signal_quality",
      "inputs": {"signal": "source:eeg01"},
      "params": {"line_freq": 50.0},
      "reason": "所有模态先做质量评估",
      "optional": false,
      "rule_ids": ["R-GOV-QC-001"]
    }
  ],
  "outputs": {"report": "demo_report_export_37.report"},
  "ruleset_version": "2026.12.14.2",
  "ruleset_hash": "sha256:...",
  "rule_trace": [],
  "warnings": []
}
```

输入引用格式

- `source:<signal_id>` 引用原始信号。
- `<step_id>.<port>` 引用前序步骤的输出。

分析计划由方法选择器生成。请通过请求、规则或模板调整计划，避免直接编辑生成的计划文件。

## 运行前预览

`plan --json` 使用 `metadata.analysis_preview`。`reuse --check-only --json` 使用顶层 `analysis_preview`。新请求可在 `metadata.analysis_mode` 指定 `full` 或 `only`，分别表示完整基础加点名专项，以及仅指定项目和必要依赖。

| 预览字段 | 核对点 |
| --- | --- |
| `seed`、`version`、`parent_seed` | 拟运行的分析种子及继承来源。预览不会注册新种子 |
| `methods` | 根据 `scope`、`title`、`algorithm` 逐项告知用户本次分析 |
| `outputs`、`warnings` | 主要输出和已知限制。正式交付以实际成功步骤和产物为准 |
| `added`、`removed`、`parameter_changes` | 区分方法增删和参数变化。相同方案换数据时不要求重新确认方法 |
| `requires_confirmation`、`confirmation_token` | 首次分析或增删方法时，先得到用户对本次清单的明确确认，再将计划确认码传给 `--confirm-plan` |

`label_alignment.confirmation_token` 单独用于标签偏差核对，不能替代计划确认码。预检有错误或输入变化时先重新核对。运行目录内的模型信任仍由本次命令显式指定。

## 运行清单

`manifest.json` 包含以下内容。

- 分析请求和计划，以及各步骤的状态、耗时、错误、警告、指标和输出。
- 产物映射。
- 执行状态 `status`，例如 `success`、`failed`。
- 交付状态 `delivery_status`（`complete`、`partial`、`incomplete`）及原因 `delivery_reasons`。
- 输出 `outputs`，记录名称与 `step.port` 的对应关系。
- 运行环境，包括 Python、NumPy、SciPy、scikit-learn 和 Matplotlib。
- 规则集版本及哈希。
- 运行溯源信息及 `provenance_sha256`。
- 备注。

步骤状态包括 `pending`、`running`、`success`、`skipped`、`failed`。

大数组单独保存到 `blobs/<sha256>.npy`，相同内容只保存一份。JSON 中的 `__array_ref__` 记录相对路径、数据类型、形状、大小及 SHA-256。`run_state.json` 保存原子写入的检查点和 `--resume` 所需的信息。查看正式交付结果请读 `manifest.json` 和 `results.json`，不要从检查点摘要重建输出。

`qc_record_index.json` 是配对和多记录任务的逐记录质控索引，包含实际估计器的完整频率轴、PSD 和频带功率引用，以及质控标记、指标、电极位置、配对信息和来源步骤 ID。可选的逐记录功率谱和电极地形图由 `qc_figure_index.json` 单独索引。正文的 `figure_index.json` 只列正文图。运行结束后可用 `biosig qc-figures --from-run ... --out ... --mode all` 导出完整质控图，省略 `--mode all` 时按异常记录复核模式导出。

## 扩展能力

```python
from biosig.capabilities.util import BaseCapability
from biosig.contracts import CapabilitySpec, PortSpec, ModuleResult
from biosig.registry import register

@register("feature.my_feature")
class MyFeature(BaseCapability):
    spec = CapabilitySpec(...)

    def run(self, ctx, inputs, params):
        ...
        return ModuleResult(outputs={"features": fs})
```

实现后，将该能力加入模板，或通过规则要求执行该能力。编排器无需改动。

## 版本管理

- `CapabilitySpec.version` 使用语义化版本号，并写入运行清单。
- 计划固定规则集版本及哈希 `ruleset_version/hash`。能力实现的改动按代码变更单独审查和复测。
