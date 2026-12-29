# 连续波 fNIRS 输入指南

每条记录只装一种信号层级。原始光强填 `intensity`，光密度变化 ΔOD 填 `od`，血红蛋白浓度变化填 `hb`。单独的 ΔHbO、ΔHbR 或 ΔHbT 可以读入。层级无法确认时填 `unknown`，先检查波形和质量。分析范围见 [基础与进阶分析分级](10-fnirs-analysis-scope.md)。

## CSV 和 TSV

`rest.csv` 和 `rest.json` 放在同一目录。TSV 同样使用去掉扩展名后的同名 JSON。文本用 UTF-8 编码。每行是一个时间点，每列对应一个光学测量。以下数据仅演示格式，四个采样点不足以评价耦合或分析任务响应。

```csv
time,S1_D1_760,S1_D1_850
0.0,1201,1024
0.1,1198,1027
0.2,1200,1021
0.3,1204,1022
```

```json
{
  "kind": "intensity",
  "units": "a.u.",
  "time_unit": "s",
  "channels": [
    {"name": "S1_D1_760", "source": "S1", "detector": "D1", "wavelength_nm": 760, "distance_mm": 30},
    {"name": "S1_D1_850", "source": "S1", "detector": "D1", "wavelength_nm": 850, "distance_mm": 30}
  ],
  "events": [{"onset": 0.1, "duration": 0.1, "label": "example"}],
  "history": []
}
```

- 时间列名使用 `time`、`t`、`timestamp` 或 `time_s`。时间默认以秒计，`time_unit` 可填 `s`、`ms` 或 `us`。时间必须严格递增且均匀采样，发现缺时刻或不规则采样时请先显式对齐。无时间列时提供采样率 `sfreq`（Hz）。
- 表头必须唯一。通道描述的 `name` 与列名对应，可以乱序。如果全都省略 `name`，通道描述必须严格遵循数据列顺序。通道名不会自动产生波长或源探位置。空值、NA、N/A 作为缺失样本保留。
- 事件单独提供，`onset` 是相对第一个样本的秒数，`duration` 是持续秒数。只做事件核验时不触发分块平均或条件比较。不要把触发标记列作为测量通道。
- 本例没有提供光程因子，因此不能据此输出 μM。在获得适用光程信息后，可在记录级 `metadata.fnirs` 补充 `dpf`，或为每个波长指定对应的 `dpf` 或 `pathlength_mm`。不应从示例或相邻记录照抄参数。

### 在分析请求中声明光学信息

以下记录描述用于仅含一列浓度信号的 `hbo.tsv`。格式信息既可放入同名 JSON，也可由请求中每条记录自己的 `metadata.fnirs` 提供。不同来源必须相容。顶层请求的 `metadata.fnirs` 用于算法配置，不代替某一记录的输入说明。

```json
{
  "signal_id": "rest_1",
  "path": "hbo.tsv",
  "modality_hint": "FNIRS",
  "sfreq": 10,
  "units": "uM",
  "metadata": {
    "fnirs": {
      "kind": "hb",
      "channels": [
        {"name": "left_HbO", "source": "S1", "detector": "D1", "chromophore": "HbO"}
      ],
      "reference": "pre_task",
      "history": ["vendor_baseline"]
    }
  }
}
```

## NPZ

使用与表格相同的 JSON 对象，序列化为一个 UTF-8 或 Unicode 字符串标量 `fnirs_json`。推荐 `data` 形状为通道数 × 样本数，`ch_names` 为一维 Unicode 数组。禁止对象数组及 pickle，包括附加成员。

```python
import json
import numpy as np

info = {
    "kind": "od",
    "units": "OD",
    "log_base": "10",
    "channels": [
        {"name": "x", "source": "S1", "detector": "D1", "wavelength_nm": 760},
        {"name": "y", "source": "S1", "detector": "D1", "wavelength_nm": 850},
    ],
}
np.savez("od.npz", data=np.array([[.01, .02, .01], [.03, .02, .02]]),
         sfreq=10., ch_names=np.array(["x", "y"]), fnirs_json=json.dumps(info))
```

采样率可由 `time` 时间向量提供。可用 `events` 字符串保存 JSON 事件数组，也可用等长的 `event_onsets`、`event_labels`、`event_durations`。不同事件源不一致时拒绝覆盖。

## SNIRF

安装本版会同时安装 `h5py>=3.11`。仅在读取 `.snirf` 时导入。单位支持 `dataUnit` 和 `dataTypeUnit`，二者同时存在时须相容。当前读取一个 `nirs` 组中的一个 `data` 数据块。多记录、多数据块或混合层级需先分开。按 [SNIRF 规范](https://github.com/fNIRS/snirf/blob/master/snirf_specification.md) 的字段定义支持以下内容。

- `dataTimeSeries` 为时间点 × 测量通道。读取 `measurementList1` 等逐通道列表或合并的 `measurementLists`。源、探测器与波长索引从 1 开始。通道名由源、探测器和波长或血红蛋白组分构成。
- 接受 `dataType=1` 的连续波光强，及 `dataType=99999` 中标为 `dOD`、`HbO`、`HbR`、`HbT` 的连续信号。其他仪器类型、预计算的任务响应及混合单位数据需先另行处理。
- `time` 支持逐点时间和两元素的起点、采样间隔表示法。按 `metaDataTags/TimeUnit` 换算时间轴。`stim*/data` 的起点、时长按秒解释，起点减去首样本对应的时间原点偏移。保留刺激标签与值。
- 长度单位支持 m、cm 和 mm。3D 探头坐标可用于计算距离及通道中点。二维布局只给示意位置，不推算光程。缺少长度单位时不换算坐标。优先采用明确的实际测量波长，否则按波长索引查探头标称值。
- 读取时拒绝 HDF5 外部链接、软链接、虚拟数据集及外部数据存储。以单一自包含文件交换数据。

## 定量门槛及可选字段

| 字段 | 处理约定 |
|---|---|
| `units` | 光强常用 `a.u.`，ΔOD 用 `OD`。浓度变化的 M、mM、μM、nM 统一到 uM 并记录换算。浓度与长度乘积保留 uM·mm 或 uM·cm，不与 uM 混用。单位缺失标记为 `unknown` |
| `reference` | 记录或通道的参考说明。ΔHbO 与 ΔHbR 必须对应同一源探对、同步、同单位且同参考才可派生 ΔHbT |
| `log_base` | 已有 ΔOD 的对数底数填字符串 `"10"` 或 `"e"`。约定不明时保留 ΔOD，不直接换算浓度 |
| `short` | 布尔值，标记已知的短距离通道。未提供时不按固定距离自动认定 |
| `saturation` | 光强量程上限，按记录或通道提供。未给出时无法作硬件饱和判断 |
| `position_mm` | 通道中点的三维毫米坐标。也可提交 `source_position_mm` 和 `detector_position_mm` 两组三维坐标。二维示意坐标用 `position_2d_mm` |
| `history` | 已执行的处理步骤列表，用于避免重复预处理。不得将已换算的血红蛋白浓度再标成原始光强 |

内存信号通过 `Signal.metadata["fnirs"]` 使用同一通道契约。`biosig.fnirs_io.normalize_fnirs_signal(signal, record=None)` 返回规范化信号及警告，不修改调用方原对象。时间轴、通道对应或层级发生冲突时先修正输入，避免用错误的计量单位继续计算。
