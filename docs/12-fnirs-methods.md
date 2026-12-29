# 连续波近红外 fNIRS 分析指南

先判断记录保存的是光强、光密度还是血红蛋白浓度变化。这个起点决定能完成哪些质量检查和换算。任务响应还要核对事件，功能连接看连续有效时长，跨记录分析则需要被试与时钟信息。

[输入格式](#输入格式) · [基础分析](#基础分析) · [专项选择](#专项选择) · [结果复核](#结果复核) · [工程限制](#工程限制) · [全部指南](README.md)

## 输入格式

| 输入 | 需要核对的内容 |
| --- | --- |
| SNIRF | 每个文件读取一个 `nirs` 组中的一个 `data` 块。检查测量列表、波长索引、时间单位、源探距离与刺激表 |
| CSV、TSV | 每行一个时间点，每列一个测量通道。时间轴严格递增且等间隔，没有时间列时提供 `sfreq`。同名 JSON 可补充光学信息 |
| NPZ | 推荐按通道 × 样本存放 `data`，用 `ch_names` 标明顺序。把光学信息编码为字符串标量 `fnirs_json`，避免对象数组 |

记录的 `modality_hint` 为 `FNIRS`。每条记录只保存一种层级，在 `signals[].metadata.fnirs` 中描述 `kind`、`channels`、参考和处理史。每个通道标明源、探测器及波长或血红蛋白组分。已知的短距通道用 `short` 标记。采集与分析参数的位置见[文件字段](../biosig/method_routes/optical/METHODS.md#文件字段)。

## 基础分析

| 信号层级 | 处理过程 | 可以读到的结果 |
| --- | --- | --- |
| 光强 `intensity` | 标记非正值和可判定的饱和点，以有效光强均值为参考取负常用对数比 | 有效比例、光强波形和光密度变化 ΔOD |
| 光密度 `od` | 保留已有 ΔOD，核对参考、对数底与波长。满足光程条件后再做 MBLL 换算 | 头皮耦合指数 SCI、可解算的 ΔHbO 与 ΔHbR |
| 血红蛋白 `hb` | 直接分析已有组分。同源探、同单位、同参考且同步时，将 ΔHbO 与 ΔHbR 相加 | 各组分变化曲线、描述统计及可派生的 ΔHbT |
| 未确认 `unknown` | 先核对结构、波形和测量说明 | 可确认的通道信息与缺项 |

各层保留原时间轴和无效区间。SCI 在常规滤波前计算，需要同源探对的不同波长、超过 3 Hz 的采样率和至少 10 秒的共同有效片段。

没有已知处理史且所有有效片段均至少 200 秒时，基础流程默认线性去趋势并做 0.01–0.2 Hz 带通。可在请求顶层 `metadata.fnirs` 调整 `bandpass`、`detrend` 和 `dpf`。核对目标频带是否会被上游滤波削弱。

## 专项选择

用 `metadata.fnirs_advanced` 选择方法。事件、短通道或坐标的存在只说明输入可用。选择下表的分析目标可查看相应的参数和计算细节。

| 目标 | 方法编号 | 先检查 |
| --- | --- | --- |
| [去噪](../biosig/method_routes/optical/METHODS.md#去噪) | `tddr`、`wavelet`、`spline`、`short`、`physio` | 有效片段长度、短距参照与辅助信号 |
| [任务响应](../biosig/method_routes/optical/METHODS.md#任务响应) | `block`、`glm` | 条件标签、刺激时钟、基线和响应窗 |
| [空间分析](../biosig/method_routes/optical/METHODS.md#空间分析) | `roi`、`laterality`、`registration`、`activation`、`reconstruction` | 区域成员、坐标系或匹配的前向模型 |
| [频域与网络](../biosig/method_routes/optical/METHODS.md#频域与网络) | `alff`、`psd`、`connectivity`、`coherence`、`dynamic`、`graph` | 频带、共同有效时长和窗口 |
| [跨记录分析](../biosig/method_routes/optical/METHODS.md#跨记录分析) | `compare`、`synchrony`、`multimodal`、`classify`、`regress` | 被试、水平、配对、时钟与标签 |

### 任务响应与跨记录比较

**分块与建模。** `block` 默认取事件前 2 秒作基线、事件后 15 秒作响应窗，按条件等权平均有效试次。`glm` 按条件建立回归量，按 `contrasts` 中的权重计算差异。需要显著性检验时，在该方法内单独启用 `inference`。

**比较与同步。** `compare` 按被试汇总同一水平的多条记录，差值为 `levels` 第一项减第二项。检验开关与 GLM 分开设置。双人同步和 EEG 联合分析都需在记录的 `metadata.alignment` 中提供配对编号、共同时钟和首样本时刻。

## 结果复核

- **先看交付层级。** 对照通道有效比例、缺失区间和输出单位。使用短通道回归时，还要核对参考通道和共同有效样本。
- **再看任务与网络。** 检查各条件剔除数量和响应窗是否重叠。默认 0.01–0.1 Hz 的网络分析需要至少 200 秒连续共同有效数据，不能把间断片段相加。
- **最后核对独立样本。** 检查配对被试和时钟覆盖范围。分类与回归按被试留一验证，至少需要 4 名独立被试，分类每类至少 2 人。

## 工程限制

浓度换算需要至少两个有效波长和可靠的光程。缺少光程时保留 ΔOD，已有单一血红蛋白组分时不能反推其他组分或 SCI。二维布局仅用于展示，三维重建还需与 ΔOD 通道顺序匹配的灵敏度矩阵和体素坐标。

[光程与质量阈值](../biosig/method_routes/optical/METHODS.md#质量与换算) · [专项参数索引](../biosig/method_routes/optical/METHODS.md#参数索引) · [复用与变更](../biosig/method_routes/optical/METHODS.md#复用与变更)
