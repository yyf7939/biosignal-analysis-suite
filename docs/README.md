# BioSignal 使用与开发指南

[项目首页](../README.md) · [安装](../README.md#安装) · [使用流程](../README.md#使用流程) · [实测结果](../README.md#eeg-实测结果)

## 按信号选择指南

每篇指南都按输入格式、基础分析、专项选择、结果复核和工程限制组织。混合记录先按模态检查输入，再核对被试和时钟。

| 信号 | 准备数据 | 选择分析 | 核对结果 |
| --- | --- | --- | --- |
| [脑电 EEG](10-eeg-methods.md) | [电极、参考、事件](10-eeg-methods.md#输入格式) | [ERP、时频、连接与运动想象](10-eeg-methods.md#专项选择) | [ICA、试次数和差值方向](10-eeg-methods.md#结果复核) |
| [肌电 EMG](11-emg-methods.md) | [肌肉、任务、幅值单位](11-emg-methods.md#输入格式) | [激活、疲劳、MVC 与手势识别](11-emg-methods.md#专项选择) | [起点、窗口和频率斜率](11-emg-methods.md#结果复核) |
| [心电 ECG](13-ecg-methods.md) | [导联、采样率、逐搏标注](13-ecg-methods.md#输入格式) | [HRV、形态与逐搏评估](13-ecg-methods.md#专项选择) | [R 峰、间期校正和频谱](13-ecg-methods.md#结果复核) |
| [近红外 fNIRS](12-fnirs-methods.md) | [信号层级、源探与光程](12-fnirs-methods.md#输入格式) | [去噪、任务响应、连接与同步](12-fnirs-methods.md#专项选择) | [换算、有效时长和配对](12-fnirs-methods.md#结果复核) |

## 通用方法

- [格式与读取](05-real-data-and-compliance.md)给出文件、配套标注和时间轴要求。[方法目录](02-method-catalog.md)说明识别与模板选择。
- [学习与融合](../biosig/method_routes/learning/METHODS.md)及[算法比较](08-ml-algorithm-comparison.md)说明标签、分组和训练验证流程。
- [独立统计](18-independent-stats.md)说明如何合并表格与历史特征，具体检验和参数见[统计方法表](../packages/bsstats/METHODS.md)。

## 从输入到交付

1. **选择入口。** [Codex 与 Antigravity](22-codex-antigravity.md) 共用项目技能。[DSH](04-dsh-integration.md) 有独立调用说明。直接使用命令行时，按[请求字段](../schemas/analysis-request.schema.json)准备数据清单。
2. **核对计划。** 在[方法与参数](19-method-routes.md)中查找专项编号，在[计划结构](../schemas/analysis-plan.schema.json)中核对识别结果、处理顺序和参数。
3. **检查结果。** 从运行目录的 `report.html` 查看图表，用[运行清单](../schemas/run-manifest.schema.json)核对每一步的状态。[独立核验](../verification/README.md)说明怎样复算指标，[OpenNeuro 脑电实测](10-eeg-methods.md#实测与复算)说明了输入、质控和复算方法。
4. **继续使用。** 在其他记录上沿用方法时先核对新数据和原分析种子。需要单独运行已选算法时，按[固定流程导出](17-fixed-export.md)检查依赖与可导出的结果。

## 阅读源码

| 要追踪的问题 | 入口 |
| --- | --- |
| 数据如何经过识别、规划、执行和报告 | [总体架构](00-architecture.md) · [能力与源码对应表](07-capability-coverage.md) |
| 哪些规则改变了计划，如何核对版本 | [规则管理](01-rule-governance.md) · [运行溯源](09-provenance-and-release.md) |
| 如何区分流程检查与数值核验 | [科学核验设计](scientific-validation.md) · [核验工具](../verification/README.md) |
