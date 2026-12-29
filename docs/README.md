# BioSignal 文档导航

从[安装与使用流程](../README.md)开始。按输入类型选择分析方法，再核对计划和输出。

## 分析流程

| 环节 | 文档 |
| --- | --- |
| 准备数据 | [信号格式与读取](05-real-data-and-compliance.md) · [fNIRS 输入](11-fnirs-input.md) · [请求字段](../schemas/analysis-request.schema.json) |
| 选择方法 | [方法目录](02-method-catalog.md) · [专项分析与参数](19-method-routes.md) · [机器学习算法比较](08-ml-algorithm-comparison.md) |
| 处理 fNIRS | [基础分析](12-fnirs-methods.md) · [进阶配置](13-fnirs-advanced.md) · [任务响应](14-fnirs-task.md) · [功能连接](15-fnirs-network.md) · [跨记录分析](16-fnirs-group.md) |
| 统计与导出 | [独立统计](18-independent-stats.md) · [固定流程导出](17-fixed-export.md) |
| 核对结果 | [独立核验](../verification/README.md) · [运行记录与来源追踪](09-provenance-and-release.md) |

## 工程结构

- [总体架构](00-architecture.md)介绍从信号读取、计划生成到结果保存的调用关系。
- [能力与源码对应表](07-capability-coverage.md)按分析步骤定位实现文件。
- [规则管理](01-rule-governance.md)说明规则版本、校验、启用与回滚流程。
- [DSH 集成](04-dsh-integration.md)说明如何从 DSH 调用分析流程。
