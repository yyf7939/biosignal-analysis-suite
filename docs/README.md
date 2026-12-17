# 文档索引

| 文档 | 内容 | 适合谁 |
|---|---|---|
| [00-architecture.md](00-architecture.md) | 模块清单、流程图、逐模块 IO/依赖、端到端调用链、自更新机制、验收对照 | 架构评审/实现者 |
| [01-rule-governance.md](01-rule-governance.md) | 规则格式、状态机、校验/评估/审批、冲突、灰度、回滚、审计、运维 | 规则维护者/评审者 |
| [02-method-catalog.md](02-method-catalog.md) | 模态识别公式、意图/模板矩阵、默认参数、方法假设、泄漏政策 | 方法学审阅者/分析者 |
| [03-end-to-end.md](03-end-to-end.md) | 可直接复现的命令、预期输出、实际指标、失败路径、FAQ | 首次运行/验收者 |
| [04-dsh-integration.md](04-dsh-integration.md) | skill 安装、触发条件、6 个 agent 角色、handoff、规则协议、安全边界 | DSH 使用者/agent 开发者 |
| [05-real-data-and-compliance.md](05-real-data-and-compliance.md) | BIDS/EDF/BDF/WFDB、COBIDAS、TRIPOD+AI、AAMI、可解释性、依赖取舍 | 真实数据/合规/验收 |
| [06-prompt-template.md](06-prompt-template.md) | 真实多模态生理信号端到端分析的可复制提示词模板 | DSH 使用者/agent |
| [07-capability-coverage.md](07-capability-coverage.md) | 81 个能力到实现文件/类/文件职责的逐条映射 | 架构评审/实现者 |
| [08-ml-algorithm-comparison.md](08-ml-algorithm-comparison.md) | 十种 ML 算法、任务自动判定、预处理选优、对比图表 | 方法学/ML 实现者 |
| [09-provenance-and-release.md](09-provenance-and-release.md) | Git 安全基线、数据/模型边界、provenance 字段方案、CI/发布检查 | 发布/合规/工程负责人 |

推荐阅读顺序：

1. 先读 `README.md` 的快速开始；
2. 跑 `python -m biosig demo`；
3. 读 `00-architecture.md` 第 1–4 节；
4. 读 `03-end-to-end.md` 对照实际产物；
5. 要做规则变更时读 `01-rule-governance.md`；
6. 要评估方法选择时读 `02-method-catalog.md`。
7. 准备提交或发布时读 `09-provenance-and-release.md`。
