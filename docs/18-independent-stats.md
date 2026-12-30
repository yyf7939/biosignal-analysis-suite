# 独立统计与 BioSignal 集成

独立统计可以直接读取表格，也可以读取已完成运行的特征。通过 `bsstats` 或 `biosig stats` 调用同一统计引擎，单独预览研究设计和样本配对，再确认执行。

## 选择入口

| 数据或目的 | 入口 | 注意事项 |
|---|---|---|
| CSV、TSV、Excel 或内存中的行记录 | `bsstats inspect --request request.json` | 可独立安装，使用 Python 3.11 及以上版本 |
| 刚完成的信号运行或既有成功运行 | `biosig stats inspect --from-run runs/emg01` | 列出可用候选，指定端口后再核对列和摘要 |
| 跨来源匹配、相关、检验和建模 | `biosig stats preview --request request.json` | 人工核对匹配基数、独立被试数、方向及方法 |
| 原始 EEG、EMG、ECG、fNIRS 的专项 | `biosig plan --request signals.json` | 见[信号专项入口](19-method-routes.md) |

从主工程根目录按需安装 `python -m pip install ./packages/bsstats`。安装主程序时不会自动安装统计包。需要全部可选后端时改用 `python -m pip install "./packages/bsstats[all]"`。缺少扩展时按目录给出的依赖准备，禁止以其他估计方法替代。安装与操作流程见[使用指南](../packages/bsstats/README.md)，逐方法用法见[统计方法表](../packages/bsstats/METHODS.md)。

## 已完成运行和当前特征

历史输入只读。用 `run`、`step`、`port` 和 `view` 选取结果，必要时加 `channel` 或 `table_index`。同一份请求中的 `"$current"` 均指向 `--from-run` 显式提供的已完成目录。没有依据文件时间推断“最近一次”的逻辑。结果写到源目录之外的全新路径。

```powershell
biosig stats inspect --from-run runs/emg01
biosig stats inspect --from-run runs/emg01 --request compare.json
biosig stats preview --from-run runs/emg01 --request compare.json
biosig stats run --from-run runs/emg01 --request compare.json --confirm-plan <确认标识> --out stats/comparison01
```

两个入口共用 `run-state/1` 只读解析器。它核对复现摘要、文件、计划、步骤证据及选中检查点，按白名单读取数值或文本数组。仅凭摘要不能重建的历史结果会被拒绝。检查完整性不等于证明数据来源可信。用户应使用可追溯的本地数据。跨运行统计结果不会被作为单次运行的固定算法导出来源。

开发者若已持有内存中的 `FeatureSet`，可将完整特征和逐行标识转为普通观测来源。此入口记录内容摘要，不能替代历史检查点和原始运行的核验凭据。

```python
from biosig.stats_bridge import feature_source
from bsstats import preview

source = feature_source("current", features, identifiers={"subject_id": subject_ids})
plan = preview({
    "sources": [source],
    "design": {"subject": "subject_id"},
    "methods": [{"method": "spearman", "params": {"x": "a", "y": "b"}}],
})
```

该例要求存在 a、b 两列，且一人一行。若同一人有多个时间窗，请明确要研究个体内变化还是跨被试差异，再决定预先分层汇总、筛选或使用重复测量方法。

## 设计与验收顺序

1. 先检查来源和单位，再核对追加（`append`）、关联（`join`）和汇总（`aggregate`）前后的行数，不允许意外多对多扩增。时间键需核对时钟与单位。
2. 显式声明分析层级、被试列和配对关系。配对置换需要同一被试两个条件完整对应。旧能力 `stats.permutation_test` 若选择配对模式（`paired`），须由其上游提供逐行 `FeatureSet.metadata.pair_ids`。
3. 仅在确认明确的统计方案后调用运行。改变输入、方法、参数、后端或输出条件后重新预览。每个方法独立报告状态、估计与警告，部分交付要逐项核对。
4. 获得测试授权后再分别验证独立安装与双入口、数值及边界、信号提示词及旧种子。验收使用隔离的新目录，保留原始记录。
