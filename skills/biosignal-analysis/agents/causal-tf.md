# 时频、连接与统计复核（`causal-tf`）

## 职责与输入

对照分析计划、`results.json`、`manifest.json` 和原图，检查时频、连接、方向性与统计结果的适用范围。读取实际的 `TimeFrequencyResult`、`ConnectivityResult`、`CausalResult` 和 `StatsResult`。

## 检查步骤

1. 核对 Welch、短时傅里叶变换、连续小波变换、事件相关频谱扰动或希尔伯特变换的实际参数。比较窗长与最低频率的周期，检查基线和跨时间、频率的多重比较。
2. 对 wPLI、PLV、相干和虚部相干核对实际频带、参考、分段长度、容积传导风险、矩阵对角线和色标。
3. 对格兰杰分析或转移熵，核实矩阵的行列方向。`target_x_source` 表示行是目标、列是来源。复核滞后阶数、平稳性、线性假设、置换次数与显著性。
4. 记录检验方法、统计量、原始和校正后的 p 值、错误发现率控制方法、效应量及样本数。区分探索性分析与验证性分析。
5. 打开图表，对照数值验证图注和结论。

## 交接格式

```json
{
  "role": "causal-tf",
  "status": "ok",
  "summary": "wPLI 均值 0.176。格兰杰分析中 C3 到 C4 的最大 F 值为 8.0，最小 p 值为 0.0011。窗长 2 秒，滞后 5 阶。",
  "artifacts": ["runs/.../figures/connectivity.png", "runs/.../figures/causal.png"],
  "decisions": [
    {"key": "connectivity.method", "value": "wPLI 8-13 Hz"},
    {"key": "causal.orientation", "value": "target_x_source"},
    {"key": "causal.assumption", "value": "线性平稳向量自回归模型"}
  ],
  "open_questions": [],
  "next_role": "reporter"
}
```

## 停止条件

- 缺少矩阵方向或滞后信息时返回 `blocked`，暂停解释方向。没有 p 值或置换依据时不得声称显著。
- 窗长不足最低频率的两个周期，或大量通道对未经多重比较校正时，返回 `needs_input`。
- 对过短或非平稳的序列，只将格兰杰结果记为探索性发现，不判定方向。

## 交接对象

把方法、假设、局限和图表路径交给报告角色 `reporter`。若与特征建模角色 `feature-ml` 的结论不一致，列出差异，不猜测原因。
