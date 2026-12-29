# 显式信号方法与提示词

使用 `biosig catalog --routes` 可按实际注册能力列出输入输出、适用模态、参数约束、入口、限制和固定导出说明。目录区分分析入口、依赖及内部汇集、展示步骤。通用统计见 `biosig stats catalog`。源码接通情况和运行验收状态分别记录，当前所有新增路径均待测试。

## 选择与确认

- 需要基础分析加指定专项时使用 `metadata.analysis_mode="full"`。只做点名项目时用 `"only"` 或明确说“只做”。只做仍保留质控、必要预处理和报告。规则建议不授权新专项。
- 新专项使用 `metadata.signal_methods`，参数是按方法编号组织的对象。支持中英文别名、缩写和显式排除。命中方法后仍须满足输入和参数要求。组合时用结构化参数区分方法，任何不清晰的范围先查看预览。
- 例“只做 PLV，不做相干”走原有连接模板。“只做虚部相干”走独立的 `imag_coherence`。“只做 Spearman 相关”使用统计入口并指定观测来源及两列变量。统计 GLM 与光学任务 `fnirs.glm` 要分开指定。
- 先用 `biosig plan --request signals.json --json` 核对各步与限制，再用 `biosig run --request signals.json --confirm-plan <确认标识> --out runs/new`。信号预览、种子、报告均记录所选方法。涉及训练的新增方法还需明确设置 `allow_training:true`。外部模型路径通过 `metadata.external_model_path` 提供，运行时另需 `--trust-model` 指向同一可信文件，确认分析不授权载入模型。
- 当前专项按兼容模态应用。不希望应用到某条兼容记录时，请将该记录排除在本次请求之外。跨记录的域适应和多模态融合按显式信号编号选择。复用种子时不会从种子的标题重新猜测方法。需要新记录标注或外部模型时须重新提供输入。

以下为带两个专项的 EEG 请求结构，文件需替换为本地真实数据。

```json
{
  "request_id":"spectral_review",
  "goal":"只做 STFT 和虚部相干",
  "signals":[{"signal_id":"brain","path":"eeg.edf","modality_hint":"EEG"}],
  "metadata":{
    "analysis_mode":"only",
    "signal_methods":{
      "stft":{"nperseg":256,"noverlap":128},
      "imag_coherence":{"band":[8,13],"window_s":2}
    }
  }
}
```

## 复用与授权

- 外部验证的种子保留特征顺序和类别声明。使用 `reuse` 时通过 `--external-model` 重新指定本地模型。预览只检查声明，执行还需用 `--trust-model` 单独授权同一个文件。种子、标签核验和计划确认都不能授予模型加载权限。
- 若专项包含 `allow_training=true`，复用、追加和复跑仍需确认本次计划。`extend --check-only` 显示新增记录和标签核验对应的确认码。使用 `--confirm-plan` 提交该码。`reproduce` 需要确认时也接受此参数。
- 明确要求 DPSS 或 multitaper 时，未提供参数则使用默认配置。明确排除某项又在结构化参数中启用该项时，请先解决冲突。只询问支持情况、描述历史或提供文件名不会据此启用相应专项。

## 分领域对照

| 分组 | 入口和约束 |
|---|---|
| [脑电与时频](../biosig/method_routes/eeg/METHODS.md) | STFT、CWT、坏道插值、REST、CSD、ASR 和启发式 ICLabel。选择 ASR 或 ICLabel 时跳过常规 ICA 与回归去伪迹 |
| [网络与因果](../biosig/stats_bridge/routes/METHODS.md) | 有向连接、虚部相干、图指标、簇置换、连接显著性、转移熵和探索性因果发现。部分方法是简化估计，不能据此判定因果 |
| [学习与融合](../biosig/method_routes/learning/METHODS.md) | FBCSP、黎曼、增强、域适应、自监督表征、特征或决策融合、外部验证 |
| [肌电与心电](../biosig/method_routes/peripheral/METHODS.md) | MVC、HD-EMG、非线性 HRV、AAMI。AAMI 仅核对已配对的逐搏分类 |
| [公共方法](../biosig/method_routes/common/METHODS.md) | 去趋势、带阻、单位换算、重采样、探索性 LDA、合规检查。单位换算与重采样各自仅支持单独调用 |
| [光学与联合分析](../biosig/method_routes/optical/METHODS.md) | 复用原有 23 项 `metadata.fnirs_advanced` 入口，联合分析按时钟和配对信息核对 |

既有 `metadata.eeg_optional` 仍接受 itpc、dfa、multitaper 和 max_t。ITPC 需提供频率列表，DFA 需提供频段与尺度，max-T 需明确配对对比，不能从文件标签猜测。训练、外部模型及专用输入适配器等存在固定导出限制。最终可导出范围以成功历史的实际依赖和导出预览为准。
