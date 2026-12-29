# 故障排查

## 命令行与运行环境

| 现象 | 原因 | 处理 |
|---|---|---|
| `No module named biosig` | 未在仓库根目录执行，或尚未安装 | 执行 `cd biosignal-analysis-suite` 进入仓库，或执行 `pip install -e .` |
| `ModuleNotFoundError: scipy/sklearn` | 缺少依赖 | 安装 `requirements.txt` 中的依赖 |
| 找不到 `biosig` 命令 | 软件包未安装 | 在仓库根目录使用 `python -m biosig ...` |
| PowerShell 重定向得到的 JSON 无法读取 | `>` 写出了带 BOM 的 UTF-16 文件 | 直接读取 `--json` 的标准输出，或使用 `Out-File -Encoding utf8` |
| 终端内中文乱码 | 控制台编码不匹配 | 文件采用 UTF-8，用浏览器或 VS Code 查看 HTML |

## 数据读取

| 现象 | 原因 | 处理 |
|---|---|---|
| `signal file not found` | 相对路径以请求文件所在目录为起点 | 使用正确的相对路径或绝对路径 |
| `missing sfreq` | `.npy` 或 `.csv` 缺少采样率侧车文件或时间列 | 在请求中填写 `sfreq` |
| `channel count mismatch` | 数组方向或列标题不匹配 | 检查 `data` 是否为通道 × 样本，或补充 `ch_names` |
| 找不到事件 | `.npz` 无事件且请求未填写事件 | 补充 `events`，或在设计允许时使用 `epoch.fixed` |
| 只加载了第一个通道 | CSV 表头解析问题 | 核对分隔符和表头，多通道也可改用 `.npz` |

## 模态识别

| 现象 | 原因 | 处理 |
|---|---|---|
| `UNKNOWN` 或置信度偏低 | 通道名太通用、信号太短 | 填写 `modality_hint`、补充通道并复查识别依据 |
| EEG 被识别为 EMG | 高频噪声占主导 | 根据实际工频考虑陷波，核查通道名及模态提示 |
| ECG 被识别为 EEG | QRS 不清晰或导联噪声高 | 核查导联和极性，补充模态提示 |
| 模态提示冲突 | 用户提示与数据证据不一致 | 查看 `conflicts` 并向用户确认 |
| 出现多个通道组 | 记录可能混合了多个模态，例如多导睡眠记录 | 按通道组拆分或选择目标通道 |

## 计划编排

| 现象 | 原因 | 处理 |
|---|---|---|
| `PlanError: qc.signal_quality must be present` | 模板或规则移除了质控 | 修正规则，保留受保护的质控步骤 |
| `required slot not found` | 规则需要的能力在模板里没有对应位置 | 补充模板位置或调整规则 |
| 没有报告步骤 | 缺少能交付的最终产物 | 查看计划警告并补齐相应图表或统计步骤 |
| 计划为空 | 未解析出信号或分析意图 | 检查请求和识别输出 |
| 预览含完整基础清单 | 指定专项默认追加到基础分析 | 需要精简时明确说“只做某项”，或为目标设置 `metadata.analysis_mode="only"` |
| 出现未请求的专项 | 请求带有专项提示或显式配置 | 停止运行，检查目标、`intent_hints`、`metadata.eeg_optional` 和继承种子，调整后重新预览 |
| 返回 `2`，没有运行目录 | 正在等待计划确认或标签核对 | 检查 `analysis_preview` 和 `label_alignment`，分别处理计划及标签确认，不能自动回填确认码 |
| `--confirm-plan` 已失效 | 预览与运行的输入或计划不一致 | 用相同请求和参数重新预览，展示最新清单并重新核对 |
| 规则未应用 | 规则处于影子或灰度阶段 | 查看 `rules list` 和 `active.json` 中的阶段与比例 |

## 分析执行

| 现象 | 原因 | 处理 |
|---|---|---|
| `artifact not found` | 上游步骤失败或被跳过 | 查看运行清单的 `steps[*].error` 并修复上游步骤 |
| ICA 被跳过 | 不足 3 个通道、矩阵秩不足或未收敛 | 核查原因，考虑回归或保留输入 |
| `no events` | 分支需要事件，但输入未提供 | 补充事件，或按设计改用无需事件的分支 |
| `R-peak detection found only N peaks` | ECG 质量、极性或导联有问题 | 查看波形，核查导联和滤波 |
| 所有试次都被剔除 | 阈值过严或伪迹过多 | 复查伪迹和 `reject_uv`，有依据时调整阈值 |
| 跳过机器学习 | 标签缺失、只有一个类别或样本太少 | 补充标签、调整交叉验证折数或使用无监督方法 |
| 跳过深度学习 | 缺少 torch 或样本不足 | 使用 `mlp_sklearn` 基线，或按需安装 torch |
| 跳过 HRV | RR 间期不足 5 个 | 提供更长或更干净的 ECG |
| 跳过 Granger | 通道不足 2 个或时间太短 | 选择至少 2 个通道并检查试次时长 |
| 跳过地形图 | 缺少标准 10–20 电极位置 | 提供电极布局，或省略地形图 |
| 多个步骤成功但总状态为失败 | 至少一个必需步骤失败 | 查看首个失败步骤，修复后再运行 |

## 规则库

| 现象 | 原因 | 处理 |
|---|---|---|
| `RuleValidationError: forbidden effect` | 效果不在允许列表中 | 使用允许的效果 |
| `protected capability cannot be removed` | 规则禁止或避开了质控 | 去掉该效果，保留必需质控 |
| `rule_id already exists` | 修订时未声明继承 | 用 `supersedes: <same id>` 指向原规则 |
| `checksum mismatch` | 文件在规则库之外被改动 | 恢复原版本或新建提案 |
| `rule store is locked` | 有其他进程或残留锁 | 先等待，确认没有写入进程后才考虑清除残留 `.lock` |
| 评估失败 | 基准性能退化或触发安全约束 | 查看细节并修正规则或用例 |
| 同级规则冲突 | 两条同级规则相互矛盾 | 停用其中一条或调整优先级 |
| 激活时 CAS 失败 | 并发激活导致版本变更 | 重新读取活动版本后重试 |
| `verify-audit` 失败 | 审计链出现不一致 | 从备份恢复并追查原因 |

## 报告

| 现象 | 原因 | 处理 |
|---|---|---|
| 报告没有图 | 绘图步骤被跳过或失败 | 查看运行清单中的绘图步骤 |
| 报告没有统计 | 汇总结果中缺少 `StatsResult` | 检查统计步骤及输入 |
| 时长字段为空 | 质控结果来自较早的实现 | 用包含时长字段的质控步骤重新执行 |
| HTML 中图片无法显示 | 移动文件后相对路径失效 | 将 `report.html` 与 `figures/` 放在原有相对位置 |
| 提示缺少中文字形 | 没有 CJK 字体 | 可安装 Microsoft YaHei 或 Noto Sans CJK。绘图仍会生成文件 |

## 查看更多诊断信息

```powershell
python -m biosig plan --request <req> --json
python -c "import json; d=json.load(open('runs/x/manifest.json',encoding='utf-8')); [print(s['step_id'],s['status'],s.get('error','')) for s in d['steps']]"
python -m biosig rules audit
python -m biosig rules conflicts
```
