# BioSignal Analysis Suite

BioSignal 把本地的脑电、肌电、心电和连续波近红外记录处理成可复核的分析报告。给出数据和分析目标后，程序先识别信号、检查通道与事件，再列出准备执行的步骤和参数。确认计划后，每次运行单独保存图表、数值结果和处理记录。

[实测图](#eeg-实测结果) · [安装](#安装) · [使用流程](#使用流程) · [工程结构](#工程结构) · [完整文档](docs/README.md)

## 能分析什么

| 信号 | 常用分析 | 可查看的结果 |
| --- | --- | --- |
| [脑电 EEG](docs/10-eeg-methods.md) | 滤波、重参考、ICA、频谱、事件相关电位、时频与连接分析 | 处理前后波形、频段功率、条件平均与差异波、连接矩阵 |
| [肌电 EMG](docs/11-emg-methods.md) | 包络与激活起点检测、幅值特征、疲劳分析、手势分类 | 首次激活时间、均方根与平均绝对值、频率变化趋势、分类指标 |
| [心电 ECG](docs/13-ecg-methods.md) | R 峰检测、心率变异性、心搏形态与逐搏分类评估 | RR 间期、平均心率、时域与频域指标、参考标注对照 |
| [连续波近红外 fNIRS](docs/12-fnirs-methods.md) | 光学质控、光密度与血红蛋白换算、任务响应、功能连接 | 通道可用率、耦合指数、浓度变化曲线、任务模型系数与相关矩阵 |

已有特征表或多次分析结果时，可用独立统计包 [bsstats](packages/bsstats/README.md) 按被试和条件合并数据，进行配对比较、相关分析或回归建模。需要在新数据上沿用一套流程时，可复用分析种子，也可从完整运行中[导出固定算法包](docs/17-fixed-export.md)。

## EEG 实测结果

[OpenNeuro ds003190 · sub-01 · ses-01 · run-4](https://openneuro.org/datasets/ds003190/versions/1.0.1) 的这段记录包含 8 个脑电通道，采样率为 256 Hz，时长约 245 秒。第一张图对照原始信号与各步处理后的波形，下方两图分别展示频谱和事件锁定后的条件差异。

![八通道脑电原始波形及带通、陷波、重参考和 ICA 处理后的波形](docs/figures/eeg-preprocessing.png)

| Welch 功率谱密度 | ERP 差异波 · 符号 2 减符号 1 |
| :---: | :---: |
| [![八通道脑电功率谱密度](docs/figures/eeg-psd.png)](docs/figures/eeg-psd.png) | [![事件锁定后的八通道差异波](docs/figures/eeg-erp.png)](docs/figures/eeg-erp.png) |

差异波按符号 2 的 299 个试次均值减去符号 1 的 297 个试次均值计算。符号编号代表屏幕上的刺激，不能据此区分目标与非目标试次。[查看数据转换、质控发现和独立复算](docs/10-eeg-methods.md#实测与复算)

## 安装

使用 Python 3.11 或更高版本。在项目根目录运行 `python -m venv .venv` 创建虚拟环境。PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活，Linux 或 macOS 用 `source .venv/bin/activate`。

| 需要的功能 | 在已激活的环境中安装 |
| --- | --- |
| 主程序和 `biosig` 命令 | `python -m pip install .` |
| 主程序及肌电 Excel 工作簿读取 | `python -m pip install ".[excel]"` |
| 独立统计与 `biosig stats` 入口 | 在主程序基础上运行 `python -m pip install ./packages/bsstats` |

安装后用 `biosig --version` 检查当前环境。

## 使用流程

### 在对话中分析

用 [Codex 或 Antigravity](docs/22-codex-antigravity.md) 打开本项目根目录，分别通过 `$biosignal-analysis` 或 `/biosignal-analysis` 调用技能。[DSH](docs/04-dsh-integration.md) 使用独立技能入口。提供本地文件、分析目标和标注信息后，先核对计划，再确认执行。已有运行可以直接打开报告。

### 从命令行分析

1. **准备数据。** 用 `biosig identify` 的 `--file` 指定单条记录，检查信号类型和识别置信度。按[请求格式](schemas/analysis-request.schema.json)填写 `request_id`、`goal` 和 `signals`，每条记录提供唯一的 `signal_id` 和数据路径 `path`。用 `biosig catalog --routes` 查找[方法与参数](docs/19-method-routes.md)。
2. **预览计划。** 用 `biosig plan` 的 `--request` 指定请求文件，核对模态、通道、单位、事件、处理顺序和交付内容。需要确认时，保留该次预览的确认码。
3. **执行并核对。** 用 `biosig run` 提交同一份 `--request`，按需通过 `--confirm-plan` 提交确认码。默认在 `runs/` 下创建目录，也可用 `--out` 指定新目录。输入或方案改变后重新预览。

### 读取结果

先核对交付状态，再读取指标。批量处理时可加 `--require-complete`，让未完整交付的运行返回非零退出码。

| 要检查的内容 | 运行目录中的文件 |
| --- | --- |
| 通道质量、处理前后差异和分析图表 | `report.html`，文字版见 `report.md` |
| 继续计算或与其他记录比较所需的数值 | `results.json` |
| 哪些步骤成功、跳过或失败，哪些要求尚未交付 | `manifest.json` |

## 输入与限制

- **电信号**可读取 EDF、BDF、WFDB 的 `.hea` 头文件及配套数据、NPZ、带元数据的 NPY 和分隔文本。BIDS 目录读取约定命名的 EEG 文件，Excel 入口针对特定肌电工作簿。实测所用的 BrainVision 数据先转换为 NPZ。[格式与字段要求](docs/05-real-data-and-compliance.md)
- **光学信号**可读取 SNIRF、CSV、TSV 和 NPZ。换算浓度需要匹配的波长与有效光程。光程不足时保留光密度变化。
- **事件和标签**决定能否分段、比较条件或评估分类。跨记录比较要核对被试编号和配对关系，同步分析还要核对采样时钟。

## 工程结构

| 目录 | 职责 |
| --- | --- |
| [biosig/](biosig/) | 读取数据、识别模态、生成计划、执行并记录步骤 |
| [biosig/capabilities/](biosig/capabilities/) · [方法目录](docs/02-method-catalog.md) | 质控、预处理、特征提取、建模、绘图和报告 |
| [schemas/](schemas/) · [rules/](rules/) | 输入输出格式、分析规则和版本管理 |
| [packages/bsstats/](packages/bsstats/) | 表格整理、统计检验与结果导出 |
| [.agents/skills/](.agents/skills/) · [skills/](skills/) | Codex 和 Antigravity 共用入口、DSH 入口 |
| [tests/](tests/) · [verification/](verification/README.md) | 自动化回归、独立复算与容差检查 |
| [docs/](docs/README.md) | 使用指南、算法说明和工程架构 |
