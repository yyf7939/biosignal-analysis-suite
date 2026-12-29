# BioSignal Analysis Suite

BioSignal 在本地处理脑电（EEG）、肌电（EMG）、心电（ECG）和连续波近红外信号（fNIRS），输出质控结果、特征表、图形和分析报告。

## 安装

使用 Python 3.11 或更高版本。在项目根目录创建虚拟环境。

```sh
python -m venv .venv
```

在 PowerShell 中运行 `.\.venv\Scripts\Activate.ps1`，在 Linux 或 macOS 中运行 `source .venv/bin/activate`。激活后安装主程序。

```sh
python -m pip install .
```

读取 Excel 工作簿时改用 `python -m pip install ".[excel]"`。需要独立统计分析时再安装 [bsstats](packages/bsstats/README.md)。

## 工程结构

| 路径 | 职责 |
| --- | --- |
| [biosig/](biosig/) | 读取信号、识别模态、编排并执行分析 |
| [biosig/capabilities/](biosig/capabilities/) | 质控、预处理、特征提取、绘图和报告 |
| [schemas/](schemas/) · [rules/](rules/) | 请求与输出格式、分析规则及版本 |
| [packages/bsstats/](packages/bsstats/) | 表格整理、统计检验和结果导出 |
| [tests/](tests/) · [verification/](verification/README.md) | 自动化测试与独立数值核验 |
| [docs/](docs/README.md) | 输入格式、分析方法和流程说明 |

## 使用流程

1. **准备请求。** 按[请求格式](schemas/analysis-request.schema.json)填写 `request_id`、`goal` 和 `signals`。每条记录提供 `signal_id` 和 `path`。用 `biosig catalog --routes` 查看方法和参数。
2. **预览计划。** 用 `biosig plan` 的 `--request` 指定请求文件。核对模态、通道、采样率、单位、事件和处理步骤。计划要求确认时，记下确认码。
3. **执行分析。** 用 `biosig run` 提交同一份 `--request`，按需通过 `--confirm-plan` 传入确认码。默认在 `runs/` 下新建运行目录，也可用 `--out` 指定新目录或空目录。
4. **查看结果。** 打开 `report.html` 查看质控和图表，在 `results.json` 中读取数值，在 `manifest.json` 中核对各步状态。输入或参数改变后重新预览。

## EEG 实测图

[OpenNeuro ds003190 · sub-01 · ses-01 · run-4](https://openneuro.org/datasets/ds003190/versions/1.0.1)

![八通道脑电原始波形及带通、陷波、重参考和 ICA 处理后的波形](docs/figures/eeg-preprocessing.png)

| Welch 功率谱密度 | ERP 差异波 · 符号 2 减符号 1 |
| :---: | :---: |
| [![八通道脑电功率谱密度](docs/figures/eeg-psd.png)](docs/figures/eeg-psd.png) | [![事件锁定后的八通道差异波](docs/figures/eeg-erp.png)](docs/figures/eeg-erp.png) |
