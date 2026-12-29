# BioSignal 独立核验

## 环境与目录

按[主程序安装流程](../README.md)准备 Python 环境，从项目根目录调用 `python -m verification`。核验肌电工作簿时安装主程序的 `excel` 扩展。

| 路径 | 用途 |
| --- | --- |
| [datasets.json](datasets.json) | 数据来源、记录位置和核验项目 |
| [expected/](expected/) | 预期值、容差和文件散列 |
| [evidence.py](evidence.py) · [checks.py](checks.py) | 检查输入文件并记录逐项结果 |
| [eegmat.py](eegmat.py) · [eye_state.py](eye_state.py) · [hrv.py](hrv.py) · [emg.py](emg.py) | 复算脑电、心率变异性和肌电指标 |
| [cli.py](cli.py) | 选择核验范围，汇总并写出结果 |

## 核验流程

1. 用 `--evidence-root` 指向包含 `runs/` 和 `verification/` 的项目根目录。外部肌电工作簿通过 `--emg-source` 指定。
2. 用 `--level` 选择核验层级。第 1 层检查来源和文件散列，第 2 层独立复算指标，第 3 层检查核心算法。默认执行全部层级。
3. 用 `--out` 指定本次输出目录。程序使用固定文件名，保留上次结果时应选择新目录。
4. 打开 `latest.md` 查看汇总，在 `latest.json` 中对照实际值、预期值和容差。需要将警告或跳过项计为失败时启用 `--strict`。
