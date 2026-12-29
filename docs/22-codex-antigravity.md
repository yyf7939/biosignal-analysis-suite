# 在 Codex 和 Antigravity 中使用 BioSignal

## 在本项目中启用

1. 打开同时包含 `pyproject.toml`、`biosig/` 和 `.agents/` 的 **biosignal-analysis-suite** 根目录。若当前打开的是上一级目录，把这个子项目作为独立工作区打开。
2. 按[安装流程](../README.md#安装)配置 Python 3.11 或更高版本的虚拟环境，运行 `python -m pip install .`。需要独立统计时再运行 `python -m pip install ./packages/bsstats`。让工具使用这个环境的解释器。
3. 新建会话，调用 [biosignal-analysis](../.agents/skills/biosignal-analysis/SKILL.md)。两端读取同一目录，项目内使用无需复制技能。

| 工具 | 调用方式 |
| --- | --- |
| [Codex](https://learn.chatgpt.com/docs/build-skills) | 输入 `$biosignal-analysis`，或从技能列表选择 BioSignal。 |
| [Antigravity](https://antigravity.google/docs/skills/?tab=ide) | 输入 `/biosignal-analysis`，或输入 `/` 后选择技能。CLI 已在运行时可用 `/skills reload` 刷新。 |

## 使用流程

提供本地文件或运行目录、分析目标和必要的标注信息。分析新信号时先核对识别结果、输入、处理步骤、参数与输出。确认预览后，技能使用同一请求执行分析并返回新运行目录。输入或参数改变后重新预览。查看已有报告时可直接读取结果。

打开运行目录的 `report.html` 查看图表，通过 `manifest.json` 核对步骤状态，数值见 `results.json`。独立统计、追加记录和复现的参数见[专项操作](../.agents/skills/biosignal-analysis/references/operations.md)。

## 检查环境

在项目根目录用所选解释器检查[启动脚本](../.agents/skills/biosignal-analysis/scripts/biosignal.py)。

```sh
python -B .agents/skills/biosignal-analysis/scripts/biosignal.py --version
```

若能显示版本但技能列表为空，检查工作区根目录、隐藏目录 `.agents/` 是否随源码保留，以及技能是否被禁用。若提示找不到模块，核对当前解释器和安装依赖的环境。主程序的 wheel 仅提供分析程序，技能文件随项目源码分发。

## 可选安装

**只在另一个项目使用**时，将整个 `.agents/skills/biosignal-analysis/` 复制到目标项目的相同相对位置。目标项目的 Python 环境需已安装 BioSignal，统计功能另需 bsstats。启动脚本从该环境加载程序，输入和输出路径仍按目标工作区与请求文件解析。

**需要跨工作区使用**时，可在本项目根目录手动运行以下命令，复制到 [Codex](https://learn.chatgpt.com/docs/build-skills) 和 [Antigravity App 与 CLI](https://antigravity.google/docs/customization-discovery/?tab=cli) 支持的个人技能目录。目标已存在时命令会停止，避免覆盖已有版本。

```sh
python -c "from pathlib import Path; from shutil import copytree; p=Path('.agents/skills/biosignal-analysis'); copytree(p, Path.home()/p)"
```

独立版 Antigravity IDE 可使用项目内安装，或按其[技能说明](https://antigravity.google/docs/skills/?tab=ide)复制到 `~/.gemini/config/skills/biosignal-analysis/`。副本不会随源码自动更新。若出现同名技能，请核对实际加载的路径。
