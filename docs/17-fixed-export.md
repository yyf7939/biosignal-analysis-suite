# 从一次成功运行导出固定算法包

从一次完整运行中选择已交付的结果，核对依赖后生成可在新数据上运行的算法包。导出时只读取原运行，调用生成的包时才处理新数据。

## 1. 查清本次运行有哪些结果

在安装了主工程的环境中使用 `biosig`，也可在源码根目录使用 `python -m biosig`。下文假设运行目录为 `runs/emg01`，其中有一条编号为 `emg01` 的肌电记录，且已交付 RMS、MAV 和肌肉疲劳结果。实际路径和编号请按自己的运行替换。

```shell
biosig export inspect --from-run runs/emg01
biosig export inspect --from-run runs/emg01 --json
```

导出器只读核对运行状态、计划、来源、文件摘要、步骤和交付结果。只接受一次成功、完整交付且具备复现记录的运行。不要混用不同运行的结果。被阻断的步骤会注明原因。即使只选部分算法，也要先通过整次运行的完整性检查。

## 2. 选择算法并预览

| 需求 | 选择方式 |
|---|---|
| 只取部分基础指标 | `--select emg01.rms --select emg01.mav` |
| 一个基础指标加进阶算法 | `--select emg01.rms --select feature.emg_fatigue` |
| 整组基础指标加进阶算法 | `--select feature.emg_basic --select feature.emg_fatigue` |
| 同一能力只取一条记录 | 使用 `inspect` 列出的完整输出编号或步骤编号 |
| 全部可交付的算法流程 | 单独使用 `--all`，若包含不支持的步骤会拒绝构建 |

```shell
biosig export preview --from-run runs/emg01 --select emg01.rms --select feature.emg_fatigue --json
```

预览中的 `steps` 按执行顺序列出，`required=true` 表示由选择自动补入的依赖。核对 `sources` 输入角色、`outputs` 新旧编号、`excluded_steps` 排除项、`warnings` 和 `dependencies`。按能力名会选择该能力在本次运行中的全部实例。简写对应多个结果时需指定唯一编号。

本地预览的 `original_signal_id` 与 `signal_id` 用于对照原记录和包内输入顺序。`params` 显示固化参数，缩小计算范围时另列 `original_params`。预览可能包含原记录标识和参数，请勿直接作为分发清单。

- 选择 RMS 会沿原图保留所需质控和预处理。选择 MDF 或 MNF 时保留相应的频谱计算。多条分支共享的步骤只执行一次。
- EEG 基础时域指标和 EMG 基础指标可按交付项细分。若其他算法依赖完整特征列，会保留原计算。单选 HRV 指标仍会执行原心搏检测和 HRV 算法，只输出指定列。其他多输出算法也可能需要整步计算。
- 图表和报告默认关闭。`--figures` 为适合绘图的选中结果生成 PNG，`--report` 生成 Markdown 数值摘要。两者可独立使用，均基于新结果生成。历史综合报告和原始图表不随包复制。

## 3. 生成独立目录

预览和构建请使用相同的选择、来源和选配参数。构建会重新核验，输出必须是历史运行之外的全新目录。

```shell
biosig export build --from-run runs/emg01 --select emg01.rms --out exports/rms
biosig export build --from-run runs/emg01 --select emg01.rms --select feature.emg_fatigue --report --figures --out exports/mixed
biosig export build --from-run runs/emg01 --all --format offline --wheelhouse local-wheels --out exports/full-offline
```

默认 `--format source` 交付算法源码和 `requirements.lock`。直接依赖须有历史版本记录。间接依赖根据历史版本、本机已安装的元数据及可选本地 wheel 安装包解析，清单标明版本来源。离线模式只从本地 wheel 安装包目录选取兼容文件并核对元数据、许可声明与摘要，缺项会停止。导出器不联网下载安装文件。

历史源码摘要覆盖整个 `biosig` 包，同版本号的不同修改也会被区分。若当前代码与运行时不同，预览（`preview`）和构建（`build`）时都要加上 `--source`，指定匹配的可信本地源码目录、源码 ZIP 或项目 wheel 安装包。例如使用归档预览单项时可写成

```shell
biosig export preview --from-run runs/emg01 --source archives/original-source.zip --select emg01.rms
```

没有匹配源码时无法仅凭运行记录恢复实现。历史版本若缺少导出所需的类型、采集条件、事件标签摘要或依赖版本，也可能无法导出。不会用其他版本近似替代。

## 4. 在独立环境调用

进入导出目录，依照包内 README 和 `manifest.json` 选择匹配的 Python、操作系统和处理器架构。使用隔离环境。源码包安装命令为

```shell
python -m pip install -r requirements.lock
```

离线包带有 `wheelhouse/`，目标机须已有匹配的 Python 和 pip。安装时只使用包内文件。

```shell
python -m pip install --no-index --find-links wheelhouse --require-hashes -r requirements.lock
```

复制 `inputs.example.json` 为 `inputs.json`，按 `pipeline.json` 的 `sources` 顺序填入新数据。原始记录映射为 `s1`、`s2` 等，步骤映射为 `t1`、`t2` 等。`config.json` 保存按步骤编号组织的有效参数。调用时会核对这两份固定文件与清单中的摘要。

- 每条记录仅使用 `path` 和 `data` 中的一项。数组为通道 × 采样点。NPY 和普通 NPZ 中的 `data` 数组使用同样的排列。CSV/TSV 首行为列名，每行一个采样点，可带以秒为单位的时间列。
- 核对 `sfreq`、`units`、`ch_names` 及顺序。文件内已有这些字段时可省略重复声明。光学信号另支持 SNIRF，按[输入说明](12-fnirs-methods.md#输入格式)提供相符的光学层级、源探信息、光程与处理史。示例路径可以替换为符合要求的实际格式。
- 事件依赖步骤需要新数据的真实事件。`events` 中的 `onset` 和 `duration` 用秒表示，`label` 应符合原流程的标签集合。按 `metadata_required` 补全任务、分组、受试者标识或时钟对齐字段。示例中的空值须自行填入真实信息。
- 通过命令行调用时，输入中的相对路径从 JSON 所在目录解析，输出目录必须尚不存在。

```shell
python main.py --input inputs.json --out new_results
```

Python 接口接受记录列表，相对路径从当前工作目录解析。省略 `out` 时只返回内存结果。

```python
import json
from pathlib import Path
from fixed_pipeline import run

records = json.loads(Path("inputs.json").read_text(encoding="utf-8-sig"))["records"]
result = run(records, out="python_results")
print(result["outputs"].keys())
print(result["warnings"])
```

若直接传数组，可删除某条记录的 `path` 并给 `data` 赋值，保留所需采样率、单位、通道等字段。文件结果保存在 `results.json`。其中的 `npz` 字段对应 `arrays.npz` 内的数组键，读取数组时使用 `allow_pickle=False`。以输出编号、单位、警告和缺失值共同判断结果。

## 边界与分发

同步特征融合按各特征端口的上游记录核对顺序，导出配置中的信号编号改用独立包输入角色。信号来源无法一一对应时停止导出。依赖训练模型的决策融合不支持固定导出。

独立包面向 Python 环境。此功能不训练模型、不转译为 C 或固件、不烧录硬件。涉及训练、外部标签或模型且没有独立推理适配的步骤会被阻断。发生直通回退的步骤及其下游也不能当成成功算法导出。输入角色无法一一对应或光学采集条件无法唯一确认时，需先解决来源问题。

仅对可信的本地历史记录、源码和 wheel 安装包使用此功能。摘要用于核对一致性。分发前检查任务和通道名称、条件名、算法参数及资源是否含敏感内容，并核对 `LICENSE`、`THIRD_PARTY_NOTICES.md` 和第三方许可。独立包不附原波形、检查点或历史受试者清单。
