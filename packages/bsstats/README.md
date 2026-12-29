# bsstats

bsstats 从本地表格、内存记录或 BioSignal 运行结果中读取观测数据，按研究设计整理样本、执行统计分析并导出结果表。

## 安装

使用 Python 3.11 或更高版本。激活虚拟环境，进入 `packages/bsstats/` 目录后安装。

```sh
python -m pip install .
```

按所需功能选择安装扩展。回归模型使用 `.[models]`，生存分析和结构方程模型使用 `.[advanced]`，绘图使用 `.[plots]`。同时安装主程序后，也可通过 `biosig stats` 调用。

## 包结构

| 路径 | 职责 |
| --- | --- |
| [io/](src/bsstats/io/) · [merge/](src/bsstats/merge/) | 读取来源、映射字段、合并和汇总 |
| [catalog.py](src/bsstats/catalog.py) · [methods/](src/bsstats/methods/) | 统计方法、参数定义与数值计算 |
| [engine.py](src/bsstats/engine.py) | 核对研究设计、生成预览、校验确认码并执行 |
| [presentation/](src/bsstats/presentation/) | 写入结果表、工作簿、图形和报告 |

## 使用流程

1. 用 `bsstats catalog` 查看[统计方法](METHODS.md)。在请求文件中指定数据来源、整理步骤、研究设计、方法和输出。
2. 用 `bsstats inspect` 的 `--request` 读取请求，检查字段、单位和缺失值。输入相对路径从请求文件所在目录解析。
3. 用 `bsstats preview` 预览同一请求，核对分析单位、配对关系、有效样本数和多重比较校正范围。配对分析按被试编号和条件对齐。
4. 用 `bsstats run` 提交同一份 `--request`，将预览中的 `confirmation_token` 传给 `--confirm-plan`，用 `--out` 指定尚不存在的输出目录。
5. 先查看 `tables/index.csv` 中各方法的状态，再打开对应的 CSV。完整结果保存在 `results.json`。输入或参数变化后重新预览。
