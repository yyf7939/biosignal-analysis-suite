# 第三方数据、资源与依赖声明（Third-Party Notices）

独立统计包 `packages/bsstats` 单独声明 NumPy、SciPy、pandas、openpyxl，绘图选配 Matplotlib，模型选配 statsmodels、lifelines、semopy 和 scikit-learn。此处仅声明依赖，没有随本次开发复制或分发这些第三方程序。具体版本约束见 [pyproject.toml](packages/bsstats/pyproject.toml)。构建离线分发包时需要逐个核对目标版本的许可、传递依赖和随附声明。

本文档说明 BioSignal Analysis Suite `0.4.0` 仓库中包含的公开第三方数据夹具、归属信息以及项目声明的 Python 运行与可选依赖范围。项目自身代码与文档遵循根目录 [LICENSE](LICENSE)（MIT License）。

---

### fNIRS 消光系数

`biosig/capabilities/fnirs.py` 使用 [Scott Prahl 汇编的血红蛋白消光系数表](https://omlc.org/spectra/hemoglobin/summary.html) 中 650–950 nm 的数值，原始数据由 W. B. Gratzer 和 N. Kollias 提供。计算中将 M⁻¹ 换为 mM⁻¹。

## 1. 公开测试夹具：PhysioNet EEGMMIDB 1.0.0（ODC-By 1.0）

仓库中 `tests/fixtures/eeg/` 目录是唯一经审定纳入版本跟踪的真实生理信号公开夹具，用于验证标准 EDF、BDF 与 BIDS 读取器对真实通道命名、采样率及 `T0`/`T1`/`T2` 事件标注的解析与运行级溯源（provenance）确定性。

- **数据源名称**：PhysioNet EEG Motor Movement/Imagery Dataset（EEGMMIDB）v1.0.0
- **使用记录**：S001R04（64 通道运动想象公开记录，已完成去标识）
- **适用许可**：Open Data Commons Attribution License v1.0（**ODC-By 1.0**）
- **归属与校验依据**：仓库既有归属文件 [`tests/fixtures/eeg/ATTRIBUTION.md`](tests/fixtures/eeg/ATTRIBUTION.md) 与基线规范 [`docs/09-provenance-and-release.md`](docs/09-provenance-and-release.md)

### 1.1 包含文件与逐文件校验和（SHA-256）

以下文件清单、字节数与 SHA-256 摘要引自 [`tests/fixtures/eeg/ATTRIBUTION.md`](tests/fixtures/eeg/ATTRIBUTION.md)：

| 相对路径（位于 `tests/fixtures/eeg/` 下） | 来源说明 | 字节数 | SHA-256 |
|---|---|---:|---|
| `bci2000_s001r04.edf` | PhysioNet EEGMMIDB 1.0.0 原始未修改 `S001R04` 记录 | 2,596,896 | `3d161f88e1c00632585287d2ce584c2bc0f08862438eb255ea8723e00fac693d` |
| `standard_s001r04.edf` | 由 `bci2000_s001r04.edf` 转换的标准 EDF 测试夹具 | 2,576,640 | `6f8b9d076538121b3223a7f9d5d29ab6aaf99e37818fa9be46d116daa0df7780` |
| `standard_s001r04.bdf` | 由 `bci2000_s001r04.edf` 转换的标准 BDF 测试夹具 | 3,856,640 | `79fecee73d17371aae2d9f0574837e0f2173cc5492dd75b9c29f772ec6e81ff1` |
| `standard_s001r04.edf.events.json` | 对应标准 EDF 夹具的 `T0`/`T1`/`T2` 事件侧车文件 | 3,395 | `ce5ed18625fac04b3c10fea47d0f99ab31e6cfc94b629ec675900d90612e9e48` |
| `standard_s001r04.bdf.events.json` | 对应标准 BDF 夹具的 `T0`/`T1`/`T2` 事件侧车文件 | 3,395 | `ce5ed18625fac04b3c10fea47d0f99ab31e6cfc94b629ec675900d90612e9e48` |
| `bids/sub-01/eeg/sub-01_task-motor_eeg_eeg.edf` | 由 `S001R04` 派生的 BIDS 目录测试夹具 | 2,576,640 | `6f8b9d076538121b3223a7f9d5d29ab6aaf99e37818fa9be46d116daa0df7780` |
| `bids/sub-01/eeg/sub-01_task-motor_eeg_eeg.edf.events.json` | 对应 BIDS 夹具的事件侧车文件 | 3,395 | `ce5ed18625fac04b3c10fea47d0f99ab31e6cfc94b629ec675900d90612e9e48` |

> **使用与再分发提示**：再分发或衍生使用 `tests/fixtures/eeg/` 中的数据夹具时，须继续遵守 **ODC-By 1.0** 的署名（Attribution）要求，保留原始数据集名称（PhysioNet EEGMMIDB 1.0.0）、许可标识及上述校验信息。未经许可审核、去标识核验与逐文件校验，不得向仓库新增其他受试者原始记录。

---

## 2. 合成数据与预览资产

- `examples/three_modality_examples.py` 与 `python -m biosig demo` 生成的数据均为**确定性合成数据**，不包含任何真实受试者生理记录。
- `docs/previews/three-modality/` 下的 HTML 预览与缩略图由合成示例运行产物导出，不含原始记录、本机绝对路径或受试者身份信息。

---

## 3. 声明的第三方 Python 依赖（外部安装）

本项目构建的源码包与 wheel 仅包含自研 `biosig` 代码、内置规则/Schema 资源与报告静态样式资源，**未在发布包中捆绑第三方 Python 软件包二进制代码**。用户按 [`pyproject.toml`](pyproject.toml) 安装时，各第三方库由用户环境中的包管理器从上游获取，并受各自上游开源许可协议约束：

### 3.1 核心运行依赖（`[project.dependencies]`）

- `numpy >= 1.26`
- `scipy >= 1.11`
- `scikit-learn >= 1.4`
- `matplotlib >= 3.8`
- `PyYAML >= 6.0`
- `packaging >= 23.2`（独立包依赖解析）
- `h5py >= 3.11`（SNIRF 的 HDF5 读取）

### 3.2 可选扩展依赖（`[project.optional-dependencies]`）

- `excel`：`openpyxl >= 3.1`（用于 `.xlsx` 工作簿读取）
- `dev`：`jsonschema >= 4.0`（用于 Schema 契约校验）
- `mne`：`mne >= 1.6`（可选 MNE 适配器）
- `deep`：`torch >= 2.2`、`braindecode >= 0.8`（可选深度学习适配器）
- 预览缩略图生成（运行 `examples/three_modality_examples.py preview` 时调用 `PIL.Image`）：需安装 Pillow。

各第三方依赖的完整许可条款以其各自上游发行包内的 `LICENSE` / 元数据为准。
