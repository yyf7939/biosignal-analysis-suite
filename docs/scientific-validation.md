# 科学验证状态与局限性说明（Scientific Validation Status）

本文档说明 BioSignal Analysis Suite `0.2.0` 的当前验证边界，严格区分 **链路跑通（Pipeline Execution）**、**参考值与契约一致（Reference & Contractual Consistency）** 以及 **外部/临床验证（External & Clinical Validation）**，不夸大未完成的外部试验或远程验证结果。

> **定位声明**：BioSignal Analysis Suite 是面向桌面研究与工程可复现编排的分析工具，**不构成医疗器械，不用于临床诊断**。所有 ECG、睡眠分期、发作检测及其他生理信号输出仅供科研与工程参考，不能替代合格临床医师判读。

---

## 1. 验证分层总览

| 验证层级 | 当前状态 | 覆盖范围与依据 | 明确边界（未宣称项） |
|---|---|---|---|
| **1. 链路跑通（工程与端到端执行）** | **已具备本地验证路径** | 合成三模态端到端示例、Schema 契约测试、单元测试、源码树外 wheel 安装冒烟、仓库安全策略检查 | 远程 GitHub Actions CI **尚未运行**（当前无远程仓库）；本文档**不引用具体测试总数** |
| **2. 参考值与契约一致（数值方向、格式与溯源）** | **已核验核心基线** | 确定性合成信号物理/生理预期、PhysioNet EEGMMIDB 1.0.0 公开格式夹具读取、运行级 `provenance_sha256` 确定性、严格退出码与防泄露护栏 | 不等同于独立外部真实队列的统计效能或诊断准确率验证 |
| **3. 外部与临床验证（基准与临床队列）** | **未完成 / 未宣称** | 仅提供 `ecg.aami_eval`、`ml.external_validate`、`report.compliance` 等接口 | **无 AAMI 标准数据库基准结果**、无多中心外部临床验证、无临床诊断有效性认证 |

---

## 2. 第一层：链路跑通与工程校验

### 2.1 三模态合成示例端到端链路

仓库提供 [`examples/three_modality_examples.py`](../examples/three_modality_examples.py) 用于验证 EEG / EMG / ECG 三类模态从数据准备、严格执行到预览导出的完整桌面流程（全部输入为 `generate_demo_dataset(..., seed=7)` 生成的确定性合成数据）：

1. 生成合成信号与请求文件（首次执行前 `runs/three-modality-examples/` 必须为空目录，覆盖需传 `--force`）：
   ```powershell
   python examples/three_modality_examples.py prepare
   ```
2. 逐模态运行并要求严格完整交付（`--require-complete`）：
   ```powershell
   python -m biosig run --request runs/three-modality-examples/requests/eeg.json --out runs/three-modality-examples/eeg --require-complete
   python -m biosig run --request runs/three-modality-examples/requests/emg.json --out runs/three-modality-examples/emg --require-complete
   python -m biosig run --request runs/three-modality-examples/requests/ecg.json --out runs/three-modality-examples/ecg --require-complete
   ```
3. 导出公开缩略图预览与图源索引，并执行完整性与隐私路径检查：
   ```powershell
   python examples/three_modality_examples.py preview
   python examples/three_modality_examples.py check
   ```

执行后会在 `docs/previews/three-modality/` 生成脱敏预览页面（[`index.html`](previews/three-modality/index.html)、[`eeg.html`](previews/three-modality/eeg.html)、[`emg.html`](previews/three-modality/emg.html)、[`ecg.html`](previews/three-modality/ecg.html)）及 `sources.json`（含对应桌面报告默认图件的来源步骤 `source_steps` 与源文件 SHA-256），由 `check` 子命令校验缺失引用、私有路径、原始信号后缀泄漏等安全条件。

### 2.2 本地单元测试、Schema、Wheel 冒烟与策略检查

当前工作树具备以下本地自动化检查入口（Windows PowerShell / Linux bash 均适用）：

- **全部单元测试**：`python -m unittest discover -s tests -v`
- **Schema 契约测试**：`python -m unittest tests.test_schema_contracts -v`
- **源码树外 Wheel 冒烟**：`python tools/ci_wheel_smoke.py --workdir <outside-source-dir>`（在独立虚拟环境中安装 wheel，运行 `biosig plan` 与 `biosig run --require-complete`，验证规则库初始化幂等性、audit 哈希链、报告 CSS/SVG、Schema、`wheel:<digest>` 溯源标识以及同输入双次运行 `provenance_sha256` 一致性）
- **仓库隐私与资产策略检查**：`python tools/check_repo_policy.py --mode candidate` / `--mode tracked`

> **CI 状态准确说明**：`.github/workflows/ci.yml`（Windows/Linux × Python 3.11/3.13 矩阵）相关 CI 修复已落地本地工作树；由于本地基线尚未设置远程仓库且未执行推送，**远程 CI 尚未运行，本文档不作“远程 CI 已通过”的声称**。

---

## 3. 第二层：参考值一致、格式夹具与方法学护栏

### 3.1 三模态合成数据的预期方向性与指标结构核对

在 `examples/three_modality_examples.py` 中，各模态链路聚焦以下可核对的数值与指标输出（全部基于合成信号，用于检验算法链路与输出契约，而非临床性能基准）：

- **EEG 静息态（`eeg01`）**：默认采用 **Welch PSD**（非 DPSS），计算各频带功率与 **alpha 频段 `[8, 13)` Hz** 功率（`alpha_mean_uv2`、`alpha_max_uv2`）及地形图/频谱图。若需多锥度谱估计，须通过 `metadata.eeg_optional.multitaper` 显式启用等权重 **DPSS**。
- **EMG 肌肉疲劳（`emg01`）**：采用 1 s 窗、50% 重叠滑窗提取 RMS 与中值频率（MF），并由 `stats.trend` 评估中值频率随时间下降的线性斜率（`slope_hz_per_s`）与置换检验 `pvalue` / `rms_ratio`。
- **ECG 心率变异性（`ecg01`）**：执行 R 峰检测、RR 间期异常值校正并计算时域与频域 HRV 指标（`mean_nn_ms`、`sdnn_ms`、`rmssd_ms`、`pnn50`、`lf_hf_ratio`）。**该示例无 AAMI 基准比对**。

### 3.2 公开真实格式夹具与运行级溯源（Provenance）

- **公开测试夹具**：`tests/fixtures/eeg/` 收录源于 **PhysioNet EEGMMIDB 1.0.0**（`S001R04`，**ODC-By 1.0**）的未修改 EDF 及派生的标准 EDF、BDF、BIDS 与 `.events.json` 侧车文件（逐文件 SHA-256 见 [`tests/fixtures/eeg/ATTRIBUTION.md`](../tests/fixtures/eeg/ATTRIBUTION.md) 与 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)）。其用途是核验 EDF/BDF/BIDS 读取器对真实通道名称、采样率及 `T0`/`T1`/`T2` 事件的解析准确性，而非作为群体临床验证集。
- **确定性运行溯源**：`biosig/provenance.py` 对输入信号、侧车标注与 `Signal.events` 做流式与规范化 SHA-256 摘要，并固定 `ruleset_version + ruleset_hash` 与 `AnalysisRequest.seed`。同一代码、依赖、规则、种子、输入与标注重复运行会产出相同的 `provenance_sha256`（见 [`docs/09-provenance-and-release.md`](09-provenance-and-release.md)）。

### 3.3 防误用与方法学约束

- **强制质控首步**：`qc.signal_quality` 为受保护步骤，规则引擎白名单禁止 `disable_qc`、`skip_selector` 或 `replace_pipeline`。
- **数据泄露防护**：独立 `reduce.pca` 仅用于无监督可视化；监督降维统一封装在 `ml.train_eval` / `dl.train_eval` 的交叉验证折内；高泄露风险的 `reduce.lda` 默认禁用。
- **显式可选边界**：`metadata.eeg_optional`（`itpc`、`dfa`、`multitaper`、`max_t`）绝不从自然语言自动推断；缺少必要字段或输入时输出明确欠交付报告并按严格模式返回退出码 `2`。`itpc` 与 `dfa` 仅提供描述性输出，不虚构 p 值。

---

### EEG 与 EMG 真实数据的独立复核结果

| 验收集 | 结果 | 复核项 |
|---|---|---|
| EEGMAT | 通过 | 36 对、72 条记录的频带数值、配对差和组统计 |
| Eye State | 通过 | 样本时序、异常样本清洗、窗口及预处理 |
| EMG | 通过 | 4 个任务各 19 个窗口的参数和趋势方向 |

这些结果来自已保存运行的独立验收。[验收方案与结果](../verification/README.md)

## 4. 第三层：未实现能力、参考实现局限与外部验证缺口

在使用本工具撰写论文、工程报告或评估生产部署时，必须如实说明以下边界：

1. **Bonferroni 校正不可用**：当前统计能力模块**未实现 Bonferroni 多重比较校正**。默认组间比较采用 `stats.permutation_test` 中的 Benjamini-Hochberg FDR；配对比较可显式选用 `stats.max_t`。
2. **无 AAMI 基准测试结果**：虽然 v0.2 新增了 `ecg.aami_eval` 能力接口，但当前发布基线与三模态示例中**不包含 AAMI 标准数据库（如 MIT-BIH 等）的基准测试数据或达标认证报告**。
3. **临床应用脚手架与研究代理特征**：`eeg.sleep` / `sleep.stage`、`eeg.seizure` / `seizure.detect`、`ecg.arrhythmia`、`ecg.morphology` 与 `feature.ecg_delineation` 当前仅为研究或工程脚手架，未经过临床多中心验证。
4. **参考级算法实现边界**：
   - ICA 去伪迹采用 `FastICA`；
   - 默认深度学习基线为 `scikit-learn` MLP（64×32）与纯 `numpy` 1D CNN（未捆绑 `torch`/`braindecode` 权重）；
   - 因果分析提供双变量 Granger/转移熵及 PCMCI/DYNOTEARS-lite 参考实现，结果仅反映统计时间先后或条件依赖假设，**不可解释为真实物理因果**；
   - WFDB `.atr` 标注目前为 best-effort 解析。
5. **真实临床部署前提**：若面向真实设备或临床研究队列使用，仍需独立补充设备特异性伪迹模型、多中心设备间校准、外部独立样本验证（如基于真实外部数据集运行评估）以及相应的伦理审查与监管审批。
