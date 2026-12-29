# EEG 方法审查（8 个操作主题）

用于计划审查、方法措辞和报告边界，不替代 `SKILL.md`、`method-matrix.md`、planner 规则或实现合同。参数按 2026-12-17 的仓库实现核对；实现变化后应重新核对。

**边界**：ITPC、DFA、DPSS 多窗和 max-T 仅通过 [EEG 选用方法](eeg-optional.md) 中的配置启用。`stats.cluster_permutation` 有独立代码但不在默认模板中；使用前应按下文第 8 节审查。

## 快速路由

| 任务 | 先读 |
|---|---|
| 预处理、ERP、伪迹 | 1（滤波边缘）+ 2（ICA） |
| 静息 PSD、频段功率 | 3（Welch）+ 4（PSD/单位） |
| 时频、ERSP、基线 | 5（Morlet）+ 6（锁时/非锁时） |
| 功能连接、相位同步 | 7（维度/零滞后） |
| 置换、多重比较、簇 | 8（检验族/簇） |

**8 个主题**：1 零相位滤波拖尾；2 ICA 成分判别；3 Welch 段长、重叠与窗函数；4 PSD 与积分功率单位；5 Morlet 周期数；6 锁时与非锁时功率；7 相位同步的计算维度与零滞后限制；8 检验族与簇解释。

**通用报告字段**：单位、参考、滤波顺序/参数/边缘处理、分段与基线、试次数、谱参数（`nperseg`/`noverlap`/`window`/`scaling`/单双边）、时频参数（`freqs`/`n_cycles`/基线）、连接（维度/频段/参考/检验）、统计（交换单位/检验族/校正/效应量）。

---

## 1. 零相位滤波拖尾

**输入/条件**
- 连续或分段 EEG、`fs`、单位、记录长度；滤波顺序、通带、阶数、`padlen`；事件、基线和记录两端裕量。
- 关心的最低/最高频率，以及边缘/短记录是否会影响目标成分。

**操作与报告**
- 事件专项常用链为 QC → 带通 → 工频陷波 → 平均参考 → ICA/回归 → 事件分段 → 基线；自定义顺序应单独说明。
- 优先在连续数据上滤波并保留可丢弃/可标记的边缘；报告 `l_freq`、`h_freq`、`order`、`padlen`、`padtype`、是否因果回退、边界处理。
- 用脉冲/阶跃响应、ERP 基线和 PSD 检查拖尾；比较因果与非因果结果，避免把边缘瞬态解释成生理成分。

**易错点与正确表述**
- 零相位只消除净相位延迟，不消除非因果的双向边缘瞬态；边缘受阶数、截止、`padlen`、信号长度和瞬态大小影响。
- 高通 0.5 Hz 的瞬态可持续数秒；陷波 Q 越高，陷波越窄但振铃越久。短 epoch 两端更容易受污染。
- 基线窗通常宜避开滤波起始、刺激后样本和大幅瞬态；0 点样本是否保留应结合事件时序说明，不能仅凭“零相位”就认为边缘安全。

**项目边界**
- `filter.bandpass`：Butterworth SOS；`l_freq > 0`；`h_freq <= 0.98 × Nyquist`；`order` 1–8，默认 4；`sosfiltfilt`，`padlen = min(n_samples - 1, 3 × (2 × n_sections + 1))`；`padlen <= 0` 时回退 `sosfilt`，该回退没有单独的警告；少于 50 点会提示边缘风险。
- `filter.notch`：`freq` 45–65 Hz、`q` 5–100（默认 30）；`>= 0.95 × Nyquist` 拒绝；使用 `filtfilt` 并限制 `padlen`。
- EEG planner 默认 `0.5–45 Hz`（低通另受 `0.45 × fs` 限制），随后 50/60 Hz 陷波（若低于 `0.85 × Nyquist`）、平均参考、ICA/回归。实际以计划中的 step params 为准。

**依据**：Widmann, Schröger & Maess (2015)；de Cheveigné & Nelken (2019)。

---

## 2. ICA 成分判别

**输入/条件**
- 连续、已滤波/重参考 EEG；足够通道、样本和有效秩；EOG/ECG 参考（可选）；伪迹类型和目标神经成分。
- 成分数、随机种子、峰度/相关阈值、最大剔除数。

**操作与报告**
- 检查有效秩；平均参考会造成秩亏，成分数不宜机械等于通道数。
- 对候选成分综合看拓扑、时间过程、功率谱、峰度、与参考的相关、事件效应，以及剔除前后 ERP/PSD/连接变化。
- 只在证据收敛且不损伤目标信号时剔除；边界成分宜保留并做剔除/不剔除敏感性比较；报告算法、阈值、索引和前后对比。

**易错点与正确表述**
- ICA 估计统计成分，不是解剖源，也不保证每个成分只含一种生理或伪迹过程；高峭度只是筛查线索，低峭度也不等于神经信号。
- 低通道、秩亏、短数据或强共变伪迹下，ICA 可能不稳定；与神经活动共变的伪迹被删除时可能连带去除神经信号。
- 把 ICA 成分直接称为“源”，或剔除锁时伪迹后直接把 ERP 变化解释为神经效应，都是过强表述。

**项目边界**
- `artifact.ica`：FastICA；能力要求至少 3 通道，planner 仅对 `n_channels >= 6` 默认启用，否则退回 `artifact.regression`。
- 能力默认成分数 `min(n_channels, 12)`；planner 使用 `max(2, n_channels - 1)`；`max_iter=1000`、`remove_kurtosis=5.0`、`max_remove=2`，有效秩进一步限制成分数。
- 提供 `reference_channels` 时，候选需同时满足峰度和 `|r| >= 0.5`，再按分数排序；若没有候选，当前代码会回退到相关最高成分并可能剔除，故应检查 `removed_components`。
- 当前只输出峰度、分数、剔除索引等摘要，不保存完整成分拓扑/时间序列；自动筛选不能替代人工复核。ICLabel/ASR 不作为本主题的已核对默认入口。

**依据**：Jung et al. (2000)；Makeig et al. (2004)；Delorme & Makeig (2004)。

---

## 3. Welch 段长、重叠与窗函数

**输入/条件**
- 连续信号、`fs`、单位、记录长度、近似平稳性；`nperseg`、`noverlap`、窗、去趋势、`nfft`、单双边和平均方式。
- 最低关心频率，以及需要分开的相邻频率。

**操作与报告**
- 段长 `T_seg = nperseg / fs` 决定名义分辨率；频率栅格间距是 `fs / nfft`。无 `nfft` 时通常为 `fs / nperseg`。
- 默认 50% 重叠；重叠增加段数，但相邻段相关，独立平均次数小于段数。Hann 是稳健默认；Hamming 可选；矩形窗主瓣窄但泄漏大。
- 报告 `nperseg`、`noverlap`、`window`、`detrend`、`nfft`、`scaling`、单双边和平均方式；非平稳问题改用 STFT/Morlet，而不是用一条 Welch 谱解释事件变化。

**易错点与正确表述**
- 频率栅格不等于真实分辨率：补零只加密栅格，不增加观测时长；实际可分辨性受段长、窗型、信噪比影响，Hann 主瓣通常比矩形窗宽。
- 不宜用整段记录时长计算 Welch 的 `Δf`；也不宜认为重叠越高越好，过高重叠会减少有效独立信息并增加计算量。
- 不宜把“窗越长旁瓣越多”作为规律；更长窗通常主瓣更窄，旁瓣电平和窗型有关。
- PSD 密度在口径、单位、单双边和归一化一致时可比，但不同段长/窗/重叠会改变偏差、方差和泄漏；不能用峰值高度代替频段功率。

**项目边界**
- `tf.welch`：`nperseg` 默认 1024，最小 16，并截到信号长度；`window` 仅 `hann`/`hamming`/`boxcar`。
- 未暴露 `noverlap`、`nfft`、`detrend`、`scaling`；使用 SciPy 默认 `noverlap=nperseg//2`、`detrend='constant'`、单边、`scaling='density'`、`average='mean'`、`nfft=nperseg`。
- planner 对静息/QC/运动想象使用 `nperseg = min(1024, max(128, n_samples // 8))`；频段功率用 `np.trapezoid(psd[mask], freqs[mask])`，mask 为 `lo <= f < hi`。
- 默认 `tf.welch` 不提供 DPSS 多窗、`median` 平均或自定义 `detrend`，这些不作为当前入口。

**依据**：SciPy `welch` 官方文档；Welch (1967)；Harris (1978)。

---

## 4. PSD 与积分功率单位

**输入/条件**
- 频率数组、PSD、原始单位（`uV`/`mV`/`V`）、`scaling`（density/spectrum）、单边/双边、`nfft` 奇偶、频段边界和积分方法。
- 需要绝对功率、相对功率还是 dB。

**操作与报告**
- 先确认缩放：`density` 是密度，频段功率用积分；`spectrum` 是每 bin 功率，按该口径求和，不能再乘 `df` 当密度积分。
- 单边密度：除 DC 外，正频率 bin 乘 2；仅当存在 Nyquist bin 时，Nyquist 不再乘 2。
- 实数 `rfft` 长度是 `N//2+1`；`N` 偶数最后一个是 Nyquist，奇数最后频率低于 Nyquist、没有 Nyquist。`nfft` 奇偶同样影响是否存在 Nyquist。
- 报告频段边界、`df`、单位、单双边和积分方法；dB 用 `10 log10(P/P_ref)`。全频带密度积分可用来与去趋势后方差做量级核对。

**公式纠错**
```text
双边密度：PSD(f_k) = |X[k]|² / (Δf · Σw²),  Δf = fs/N
单边：正频率 ×2；DC 与（仅存在时的）Nyquist ×1
N 偶：rfft 长度 N//2+1，末 bin 为 Nyquist
N 奇：rfft 长度 N//2+1（即 (N+1)/2），无 Nyquist
```

**易错点与正确表述**
- 单边 PSD 已被库乘 2 又手动乘一次；或对 DC/Nyquist 乘 2；或对奇数长度套用 Nyquist 例外。
- 把单边长度写成 `N/2+1`；正确是 `N//2+1`。或在 `spectrum` 输出上乘 `df` 再积分。
- 把 `uV²/Hz` 和 `uV²` 直接比较，或 V 与 uV 不换算；功率比用 `20 log10` 也是常见错误。
- 图谱的 PSD 公式是双边密度形式；直接用它当单边会少乘 2。`spectrum` 与 density 相差与窗/采样率有关的因子，不宜混用数值。

**项目边界**
- `tf.welch` 使用 `scaling='density'`、`return_onesided=True`；PSD 单位随输入 `Signal.units`，代码不做隐式换算；需要 uV 时先用 `preprocess.scale`。
- `_band` 使用 `lo <= f < hi` 和 `np.trapezoid`；13 Hz 属于 beta 而不属于 alpha（alpha 8–13）。低频窄带的积分精度受 `df` 和 bin 对齐影响。
- 当前没有 `nfft` 参数，`nfft=nperseg`；奇偶 Nyquist 取决于实际段长。没有单独的“PSD 单位/总功率检查”能力，报告层应写出频段、`df`、单位、单边和积分方法。

**依据**：SciPy `welch` 官方文档；Harris (1978)。单边加倍和奇偶长度规则由单边 PSD 定义推得。

---

## 5. Morlet 周期数

**输入/条件**
- 连续信号或事件锁时 epoch、`fs`、`freqs`；`n_cycles`（项目为标量）、基线窗、epoch 时间范围。
- 关心瞬态还是持续振荡；是否需要跨频率比较；边缘/COI 处理。

**操作与报告**
- 项目公式 `σ_t = n_cycles / (2π f)`；`n_cycles` 是包络内的大致周期数，决定时间/频率权衡，不是数据周期计数或显著性参数。
- 瞬态/短事件可用较小值（如 3–5），持续窄带振荡可用较大值（如 7–10）；报告每个频率的 `n_cycles`、`σ_t` 和边缘处理。
- 项目用 4σ 截断，总支撑约 `8σ_t = 4 n_cycles/(π f)`：4 Hz、`n_cycles=5` 约 1.59 s；8 Hz 约 0.80 s；30 Hz 约 0.21 s。低频更易受 epoch 长度和边缘影响。
- 基线归一化宜在功率域完成并报告口径；跨频率比较保持归一化、基线和边缘处理一致。

**易错点与正确表述**
- 把 `n_cycles` 当成数据中的周期数或“越大越显著”；或在不同频率使用同一值却假设时间分辨率相同。
- 小 `n_cycles` 得到很多竖条，不等于都是瞬态振荡；大 `n_cycles` 抹平瞬态，也不等于“没有瞬态”。
- 基线窗未经审查地包含 0 点、刺激后样本或滤波/小波边缘；dB 值直接跨条件平均/相减也不等价于在功率域处理。

**项目边界**
- `tf.cwt`：Morlet 功率，`n_cycles` 默认 5、最小 2，只支持标量；4σ、L2 归一化、`fftconvolve(mode='same')` 零填充边界；没有基线、COI 或逐频率 `n_cycles`。
- `tf.ersp`：默认 `baseline=[-0.2, 0.0]`，mask 为 `>= lo & <= hi`；先逐 epoch 做 dB 基线归一化，再跨 epoch 平均。
- **0 点默认配置是计划审查风险**：默认 baseline 窗口包含 0 点；若刺激在 0，应确认是否保留该样本、是否受滤波/小波拖尾影响。这不等于默认配置必然错误，也不意味着可以不加审查地沿用。
- planner 的 ERSP 模板当前 `freqs=[4, 8, 12, 20, 30]`，不是连续的 4–30 Hz。当前不显式检查 `freqs < Nyquist`；默认路径没有 ITPC/DFA/DPSS 输出。

**依据**：Cohen (2019)；Cohen (2014)；Tallon-Baudry & Bertrand (1999)。

---

## 6. 锁时与非锁时功率

**输入/条件**
- 事件锁时 epoch、试次数、条件、`fs`；复时频系数 `C_r(f,t)` 或已计算功率；基线、归一化和试次平衡。
- 要回答总功率、相位锁定功率、非相位锁定残差，还是相位一致性。

**操作与报告**
- `P_total = (1/R) Σ |C_r|²`；`P_evoked = |C̄|²`；`P_induced = (1/R) Σ |C_r - C̄|² = P_total - P_evoked`。分解应在线性功率域完成。
- ITPC/ITC 是相位一致性 `|(1/R) Σ exp(iφ_r)|`，不是 `P_evoked`，也不是诱导功率；报告时要明确指标、基线、dB/百分比口径和试次数。
- “锁时”指潜伏期较一致，“锁相”指跨试次相位一致；两者相关但不相同。条件比较宜保持试次数、基线和 epoch 长度一致。

**易错点与正确表述**
- 把总功率直接叫 induced power；或把 ITPC 当成功率、把 `P_evoked` 当成 ITPC。
- 先对每试次取 dB 再平均，然后声称得到“平均功率的 dB”；或在 dB 域做 `P_total - P_evoked`。
- 把时间上锁时误写成相位锁定；把非相位锁定等同于噪声；用单试次/单条件计算 ITPC 而不说明小样本偏差。

**项目边界**
- `tf.ersp` 对每个 epoch 的每个频率/时间点计算 `10 log10((P+1e-12)/(P_base+1e-12))`，再跨 epoch 平均；输出 `method='ersp_morlet'`、baseline 窗口和 dB。
- 它不输出 `P_evoked`、`P_induced` 或 ITPC，也没有“先平均复系数再取功率”的选项；`feature.erp` 是时域平均，不等同于时频分解。
- **ITPC** 需显式配置及带标签的事件试次。仅输出描述性结果，不能据此报告显著性。

**依据**：Makeig et al. (2004)；Tallon-Baudry & Bertrand (1999)；Cohen (2014)。

---

## 7. 相位同步的计算维度与零滞后限制

**输入/条件**
- 至少两个通道、连续/分段数据、`fs`、频段；参考、去伪迹/滤波、epoch 长度和试次数。
- 计算维度：同一试次内跨时间、跨试次同一时频点、跨通道/跨 epoch；指标：PLV、wPLI、PLI、coherence、imaginary coherence 等。

**操作与报告**
- 先说明维度。项目 `feature.connectivity` 是逐 epoch 在时间维计算通道对，再平均连接矩阵；它不是跨试次 ITPC。
- 计算相位前宜带通到目标频段并检查窄带假设；报告参考、去伪迹、带通、epoch、试次、指标、矩阵方向（项目为 `channel_x_channel`）和检验。
- 常用定义：`PLV = |mean exp(i(φ1-φ2))|`；`wPLI = |Σ Im(C12)| / Σ |Im(C12)|`；`PLI = |mean sign(sin(φ1-φ2))|`。

**易错点与正确表述**
- 零滞后与共同源：容积传导是瞬时扩散，常产生零相位差；共享参考也会把同一参考注入多个通道。PLV/coherence 无法区分真实零滞后相互作用和共同源/共同参考。
- wPLI/PLI/imaginary coherence 降低零滞后权重，但不能消除共同源、参考、伪迹和小样本偏差；短数据、低信噪比和滤波仍可造成假连接。
- 相位同步是统计依赖，不是解剖连接或因果；显著同步不能单独证明神经通信。眼电/肌电污染多通道时，宜先清理并比较清理前后结果。

**项目边界**
- `feature.connectivity` 支持 `wpli`/`plv`/`coherence`/`imag_coherence`，要求 `band`，可选 `pairs`；逐 epoch 的 Hilbert 解析信号，通道对在 epoch 内时间维计算，再对 epoch 平均。
- **带限限制**：`band` 只用于 `coherence` 的频段平均和标注；`wpli`/`plv`/`imag_coherence` 计算前没有按 `band` 带通。planner 默认只做 0.5–45 Hz 宽带预处理，不能仅凭 `band=[8,13]` 就把结果解释为 alpha wPLI；需要时在上游显式加 8–13 Hz 带通。
- **通道对限制**：`pairs` 当前未用于限制通道对，代码会计算所有通道对。
- **命名限制**：当前 `imag_coherence` 是逐时间点 `|Im(C12)|/|C12|` 的平均，并非标准频域 imaginary coherence 的虚部相干定义，不宜直接与 Nolte 等文献的指标等同。
- `stats.connectivity_test` 可做独立通道相位随机化 pair 级 p 值，默认 100 次（50–2000），没有跨 pair FDR，也不是默认模板步骤。

**依据**：Bastos & Schoffelen (2016)；Vinck et al. (2011)；Nolte et al. (2004)；Stam et al. (2007)。

---

## 8. 检验族与簇解释

**输入/条件**
- 设计：被试间、被试内/配对、混合或组水平；交换单位：被试、试次、会话、条件。
- 检验族（通道 × 时间 × 频率 × 连接对 × 特征）、置换次数、种子、统计量、尾别、聚类阈值、邻接和校正方法。

**操作与报告**
- 置换检验的合法性来自零假设下的可交换性。独立被试间宜交换被试标签；被试内/配对宜在被试内交换条件或做符号翻转；组水平先汇总每个被试再交换被试级标签。
- 把同一被试的多个 trial 当成独立样本是伪重复，会低估标准误；这类“置换单位”错误不能靠增加置换次数修正。
- 报告 `N_perm`、种子、统计量、尾别、最小可达 p（约 `1/(N_perm+1)`）、校正方法和效应量。500 次置换的最小 p 约 0.002。
- cluster permutation 应先定义阈值、邻接/聚类规则和簇统计量，再在每次置换中取最大簇统计量构造零分布；报告阈值、邻接、簇质量/范围、p 和效应方向。

**易错点与正确表述**
- 簇级解释：显著簇表示在控制簇级 FWER 后可以拒绝全局无效应，不是簇内每点都显著，也不等于簇边界/峰值位置/潜伏期可精确推断。
- 簇 p 值依赖初始阈值、邻接、尾别、置换方案和簇统计量；簇内可含不显著点，相邻小簇也可能合并。宜同时给出未阈值化效应图、方向/大小和簇 p。
- Bonferroni/最大统计量/簇置换通常控制 FWER；BH 控制 FDR。不宜把 FDR 的 q 值、Bonferroni p 和 cluster p 混用；检验族应覆盖所有被解释的通道/时间/频率/连接对/特征。

**项目边界**
- `stats.permutation_test`：逐特征组间检验，默认 500 次、`fdr_bh`，可设 `none`；双样本为标准化均值差，多组为组间平方和统计量；默认按独立样本置换。`paired=True` 目前只给出“没有配对键、按独立样本运行”的 warning，没有实现配对/区组置换。
- `stats.cluster_permutation`：代码存在但不在默认模板、本阶段未做端到端验证；只支持两组，默认阈值 `std(stat)`，默认邻接为按特征索引的一维链，自定义 `adjacency` 才能形成所需时空邻接；没有组/被试区组交换，也没有 max-t 输出。
- `stats.connectivity_test`：pair 级 p 值没有跨 pair FDR，不是默认连接模板步骤。
- **max-T 最大统计量校正** 需显式配置 `metadata.eeg_optional.max_t`，仅用于符合条件的两条件配对设计。

**依据**：FieldTrip 聚类检验常见问题（P0）；Maris & Oostenveld (2007)；Sassenhagen & Draschkow (2019)；Nichols & Holmes (2002)；Benjamini & Hochberg (1995)。

---

## 权威来源

### P0：题目指定并已核对
- SciPy `scipy.signal.welch`：<https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html>。默认值、`scaling`、单边负频率合并；DC/Nyquist 例外和奇偶长度由定义推得。
- FieldTrip “Clusterstats interpretation”：<https://www.fieldtriptoolbox.org/faq/stats/clusterstats_interpretation/>。簇级推断和显著簇解释边界。

### P1：方法学
- 滤波：Widmann, Schröger & Maess (2015), *J Neurosci Methods* 250:34–46, <https://doi.org/10.1016/j.jneumeth.2014.08.002>；de Cheveigné & Nelken (2019), *Neuron* 102:280–293, <https://doi.org/10.1016/j.neuron.2019.02.039>。
- ICA/事件动力学：Jung et al. (2000), *Psychophysiology* 37:163–178, <https://doi.org/10.1111/1469-8986.3720163>；Makeig et al. (2004), *Trends Cogn Sci* 8:204–210, <https://doi.org/10.1016/j.tics.2004.03.008>。
- 谱估计：Welch (1967), *IEEE Trans Audio Electroacoust* 15:70–73, <https://doi.org/10.1109/TAU.1967.1161901>；Harris (1978), *Proc IEEE* 66:51–83, <https://doi.org/10.1109/PROC.1978.10837>。
- 时频/诱发：Cohen (2019), *NeuroImage* 199:81–86, <https://doi.org/10.1016/j.neuroimage.2019.05.048>；Tallon-Baudry & Bertrand (1999), *Trends Cogn Sci* 3:151–162, <https://doi.org/10.1016/S1364-6613(99)01299-1>。
- 连接：Bastos & Schoffelen (2016), *Front Syst Neurosci* 9:175, <https://doi.org/10.3389/fnsys.2015.00175>；Vinck et al. (2011), *NeuroImage* 55:1548–1565, <https://doi.org/10.1016/j.neuroimage.2011.01.055>；Nolte et al. (2004), *Clin Neurophysiol* 115:2292–2307, <https://doi.org/10.1016/j.clinph.2004.04.029>；Stam et al. (2007), *Hum Brain Mapp* 28:1178–1193, <https://doi.org/10.1002/hbm.20346>。
- 统计：Maris & Oostenveld (2007), *J Neurosci Methods* 164:177–190, <https://doi.org/10.1016/j.jneumeth.2007.03.024>；Sassenhagen & Draschkow (2019), *Psychophysiology* 56:e13335, <https://doi.org/10.1111/psyp.13335>；Nichols & Holmes (2002), *Hum Brain Mapp* 15:1–25, <https://doi.org/10.1002/hbm.1058>；Benjamini & Hochberg (1995), *J R Stat Soc B* 57:289–300, <https://doi.org/10.1111/j.2517-6161.1995.tb02031.x>。

### P2：教材
- Cohen, M. X. (2014). *Analyzing Neural Time Series Data: Theory and Practice*. MIT Press. ISBN 978-0-262-01987-3.
- Delorme & Makeig (2004), *J Neurosci Methods* 134:9–21, <https://doi.org/10.1016/j.jneumeth.2003.10.009>。
