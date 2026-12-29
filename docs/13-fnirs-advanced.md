# fNIRS 进阶分析与显式调用

0.4.0 本地开发版，尚未完成整体验收。输入沿用 [SNIRF、CSV/TSV 和 NPZ 指南](11-fnirs-input.md)。[范围说明](10-fnirs-analysis-scope.md) 列出各专项的前提，[基础流程](12-fnirs-methods.md) 说明光强、光密度和血红蛋白变化的处理顺序。

## 选择本次要做的分析

“分析任务态 fNIRS”仍只做基础分析。文件名、事件名、静息态标记、标签、已有短距离通道、空间坐标和历史处理记录都不会开启专项。明确要求“分析 fNIRS 任务响应曲线”会追加分块平均。“只做任务 GLM，不做连接”保留质控、必要处理和 GLM。拟合 GLM 不包含分块平均、组间比较或显著性检验。

建议在请求顶层的 `metadata.fnirs_advanced` 逐项列出要执行的编号。空对象 `{}` 表示按该方法的默认值和输入条件执行，省略编号表示没有通过这一入口选用。也可在顶层 `intent_hints` 写入 `["fnirs.glm"]`，或在目标中明确点名方法。自然语言只识别部分表达，混合信号时请分句注明模态，复杂条件优先用配置。**始终先看预览**，检查方法、适用通道、窗口和推断开关。

以下示例只拟合一个任务模型。将文件、条件及通道名换成实际值。两个条件的系数差由权重给出。

```json
{
  "request_id": "task01",
  "goal": "只做 fNIRS 任务 GLM，不做连接",
  "signals": [{"signal_id": "s01", "modality_hint": "FNIRS", "path": "task.snirf"}],
  "metadata": {
    "analysis_mode": "only",
    "fnirs_advanced": {
      "glm": {
        "conditions": ["A", "B"],
        "contrasts": {"A-B": {"A": 1, "B": -1}}
      }
    }
  }
}
```

```powershell
biosig plan --request request.json
biosig run --request request.json --out runs/task01 --confirm-plan "<本次预览的确认码>" --require-complete
```

- 默认在完整基础分析上追加点名的项目。`metadata.analysis_mode` 可指定 `full` 或 `only`。只做某个专项时仍检查质量。明确排除的方法优先于配置、提示和目标里的同名请求。避免给出相互矛盾的指令。
- `metadata.fnirs` 仅调整基础处理的 `bandpass`、`detrend`、`dpf`。每条 `signals[].metadata.fnirs` 描述该文件的采集信息。被试、组别、时钟或辅助生理信号写在 `signals[].metadata`，不放进方法配置。
- 可以为每个方法单独设置 `channels`，使用该处理层的确切通道名。逐记录方法应用于所有光学记录，跨记录方法汇总输入。仅在选用 `multimodal` 时将 EEG 引入光学专项。
- 多个去噪方法按下表顺序串联。只运行点名的环节，其余分析分别读取校正后的信号。去噪未完整交付时，后续依赖它的分析也列为未交付。不要将原始输入或部分校正当作完整校正结果。
- `glm` 和 `compare` 默认只报告估计值或描述性差异。需要推断时在对应方法下明确写 `"inference": true`。同时启用两个方法时分别指定。仅提出显著性检验而未指定检验对象时需要补充目标。
- 未知编号、无效字段或错误的参数类型会阻止规划。缺少必要数据时，报告保留已有依据的结果，列出未交付项目和原因。严格模式下未完整交付返回状态码 2。

## 方法目录

| 目的 | 可单独指定的编号 | 参数与限制 |
|---|---|---|
| 运动和干扰校正 | `tddr`、`wavelet`、`spline`、`short`、`physio` | [运动校正、短距及同步生理回归](15-fnirs-network.md) |
| 事件响应与任务模型 | `block`、`glm` | [窗口、条件、对比、序列相关与多重比较](14-fnirs-task.md) |
| 区域及空间 | `roi`、`laterality`、`registration`、`activation`、`reconstruction` | 见下文 |
| 频域与网络 | `alff`、`psd`、`connectivity`、`coherence`、`dynamic`、`graph` | [频带、有效段、滑窗和图指标](15-fnirs-network.md) |
| 比较、同步及预测 | `compare`、`synchrony`、`multimodal`、`classify`、`regress` | [被试、配对、时钟与留一验证](16-fnirs-group.md) |

## 区域与空间方法

以下片段均放在请求顶层的 `metadata.fnirs_advanced` 内。各方法独立输出。配准结果不会静默改变下游的坐标，侧化也不会额外生成 ROI 曲线。

### ROI 汇总和侧化

```json
{
  "laterality": {
    "regions": {"左": ["S1-D1 HbO", "S2-D1 HbO"], "右": ["S3-D2 HbO", "S4-D2 HbO"]},
    "left": "左",
    "right": "右"
  }
}
```

- `roi` 需要 `regions`。区域内的通道应具有相同组分或波长、长短距标记和参考。仅在所有成员均有效的时刻取算术均值，报告曲线、有效点数、均值和总体标准差。
- `laterality` 另需 `left` 和 `right` 指向两个同类型、通道不重叠的区域。在左右同步有效点计算两条区域曲线的全程均方根 L、R，给出 (L−R)/(L+R)。正值表示左侧 RMS 更大。分母为零时无定义。该量受参考和预处理影响，不能解释为任务侧化的显著性。

### 标志点配准

`registration` 要求原坐标中的 `landmarks`、目标坐标中的 `target_mm` 和目标坐标系名 `frame`。两组数组每行一个三维点，单位均为毫米，至少三对同序、非共线的对应点。输入通道需要 `position_mm`。去中心化后使用 [SciPy Rotation.align_vectors](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.align_vectors.html) 求旋转，再恢复平移。报告通道目标坐标和标志点 RMS 残差，结果对象保存旋转矩阵与平移。模型不含缩放、镜像或非刚体形变。

### 任务响应图

`"activation": {"condition": "A", "baseline": [-2, 0], "response": [0, 15]}` 要求事件标签匹配，并提供三维 `position_mm` 或二维 `position_2d_mm`。事件起点按最近的样本对齐，恰好在两个样本中间时取后一采样点。基线与响应窗相对该起点，以秒表示，左闭右开。逐通道计算每个有效事件的响应均值减基线均值，再对有效事件等权平均。三维坐标取 XY 投影，与二维示意分开显示。颜色表示观测通道的描述性差值，不能据此定位皮层或判定显著性。

### 三维线性逆解

`reconstruction` 只接受与前向模型一致的 ΔOD。需要以下四个参数。

| 字段 | 约束 |
|---|---|
| `channels` | 至少 3 个同波长、同类通道，顺序与矩阵行一致 |
| `sensitivity` | 有限的通道 × 体素灵敏度矩阵 A，秩至少 3，不能有全零行或列 |
| `voxels_mm` | 体素 × 3 的毫米坐标，顺序与矩阵列一致，坐标不重复 |
| `regularization` | 有限正数 λ，对应目标函数 ‖Ax−y‖² + λ‖x‖² |

仅使用所有指定通道共同有效的样本。对 A 做奇异值分解，各奇异值 s 的逆解权重为 s/(s²+λ)。报告每个体素估计时间序列的 RMS 及三维散点图，量纲由模型决定。已有 ΔOD 须明确 `log_base` 为 `"10"` 或 `"e"`，并自行核实与模型的对数底、参考、几何和单位一致。仅有 Hb 时不会反推 ΔOD。

未选去噪时可读取基础流程的中间 ΔOD。同步要求去噪和重建时，请将处理层明确限定为 ΔOD，例如“只做 ΔOD、TDDR 和三维重建”，避免在换算后的 Hb 上校正。没有匹配模型时不生成体素图。该方法不生成个体头模型，也不验证解剖定位精度。

## 复用与变更

先按 [复用说明](12-fnirs-methods.md) 核对新数据。种子沿用确认过的方法与配置。事件方法还会核对标签，已审核的映射绑定原事件序列，源文件保持不变。

`--changes` 文件可用 `{"fnirs_advanced":{"block":null,"glm":{"inference":true}}}` 移除分块平均并为 GLM 指定推断。也可写 `{"add_methods":["fnirs.alff"],"remove_methods":["fnirs.psd"]}`。方法增删或推断开关改变后重新预览确认。仅执行指定项目的种子在基础与进阶范围间切换时需新建计划。
