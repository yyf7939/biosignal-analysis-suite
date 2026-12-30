# 学习、迁移、融合和外部验证

只在明确选定相应方法后构建依赖。下表是各方法的参数对象。训练、拟合表征、拟合域对齐或训练后融合必须在方法参数中显式设置 `allow_training: true`。不把增强数据或全样本拟合出的表征自动接入交叉验证。

| 方法名 | 能力 | 参数示例 | 输入与限制 |
|---|---|---|---|
| 滤波器组共空间模式 `fbcsp` | `ml.spatial_eval` | `{"allow_training":true,"cv":5,"classifier":"logreg","n_components":4}` | EEG 多通道、二分类事件。折内 4–32 Hz 分频带 CSP，剔除达到奈奎斯特频率的频带。 |
| 黎曼切空间分类 `riemannian` | `ml.spatial_eval` | `{"allow_training":true,"cv":5,"classifier":"lda"}` | EEG 多通道、至少两类事件。使用切空间近似。 |
| 数据增强 `augment` | `dl.augment` | `{"copies":2,"shift":3,"noise":0.01,"window_s":2}` | EEG/EMG/ECG。输出独立增强分段，保留原始样本来源。可设置缩放系数 `scale`、通道丢弃率 `channel_dropout` 和随机种子 `seed`。未指定增强变换时，默认随机循环平移最多 1 个采样点。 |
| 自监督学习 `self_supervised` | `dl.self_supervised` | `{"allow_training":true,"window_s":2,"mask_ratio":0.2,"n_components":8}` | EEG/EMG/ECG。遮挡后做线性 PCA，无需标签，至少 3 个分段。 |
| 域适应 `domain_adapt` | `dl.domain_adapt` | `{"allow_training":true,"source":"day1","target":"day2","window_s":2,"regularization":0.00001}` | 同模态的两个信号 ID，通道和顺序须一致。每域至少两个窗，输出对齐到源域的目标时域特征。 |
| 多模态融合 `multimodal` | `fusion.multimodal` | `{"mode":"features","signal_ids":["brain","muscle"],"synchronized":true,"window_s":2}` | 至少两个不同模态且时间零点已同步。拼接时域特征。决策融合用 `{"mode":"late","signal_ids":["brain","muscle"],"synchronized":true,"allow_training":true,"cv":5}`，各模态需对应的多类事件，使用每个模态的折外分类概率。 |
| 外部验证 `external_validate` | `ml.external_validate` | `{"feature_names":["C3_mean","C3_std"],"classes":["left","right"]}` | EEG/EMG/ECG 有标签事件。示例为两列模型，按声明顺序从时域特征中选择。类别按模型顺序声明为字符串。若模型缺少特征名或类别属性，结果元数据会标注未核验。 |

分段默认取不重叠的 2 秒固定窗。数据增强和自监督学习可指定 `"epoch":"events"` 使用事件窗。空间分类、决策融合和外部验证始终使用事件窗，遵循请求的 `metadata.epoch`。分类分折由既有防泄漏策略决定，样本和标签不足时阻断。对于融合，必须明确声明已同步，核对样本时间、顺序、标签、分组及类别顺序，不能代替采集设备间的时钟校正。

外部模型文件单独写入本次请求的 `metadata.external_model_path`，再由操作者用 `--trust-model` 指定相同的可信 `.joblib` 文件。仅在请求中填路径无法授权加载。预测前要按训练时的单位、预处理、通道和列名准备独立数据，确保样本没有参与训练。时域特征名采用通道名和后缀，以 `_` 连接，后缀见 `feature.time_domain`。
