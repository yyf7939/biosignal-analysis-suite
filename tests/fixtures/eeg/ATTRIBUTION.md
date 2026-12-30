# 脑电测试数据来源与许可

`bci2000_s001r04.edf` 是从 PhysioNet EEG Motor Movement/Imagery Dataset 1.0.0（EEGMMIDB）下载的 64 通道脑电记录 S001R04。原文件未经修改，采用 ODC-By 1.0 许可。原始文件的 SHA-256 校验值为
`3D161F88E1C00632585287D2CE584C2BC0F08862438EB255EA8723E00FAC693D`。

`standard_s001r04.edf`、`standard_s001r04.bdf` 和 `bids/` 中的文件均由该记录转换得到。测试使用真实的通道名称、采样率和 T0/T1/T2 事件，验证标准 EDF、BDF 和 BIDS 读取器。

## 纳入版本控制的范围

本目录是仓库禁止提交原始记录这一规则下唯一通过审核的例外。数据集已公开并去除身份标识，每个文件均小于 5 MiB，来源、许可和校验值保留在本页。请勿向仓库添加其他受试者的记录。详见 [Git 安全基线与发布方案](../../../docs/09-provenance-and-release.md)。

## 文件校验值

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `bci2000_s001r04.edf` | 2596896 | `3d161f88e1c00632585287d2ce584c2bc0f08862438eb255ea8723e00fac693d` |
| `standard_s001r04.edf` | 2576640 | `6f8b9d076538121b3223a7f9d5d29ab6aaf99e37818fa9be46d116daa0df7780` |
| `standard_s001r04.bdf` | 3856640 | `79fecee73d17371aae2d9f0574837e0f2173cc5492dd75b9c29f772ec6e81ff1` |
| `standard_s001r04.edf.events.json` | 3395 | `ce5ed18625fac04b3c10fea47d0f99ab31e6cfc94b629ec675900d90612e9e48` |
| `standard_s001r04.bdf.events.json` | 3395 | `ce5ed18625fac04b3c10fea47d0f99ab31e6cfc94b629ec675900d90612e9e48` |
| `bids/sub-01/eeg/sub-01_task-motor_eeg_eeg.edf` | 2576640 | `6f8b9d076538121b3223a7f9d5d29ab6aaf99e37818fa9be46d116daa0df7780` |
| `bids/sub-01/eeg/sub-01_task-motor_eeg_eeg.edf.events.json` | 3395 | `ce5ed18625fac04b3c10fea47d0f99ab31e6cfc94b629ec675900d90612e9e48` |
