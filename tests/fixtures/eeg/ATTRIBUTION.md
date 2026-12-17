# EEG fixture attribution

`bci2000_s001r04.edf` is an unmodified 64-channel EEGMMIDB recording
(S001R04), downloaded from PhysioNet EEG Motor Movement/Imagery Dataset 1.0.0
(ODC-By 1.0). Original file SHA-256:
`3D161F88E1C00632585287D2CE584C2BC0F08862438EB255EA8723E00FAC693D`.

`standard_s001r04.edf`, `standard_s001r04.bdf` and `bids/` are format-conversion
fixtures derived from that real recording. They are not simulated signals; they
exist to exercise standard EDF, BDF and BIDS readers with real channel names,
sampling rate and T0/T1/T2 events.

## Git baseline approval

This directory is the only reviewed exception to the repository's
raw-recording deny-list. The source dataset is public and de-identified
(PhysioNet EEGMMIDB 1.0.0, ODC-By 1.0); every file is below 5 MiB; the source
attribution and checksums are retained here. Do not add other subject
recordings to the repository. See `docs/09-provenance-and-release.md`.

## Checksums

| file | bytes | SHA-256 |
|---|---:|---|
| `bci2000_s001r04.edf` | 2596896 | `3d161f88e1c00632585287d2ce584c2bc0f08862438eb255ea8723e00fac693d` |
| `standard_s001r04.edf` | 2576640 | `6f8b9d076538121b3223a7f9d5d29ab6aaf99e37818fa9be46d116daa0df7780` |
| `standard_s001r04.bdf` | 3856640 | `79fecee73d17371aae2d9f0574837e0f2173cc5492dd75b9c29f772ec6e81ff1` |
| `standard_s001r04.edf.events.json` | 3395 | `ce5ed18625fac04b3c10fea47d0f99ab31e6cfc94b629ec675900d90612e9e48` |
| `standard_s001r04.bdf.events.json` | 3395 | `ce5ed18625fac04b3c10fea47d0f99ab31e6cfc94b629ec675900d90612e9e48` |
| `bids/sub-01/eeg/sub-01_task-motor_eeg_eeg.edf` | 2576640 | `6f8b9d076538121b3223a7f9d5d29ab6aaf99e37818fa9be46d116daa0df7780` |
| `bids/sub-01/eeg/sub-01_task-motor_eeg_eeg.edf.events.json` | 3395 | `ce5ed18625fac04b3c10fea47d0f99ab31e6cfc94b629ec675900d90612e9e48` |
