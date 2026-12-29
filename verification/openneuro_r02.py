"""Offline single-record acceptance for OpenNeuro ds003190 1.0.1, run from the repo root."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter

import numpy as np

STEM = "sub-01_ses-01_task-cnos_run-4"
BASE = Path("sub-01/ses-01/eeg")
URL = "https://s3.amazonaws.com/openneuro.org/ds003190/"
DOI = "10.18112/openneuro.ds003190.v1.0.1"
PINNED = {
    "CHANGES": "e386dd0ca445259d9766c4339bf6ca9d7cc00f69a9d1eff07c20a37813669ccb",
    "dataset_description.json": "660a51cb5743ecedf63e6ca41e00cec6cac2347c6c182d4e3a04269339523f90",
    "README": "e48773ad934f598e75210f5431ea884ab174316d01526242600297cf6fa27838",
    "LICENSE": "06d886d93e0ed466dc5ad0957d8333dcedcd3d6a0b10fbc7e63abf8a958770d1",
    "_eeg.eeg": "ac12a40b46c672ff74f2147e7e23f9f9122affd4a46c00bbcf5c8720110f656c",
    "_eeg.json": "bab1d9da4e6f11a03d511a2777dbc6d4e8378bac4fec4ce7ddaa7ff0ec1b7c1d",
    "_channels.tsv": "611af9acebf3d7f71cb78482242c96fc2c2cc48e5932febe373abfc0d6fe75f6",
    "_eeg.vhdr": "05e73532f57ac8fb32877594fe85a070963b237194c86750c4dbf67d8c57933b",
    "_eeg.vmrk": "9508bce5e4641fa4bddcb69668a2201d7910929a8b1c526cbe482ef3cfdc0924",
    "_events.tsv": "074ef1ba71fa7939ec7f0ff6c8c124cef56f8706d74fee48eefddb222e31df5f",
}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def prepare(root, work):
    files, checks = {}, {}
    for name, expected in PINNED.items():
        rel = BASE / (STEM + name) if name.startswith("_") else Path(name)
        files[name] = path = root / rel
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected != actual:
            raise ValueError(f"source changed: {rel}")
        checks[rel.as_posix()] = dict(url=URL + rel.as_posix(), sha256=actual, bytes=path.stat().st_size)
    description = json.loads(files["dataset_description.json"].read_bytes())
    assert description["DatasetDOI"] == DOI and description["License"] == "CC0"
    header = dict(line.split("=", 1) for line in files["_eeg.vhdr"].read_text().splitlines() if "=" in line)
    assert (header["DataOrientation"], header["BinaryFormat"]) == ("MULTIPLEXED", "IEEE_FLOAT_32")
    channels = [header[f"Ch{i}"].split(",") for i in range(1, 10)]
    names = [c[0] for c in channels]
    assert names == [row["name"] for row in table(files["_channels.tsv"])]
    assert names[-1] == "Timestamp" and all(c[2:] == ["1"] for c in channels)
    sidecar = json.loads(files["_eeg.json"].read_bytes())
    fs = 1e6 / float(header["SamplingInterval"])
    assert fs == sidecar["SamplingFrequency"] == 256
    data = np.fromfile(files["_eeg.eeg"], dtype="<f4").reshape(-1, int(header["NumberOfChannels"]))[:, :8].T
    assert np.isfinite(data).all() and data.shape[1] == fs * sidecar["RecordingDuration"]
    rows = table(files["_events.tsv"])
    markers = [line.split("=", 1)[1].split(",") for line in files["_eeg.vmrk"].read_text().splitlines()
               if line.startswith("Mk")]
    for event, marker in zip(rows, markers, strict=True):
        assert marker[:3] == [event["type"], event["value"], event["sample"]]
        assert float(event["onset"]) * fs == int(event["sample"]) - 1
    selected = [r for r in rows if r["value"] in ("1", "2")]
    folder = work / "input" / BASE
    folder.mkdir(parents=True)
    np.savez(folder / (STEM + "_eeg.npz"), data=data, ch_names=names[:-1], units="uV", sfreq=fs)
    sidecar.update(EEGChannelCount=8, MiscChannelCount=0,
                   ConversionNote="EEG per README; unit inferred from BrainVision default, channels.tsv unknown")
    save(folder / (STEM + "_eeg.json"), sidecar)
    with (folder / (STEM + "_events.tsv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(selected)
    save(work / "source.json", dict(dataset=description, files=checks, channels=names, sfreq=fs,
                                    samples=data.shape[1], events=Counter(r["value"] for r in rows),
                                    selected=len(selected), note=sidecar["ConversionNote"]))
    save(work / "request.json", dict(request_id="ds003190_r4", goal="EEG 基础分析、频谱和 ERP",
         signals=[dict(signal_id="brain", path=str(work / "input"), modality_hint="EEG")],
         metadata={"analysis_mode": "full", "epoch": {"tmin": -.2, "tmax": .8,
                   "baseline": [-.2, 0], "reject_uv": 150.}}, seed=42))


def invoke(work, command, *args):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
               PYTHONPATH=str(Path.cwd()), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for key in ["BIOSIG_SEEDS_DIR", "BIOSIG_RULES_DIR", "MPLCONFIGDIR", "TEMP", "TMP"]:
        (work / key).mkdir(exist_ok=True)
        env[key] = str(work / key)
    with (work / (command + ".json")).open("wb") as out, (work / (command + ".log")).open("wb") as err:
        subprocess.run([sys.executable, "-B", "-m", "biosig", command, "--request",
                        str(work / "request.json"), "--json", *args], check=True, stdout=out, stderr=err, env=env)


def main(root, work):
    if not __debug__:
        raise RuntimeError("assertions required")
    work.mkdir(parents=True)
    prepare(root, work)
    invoke(work, "plan")
    plan = json.loads((work / "plan.json").read_bytes())
    steps = {s["capability"]: s["params"] for s in plan["steps"]}
    print(json.dumps(steps, ensure_ascii=False)[:1800], flush=True)
    assert steps["feature.erp"]["contrast"] == ["2", "1"]
    assert steps["filter.notch"]["freq"] == steps["qc.signal_quality"]["line_freq"] == 60
    assert {"tf.welch", "artifact.ica", "feature.eeg_basic"} <= steps.keys()
    assert not any(k.startswith(("ml.", "dl.")) for k in steps)
    invoke(work, "run", "--confirm-plan", plan["metadata"]["analysis_preview"]["confirmation_token"],
           "--out", str(work / "run"), "--require-complete")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
