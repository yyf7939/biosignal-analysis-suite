"""Generate a small, reproducible paired EEG max-T request.

The generated directory contains four synthetic NPZ records (two subjects,
background/arithmetic), one JSON request with ``multitaper`` and ``max_t``
(plus a displayable ITPC view), and no dependency on historic runs.

Example (from the repository root)::

    python examples/eeg_optional_paired_demo.py --out runs/paired-demo
    python examples/confirmed_run.py --request runs/paired-demo/request.json --out runs/paired-demo/run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CHANNELS = ["Fz", "Cz", "Pz", "C3", "C4", "F3", "F4", "Oz"]
SFREQ = 128.0
SECONDS = 12.0
EVENT_LABELS = ("background", "arithmetic")


def _write_record(path: Path, subject: str, task: str, seed: int, seconds: float = SECONDS) -> None:
    rng = np.random.default_rng(seed)
    n_samples = int(round(SFREQ * seconds))
    times = np.arange(n_samples) / SFREQ
    data = rng.normal(scale=2.0, size=(len(CHANNELS), n_samples))
    # The two tasks differ in alpha/beta amplitude, but both contain a
    # phase-stable 10 Hz burst after each event so the ITPC view is readable.
    alpha_amp = 5.0 if task == "background" else 3.5
    beta_amp = 2.5 if task == "background" else 3.5
    subject_phase = 0.15 if subject == "s01" else 0.55
    data += alpha_amp * np.sin(2.0 * np.pi * 10.0 * times + subject_phase)
    data += beta_amp * np.sin(2.0 * np.pi * 18.0 * times + 0.2 * subject_phase)
    events = []
    for index in range(8):
        onset = 0.8 + index * 1.0
        events.append(
            {
                "onset": round(onset, 6),
                "label": EVENT_LABELS[index % len(EVENT_LABELS)],
                "duration": 0.4,
            }
        )
        burst = (times >= onset) & (times < onset + 0.4)
        phase = 2.0 * np.pi * 10.0 * (times[burst] - onset)
        data[:, burst] += 3.0 * np.sin(phase + subject_phase)
    np.savez_compressed(
        path,
        data=data,
        sfreq=SFREQ,
        ch_names=np.asarray(CHANNELS),
        units="uV",
        events=json.dumps(events),
    )


def _request(records: list[dict]) -> dict:
    return {
        "request_id": "eeg_optional_paired_demo",
        "goal": "EEG 配对静息与心算的 DPSS 频带功率，显式 max-T 推断，并附 ITPC 解释视图。",
        "signals": records,
        "constraints": {"abort_on_ambiguous": False},
        "outputs": ["report", "figures", "metrics"],
        "metadata": {
            "paired_analysis": True,
            "epoch": {
                "tmin": -0.2,
                "tmax": 0.6,
                "baseline": [-0.2, 0.0],
                "reject_uv": 500.0,
            },
            "eeg_optional": {
                "itpc": {
                    "freqs_hz": [8.0, 10.0, 12.0],
                    "n_cycles": 5,
                    "n_resamples": 20,
                    "epoch_tmin_s": -0.2,
                    "epoch_tmax_s": 0.6,
                },
                "multitaper": {"nw": 3, "k": 5},
                "max_t": {
                    "contrast": ["background", "arithmetic"],
                    "bands": ["alpha", "beta"],
                    "n_permutations": 64,
                },
            },
        },
        "seed": 20261218,
        "user_role": "researcher",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/eeg_optional_paired_demo"),
        help="directory for generated NPZ files and request.json",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace generated files if the output directory is non-empty",
    )
    parser.add_argument("--with-additions", action="store_true",
                        help="also generate a shorter third pair and add.json for biosig extend")
    parser.add_argument("--with-seed-data", action="store_true",
                        help="generate an independent two-pair study plus a DPSS parameter change")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()) and not args.force:
        parser.error(f"{out} is non-empty; pass --force to replace generated files")
    out.mkdir(parents=True, exist_ok=True)

    records = []
    subjects = ("s01", "s02", "s03") if args.with_additions else ("s01", "s02")
    if args.with_seed_data:
        subjects = ("s01", "s02", "s03", "s04")
    for subject_index, subject in enumerate(subjects):
        for task_index, task in enumerate(EVENT_LABELS):
            filename = f"{subject}_{task}.npz"
            _write_record(
                out / filename,
                subject,
                task,
                seed=3000 + subject_index * 10 + task_index,
                seconds=10.0 if subject == "s03" else SECONDS,
            )
            records.append(
                {
                    "signal_id": f"{subject}_{task}",
                    "path": filename,
                    "modality_hint": "EEG",
                    "units": "uV",
                    "metadata": {"subject_id": subject, "task": task},
                }
            )
    if args.with_seed_data:
        (out / "new-data.json").write_text(json.dumps({"signals": records[4:]}, indent=2), encoding="utf-8")
        (out / "changes.json").write_text(
            json.dumps({"eeg_optional": {"multitaper": {"nw": 2.5, "k": 4}}}, indent=2), encoding="utf-8",
        )
    if args.with_additions:
        (out / "add.json").write_text(
            json.dumps({"signals": records[4:6]}, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    records = records[:4]
    request_path = out / "request.json"
    request_path.write_text(
        json.dumps(_request(records), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"generated {out}")
    print(f'next: python examples/confirmed_run.py --request "{request_path}" --out "{out / "run"}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
