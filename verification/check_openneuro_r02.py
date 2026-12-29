"""Verify the real run from original BrainVision bytes and signed-off plan outputs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal

from biosig.persistence import BlobStore
from verification.openneuro_r02 import BASE, STEM, table


def check(source, work):
    if not __debug__:
        raise RuntimeError("assertions required")
    run = work / "run"
    manifest = json.loads((run / "manifest.json").read_bytes())
    state = json.loads((run / "run_state.json").read_bytes())
    assert (manifest["status"], manifest["delivery_status"]) == ("success", "complete")
    assert all(s["status"] == "success" for s in manifest["steps"])
    store = BlobStore(run)
    outputs = {}
    for step in manifest["steps"]:
        item = store.read_checkpoint(state["checkpoints"][step["step_id"]])
        outputs[step["capability"]] = item["outputs"]
    figures = json.loads((run / "figure_index.json").read_bytes())["figures"]
    for fig in figures:
        assert hashlib.sha256((run / fig["png"]).read_bytes()).hexdigest() == fig["sha256"]
        assert (run / fig["svg"]).is_file()
    raw = np.fromfile(source / BASE / (STEM + "_eeg.eeg"), "<f4").reshape(-1, 9).T[:8].astype(float)
    qc = outputs["qc.signal_quality"]["signal"]
    assert qc.sfreq == 256 and qc.units == "uV"
    np.testing.assert_array_equal(qc.data, raw)
    band = signal.sosfiltfilt(signal.butter(4, [.5, 45], btype="bandpass", fs=256, output="sos"), raw)
    notch = signal.filtfilt(*signal.iirnotch(60, 30, fs=256), band)
    ref = notch - notch.mean(axis=0)
    np.testing.assert_allclose(outputs["filter.bandpass"]["signal"].data, band, atol=1e-9)
    np.testing.assert_allclose(outputs["filter.notch"]["signal"].data, notch, atol=1e-9)
    np.testing.assert_allclose(outputs["preprocess.reference"]["signal"].data, ref, atol=1e-9)
    ica = outputs["artifact.ica"]
    clean = ica["signal"].data
    assert clean.shape == raw.shape and np.isfinite(clean).all()
    if not ica["components"]["converged"]:
        np.testing.assert_array_equal(clean, outputs["preprocess.reference"]["signal"].data)
        assert not ica["components"]["removed_components"]
    # Direct periodograms, periodic Hann window, overlap of 512 samples.
    spec = outputs["tf.welch"]["spectral"]
    frames = np.lib.stride_tricks.sliding_window_view(clean, 1024, axis=1)[:, ::512]
    hann = np.hanning(1025)[:-1]
    fft = np.fft.rfft((frames - frames.mean(-1, keepdims=True)) * hann, axis=-1)
    power = (np.abs(fft) ** 2).mean(axis=1) / (256 * (hann ** 2).sum())
    power[:, 1:-1] *= 2
    freqs = np.fft.rfftfreq(1024, 1 / 256)
    np.testing.assert_array_equal(spec.freqs, freqs)
    np.testing.assert_allclose(spec.psd, power, rtol=1e-9, atol=1e-11)
    alpha = np.trapezoid(power[:, 32:52], dx=.25, axis=1)
    np.testing.assert_allclose(alpha, spec.band_power["alpha"], atol=1e-10)
    # Rebuild epochs using one-based sample numbers instead of onsets.
    events = table(source / BASE / (STEM + "_events.tsv"))
    trials, labels = [], []
    for row in events:
        if row["value"] not in ("1", "2"):
            continue
        i = int(row["sample"]) - 1
        if i < 51 or i + 205 > clean.shape[1]:
            continue
        trial = clean[:, i - 51:i + 205]
        if np.max(np.ptp(trial, axis=1)) <= 150:
            trials.append(trial - trial[:, :52].mean(axis=-1, keepdims=True))
            labels.append(row["value"])
    x = np.stack(trials)
    epochs = outputs["epoch.events"]["epochs"]
    np.testing.assert_array_equal(epochs.labels, labels)
    np.testing.assert_allclose(epochs.data, x, atol=1e-10)
    diff = x[np.equal(labels, "2")].mean(0) - x[np.equal(labels, "1")].mean(0)
    erp = outputs["feature.erp"]["erp"]
    assert erp.metadata["contrast"] == ["2", "1"] and erp.units == "uV"
    np.testing.assert_allclose(erp.data, diff, atol=1e-10)
    pz = qc.ch_names.index("PZ")
    corr = np.corrcoef(raw)
    return dict(steps=len(manifest["steps"]), figures=len(figures), raw_events=len(events),
                retained=dict(Counter(labels)), ica=ica["components"], alpha_mean=float(alpha.mean()),
                alpha_by_channel=dict(zip(qc.ch_names, alpha.tolist())), frames=frames.shape[1],
                pz_300_500_ms=float(diff[pz, 51+77:51+129].mean()),
                high_raw_correlations={f"{qc.ch_names[i]}-{qc.ch_names[j]}": float(corr[i, j])
                                       for i, j in zip(*np.where(np.triu(corr, 1) > .99))},
                psd_max_error=float(np.max(abs(spec.psd - power))),
                erp_max_error=float(np.max(abs(erp.data - diff))))


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2])), ensure_ascii=False, indent=2))
