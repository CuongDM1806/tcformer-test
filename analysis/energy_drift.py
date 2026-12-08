"""Energy drift of the target's evaluation session(s) after RA with the session-1 reference.

For each target subject: fit the RA reference (OAS covariances, Riemannian mean) on its
reference session(s), whiten every trial of both the reference and evaluation session(s),
and divide the median trial energy (sum of squares) of the evaluation trials by that of the
reference trials. The raw ratio (no whitening) is written too.

    BCI IV-2a   reference: session T       evaluation: session E
    BCI IV-2b   reference: sessions 1-3    evaluation: sessions 4-5
    Zhou2016    reference: sessions 1-2    evaluation: session 3
    OpenBMI     reference: session 1       evaluation: session 2

Reads ssm-dan-main/data (BCI IV mat/ files and the OpenBMI cache) and writes
analysis/energy_drift.csv. No training.

    python analysis/energy_drift.py [path/to/ssm-dan-main]
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "ssm-dan-main"
sys.path.insert(0, str(ROOT))
from ssm_dan.data.alignment import whitener  # noqa: E402  (numpy/scipy/sklearn only)

FS = 250


def bciciv_trials(path, n_eeg, start_s, stop_s):
    """Trials [n, C, T] of every run of one BCI IV mat file (MOABB event window)."""
    runs = loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
    runs = [runs] if not isinstance(runs, np.ndarray) else runs
    out = []
    for run in runs:
        onsets = np.atleast_1d(run.trial).astype(int) - 1
        if onsets.size == 0:
            continue
        X = run.X[:, :n_eeg].T
        a, b = int(start_s * FS), int(stop_s * FS)
        out += [X[:, t + a:t + b] for t in onsets]
    return np.stack(out)


def zhou_session(subject, session):
    """Zhou2016 trials of one session (runs A and B): 14 EEG channels, 8-30 Hz, 0.5-5.0 s after cue.

    The samples are read straight from the Neuroscan file (int32, channel-interleaved, between
    the header and the event table), because two files carry a corrupt sample count in their
    header; MNE supplies the channel names, calibrations and cue annotations.
    """
    import mne
    import struct
    out = []
    for run in "AB":
        path = ROOT / f"data/MNE-zhou-2016/subject_{subject}/{session}{run}.cnt"
        info = mne.io.read_raw_cnt(path, data_format="int32", preload=False, verbose="ERROR")
        n_ch = len(info.ch_names)
        raw_bytes = path.read_bytes()
        event_pos = struct.unpack("<i", raw_bytes[886:890])[0]
        start = 900 + 75 * n_ch
        n = (event_pos - start) // (4 * n_ch)
        X = np.frombuffer(raw_bytes[start:start + n * 4 * n_ch], dtype="<i4").reshape(n, n_ch).T
        X = X * info._cals[:, None] * 1e6
        keep = [i for i, c in enumerate(info.ch_names) if not c.startswith("VEO")]
        sf = info.info["sfreq"]
        X = mne.filter.filter_data(X[keep], sf, 8.0, 30.0, verbose="ERROR")
        for onset, desc in zip(info.annotations.onset, info.annotations.description):
            if desc in ("1", "2", "3"):
                t = int(round(onset * sf)) + int(0.5 * sf)
                if t + int(4.5 * sf) <= X.shape[1]:  # skip a cue too close to the end
                    out.append(X[:, t:t + int(4.5 * sf)])
    return np.stack(out)


def ratios(ref, ev):
    energy = lambda X: np.median(np.einsum("nct,nct->n", X, X))
    W = whitener(ref)
    white = lambda X: np.einsum("cd,ndt->nct", W, X)
    return energy(white(ev)) / energy(white(ref)), energy(ev) / energy(ref)


rows = []
for s in range(1, 10):
    d = ROOT / "data/BCICIV_2a/mat"
    r, raw = ratios(bciciv_trials(d / f"A{s:02d}T.mat", 22, 2, 6),
                    bciciv_trials(d / f"A{s:02d}E.mat", 22, 2, 6))
    rows.append(("bcic2a", s, r, raw))
    d = ROOT / "data/BCICIV_2b/mat"
    r, raw = ratios(bciciv_trials(d / f"B{s:02d}T.mat", 3, 3, 7),
                    bciciv_trials(d / f"B{s:02d}E.mat", 3, 3, 7))
    rows.append(("bcic2b", s, r, raw))
    print("BCI", s, flush=True)
for s in range(1, 5):
    ref = np.concatenate([zhou_session(s, 1), zhou_session(s, 2)])
    r, raw = ratios(ref, zhou_session(s, 3))
    rows.append(("zhou2016", s, r, raw))
    print("Zhou2016", s, flush=True)
for s in range(1, 55):
    z = np.load(ROOT / f"data/openbmi/openbmi_S{s:02d}.npz")
    r, raw = ratios(z["X1"].astype(np.float64), z["X2"].astype(np.float64))
    rows.append(("openbmi", s, r, raw))
    print("OpenBMI", s, flush=True)

df = pd.DataFrame(rows, columns=["dataset", "subject_id", "energy_ratio", "raw_energy_ratio"])
df.to_csv(HERE / "energy_drift.csv", index=False)
print(df.groupby("dataset")[["energy_ratio", "raw_energy_ratio"]].median())
print("OpenBMI ratio > 2:", int((df[df.dataset == "openbmi"].energy_ratio > 2).sum()))
