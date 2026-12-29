"""Causal preprocessing of the evaluation session for online evaluation.

Training keeps the offline preprocessing: MNE's zero-phase FIR band-pass and
MNE resampling, both run over the whole continuous recording. Both look ahead in
time (the zero-phase filter by half its length, about 0.8 s for a 4 Hz low
edge), which an online system cannot do. When a run is scored online
(``tta_mode: online`` or ``online_eval: true``) with ``causal_online_test:
true``, the evaluation session of the target subject is therefore preprocessed
again, from the raw recording, so that every sample depends only on earlier
samples:

* band-pass: the same MNE FIR design as in training (same band edges,
  transition bands, length and window, hence the same magnitude response),
  converted to minimum phase and run forward with ``scipy.signal.lfilter``.
  The filter state starts from the first sample of the recording (steady state
  for a constant input), so there is neither edge padding nor look-ahead;
* common average reference: instantaneous, so it is applied as in training;
* resampling: trials are cut at the native rate and every q-th sample is kept
  (q = native rate / target rate, an integer). The causal band-pass is the
  anti-alias filter: its stop band starts below the new Nyquist frequency
  (checked by ``check_anti_alias``).

Everything fitted on earlier data (z-score statistics of the source training
trials, the RA reference of the earlier target sessions) is applied unchanged to
the causal trials; nothing is fitted on them.
"""
import numpy as np

# Stored with every causal OpenBMI file; a file built with another method is rebuilt.
METHOD = "minimum-phase FIR (MNE design, scipy lfilter) + window decimation, v1"


def _mne_auto_high_transition(h_freq, sfreq):
    """MNE's ``h_trans_bandwidth="auto"``: min(max(0.25 h, 2), sfreq / 2 - h)."""
    return min(max(0.25 * h_freq, 2.0), sfreq / 2.0 - h_freq)


def decimation_factor(native_sfreq, target_sfreq):
    """Integer q with native = q * target, or ValueError."""
    ratio = float(native_sfreq) / float(target_sfreq)
    factor = int(round(ratio))
    if factor < 1 or abs(ratio - factor) > 1e-6:
        raise ValueError(f"Causal resampling keeps every q-th sample and needs an integer ratio; "
                         f"{native_sfreq} Hz -> {target_sfreq} Hz is {ratio:g}.")
    return factor


def check_anti_alias(native_sfreq, target_sfreq, h_freq):
    """The band-pass stop band must start at or below the new Nyquist frequency."""
    if decimation_factor(native_sfreq, target_sfreq) == 1:
        return
    if h_freq is None:
        raise ValueError("Causal decimation needs a low-pass edge (high_cut) as anti-alias filter.")
    stop = h_freq + _mne_auto_high_transition(h_freq, native_sfreq)
    if stop > target_sfreq / 2.0 + 1e-9:
        raise ValueError(f"The band-pass stop band starts at {stop:g} Hz, above the Nyquist "
                         f"frequency {target_sfreq / 2:g} Hz of the {target_sfreq} Hz signal.")


def minimum_phase_filter(sfreq, l_freq, h_freq):
    """MNE's FIR band-pass of the training preprocessing, in its minimum-phase (causal) form."""
    import mne

    return mne.filter.create_filter(None, sfreq, l_freq, h_freq, phase="minimum",
                                    fir_design="firwin", verbose="ERROR")


def causal_band_pass(raw, l_freq, h_freq):
    """In place: forward-only minimum-phase FIR on every channel of a preloaded Raw.

    For a Braindecode ``Preprocessor(causal_band_pass, apply_on_array=False, ...)``.
    """
    from scipy.signal import lfilter, lfilter_zi

    if l_freq is None and h_freq is None:
        return raw
    taps = minimum_phase_filter(raw.info["sfreq"], l_freq, h_freq)
    initial = lfilter_zi(taps, 1.0)

    def run(signal):
        filtered, _ = lfilter(taps, 1.0, signal, zi=initial * signal[0])
        return filtered

    raw.load_data()
    raw.apply_function(run, channel_wise=True)
    return raw


def decimate(X, factor):
    """Keep every ``factor``-th sample of trials X [n, C, T] (from the first one)."""
    return X if factor == 1 else np.ascontiguousarray(X[..., ::factor])


def same_trials(name, y_causal, y_offline):
    """The causal trials must be the evaluation trials, in the same order."""
    y_causal, y_offline = np.asarray(y_causal), np.asarray(y_offline)
    if y_causal.shape != y_offline.shape or not np.array_equal(y_causal, y_offline):
        raise RuntimeError(f"{name}: the causally preprocessed evaluation session does not have the "
                           f"trials of the offline one ({len(y_causal)} vs {len(y_offline)} trials, "
                           "or different labels/order).")
