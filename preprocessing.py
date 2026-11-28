"""
preprocessing.py - NinaPro DB1 EMG preprocessing, reusable for any subject.

Pipeline (same for every subject):
    1. load_subject      : read the .mat file (emg, re-aligned labels)
    2. lowpass           : optional zero-phase low-pass (the DB1 signal is already a rectified envelope at 100 Hz)
    3. segment_trials    : cut one trial per (movement, repetition) using restimulus / rerepetition
    4. trial_qc          : quality-control table (duration, activity, robust z-scores, hard / soft flags)
    5. drop_failed_trials: remove the trials that fail the HARD rules

One-call usage:
    from preprocessing import preprocess_subject
    out = preprocess_subject("S2_A1_E1.mat")
    out["trials"], out["qc"], out["emg_f"], ...

Part 2 (27 subjects):
    from preprocessing import preprocess_all_subjects
    subjects = preprocess_all_subjects("data/")      # looks for S<k>_A1_E1.mat, k = 1..27
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt

# ----------------------------- default parameters ---------------------------
FS = 100                 # Hz (NinaPro DB1 EMG)
N_CH = 10                # 10 electrodes
N_CLASSES = 12           # movements of exercise 1 (0 = rest)
N_REPS = 10
APPLY_LOWPASS = True
LOWPASS_HZ = 20
MIN_TRIAL_S = 1.0        # hard rule: shorter trials are removed
FLAT_FRACTION = 0.05     # hard rule: activity < 5 % of the subject's median trial -> removed
SOFT_OUTLIER_Z = 3.5     # soft rule: flagged only (robust z-score within class)


# ----------------------------- loading --------------------------------------
def load_subject(path):
    """Load one NinaPro DB1 .mat file -> dict with the arrays used in the project."""
    mat = sio.loadmat(path)
    return dict(
        subject=int(mat["subject"].item()),
        exercise=int(mat["exercise"].item()),
        emg=mat["emg"].astype(float),            # (n_samples, 10)
        restim=mat["restimulus"].ravel(),        # movement label re-aligned to the real movement
        rerep=mat["rerepetition"].ravel(),       # repetition index matching `restim`
    )


# ----------------------------- signal processing ----------------------------
def lowpass(x, fc=LOWPASS_HZ, fs=FS, order=4):
    """Zero-phase Butterworth low-pass; negative values created by the filter are clipped to 0."""
    sos = butter(order, fc, btype="low", fs=fs, output="sos")
    return np.clip(sosfiltfilt(sos, x, axis=0), 0, None)


def contiguous_regions(mask):
    """(start, stop) of each contiguous True run in a boolean mask."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    return [(int(g[0]), int(g[-1]) + 1) for g in groups]


def segment_trials(emg, restim, rerep, n_classes=N_CLASSES, n_reps=N_REPS):
    """One trial per (class, repetition): contiguous block where restim == class and rerep == rep.
    Returns (trials, issues). Missing trials are reported in `issues` instead of crashing,
    which matters when looping over 27 subjects."""
    trials, issues = [], []
    for lab in range(1, n_classes + 1):
        for r in range(1, n_reps + 1):
            regions = contiguous_regions((restim == lab) & (rerep == r))
            if not regions:
                issues.append((lab, r, "missing")); continue
            if len(regions) > 1:
                issues.append((lab, r, f"{len(regions)} fragments -> keeping the longest"))
            a, b = max(regions, key=lambda ab: ab[1] - ab[0])
            trials.append(dict(trial_id=len(trials), label=lab, rep=r, start=a, stop=b, data=emg[a:b]))
    return trials, issues


# ----------------------------- quality control ------------------------------
def _robust_z(v):
    v = np.asarray(v, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / (mad if mad > 0 else 1.0)


def trial_qc(trials, emg_ref, fs=FS, min_trial_s=MIN_TRIAL_S,
             flat_fraction=FLAT_FRACTION, soft_z=SOFT_OUTLIER_Z):
    """QC table, one row per trial.
    hard_fail -> trial must be removed ; soft_flag -> trial is only flagged for inspection.
    `emg_ref` (the subject's full filtered recording) is used to normalise each channel's activity,
    so subjects with different electrode gains are treated the same way."""
    ref_rms = np.sqrt((emg_ref ** 2).mean(0))
    rows = []
    for tr in trials:
        x = tr["data"]
        rows.append(dict(trial_id=tr["trial_id"], label=tr["label"], rep=tr["rep"],
                         dur_s=len(x) / fs,
                         activity=np.sqrt((x ** 2).mean()),
                         activity_norm=np.mean(np.sqrt((x ** 2).mean(0)) / ref_rms),
                         has_nan=bool(np.isnan(x).any())))
    qc = pd.DataFrame(rows)
    if qc.empty:
        return qc
    qc["z_act"] = qc.groupby("label")["activity_norm"].transform(lambda v: _robust_z(np.log(v)))
    qc["z_dur"] = qc.groupby("label")["dur_s"].transform(_robust_z)
    med_act = qc["activity_norm"].median()
    qc["hard_fail"] = qc.has_nan | (qc.dur_s < min_trial_s) | (qc.activity_norm < flat_fraction * med_act)
    qc["soft_flag"] = (qc.z_act.abs() > soft_z) | (qc.z_dur.abs() > soft_z)
    return qc


def drop_failed_trials(trials, qc):
    """Keep only the trials that pass the hard rules."""
    keep = set(qc.loc[~qc.hard_fail, "trial_id"])
    return [tr for tr in trials if tr["trial_id"] in keep]


# ----------------------------- one-call pipelines ---------------------------
def preprocess_subject(path, apply_lowpass=APPLY_LOWPASS, lowpass_hz=LOWPASS_HZ, fs=FS,
                       min_trial_s=MIN_TRIAL_S, flat_fraction=FLAT_FRACTION,
                       soft_z=SOFT_OUTLIER_Z, drop_failed=True, verbose=True):
    """Full pipeline for one subject. Returns a dict:
       subject, emg (raw), emg_f (preprocessed), restim, rerep,
       trials_all (every trial found), qc (QC table of trials_all),
       trials (trials kept; = trials_all if drop_failed=False), issues."""
    d = load_subject(path)
    emg = d["emg"]
    if np.isnan(emg).any() or np.isinf(emg).any():
        raise ValueError(f"{path}: NaN / Inf in emg")
    emg_f = lowpass(emg, lowpass_hz, fs) if apply_lowpass else emg.copy()
    trials_all, issues = segment_trials(emg_f, d["restim"], d["rerep"])
    qc = trial_qc(trials_all, emg_f, fs, min_trial_s, flat_fraction, soft_z)
    trials = drop_failed_trials(trials_all, qc) if drop_failed else trials_all
    if verbose:
        print(f"subject {d['subject']}: {len(trials_all)} trials found, "
              f"{int(qc.hard_fail.sum())} removed (hard), {int((qc.soft_flag & ~qc.hard_fail).sum())} flagged (soft)"
              + (f", issues: {issues}" if issues else ""))
    return dict(subject=d["subject"], emg=emg, emg_f=emg_f, restim=d["restim"], rerep=d["rerep"],
                trials_all=trials_all, qc=qc, trials=trials, issues=issues)


def preprocess_all_subjects(folder, subjects=range(1, 28), pattern="S{}_A1_E1.mat", **kwargs):
    """Part 2: run the identical pipeline on every subject. Returns {subject_id: result dict}."""
    folder, out = Path(folder), {}
    for s in subjects:
        f = folder / pattern.format(s)
        if not f.exists():
            print(f"[skip] {f} not found"); continue
        out[s] = preprocess_subject(f, **kwargs)
    return out
