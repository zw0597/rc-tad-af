"""Core of rctad: timeline construction, monotone alert decoder, endpoint accounting, HMM smoothing.

The implementation is identical to the analysis code of the accompanying study (alertlib.py and
smooth_streams.py), restricted to what a monitoring service needs to calibrate and run a rule.

Data model
----------
A *window table* has one row per fixed-length ECG window (e.g. 30 s) with columns
    patient_id, record_id, start_sec, end_sec, prob            (required)
    af_fraction                                                (calibration data only: share of the window
                                                                inside reference AF, 0..1)
Windows of one record are consecutive in time; a new record starts a new sequence.
Reference episodes are maximal runs of windows with af_fraction >= 0.5, or can be supplied explicitly.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

DELTAS = (0.0, 0.1, 0.2)
GAPS = (0, 1, 2)
DURS = (1, 2, 4)
SHAPES = list(itertools.product(DELTAS, GAPS, DURS))
LAMBDAS = np.round(np.concatenate([[0.0, 0.002, 0.005, 0.01], np.arange(0.02, 0.10, 0.01),
                                   np.arange(0.10, 0.951, 0.025), [0.96, 0.97, 0.98, 0.99]]), 4)
COVERAGE = 0.5          # an episode is detected when alerts cover >= 50% of it
ALERT_PRECISION = 0.5   # an alert is true when reference AF covers >= 50% of it
FIELDS = ("n_ep", "missed", "n_pred", "n_false", "pred_af_sec", "fp_sec")


@dataclass
class Timeline:
    frame: pd.DataFrame
    seq_start: np.ndarray
    seq_code: np.ndarray
    patient_code: np.ndarray
    patients: np.ndarray
    duration: np.ndarray
    true_fraction: np.ndarray
    obs_sec: np.ndarray
    ep_patient: np.ndarray
    ep_cover: sparse.csr_matrix
    has_reference: bool = field(default=True)


def runs_with_breaks(mask: np.ndarray, seq_start: np.ndarray):
    m = mask.astype(bool)
    prev = np.r_[False, m[:-1]] & ~seq_start
    nxt = np.r_[m[1:], False] & ~np.r_[seq_start[1:], True]
    return np.flatnonzero(m & ~prev), np.flatnonzero(m & ~nxt) + 1


def build_timeline(windows: pd.DataFrame) -> Timeline:
    """Sort windows, derive sequences and (if af_fraction is present) reference episodes."""
    need = {"patient_id", "record_id", "start_sec", "end_sec"}
    missing = need - set(windows.columns)
    if missing:
        raise ValueError(f"window table lacks columns {sorted(missing)}")
    f = windows.sort_values(["patient_id", "record_id", "start_sec"]).reset_index(drop=True)
    key = f["patient_id"].astype(str) + "|" + f["record_id"].astype(str)
    seq_code = pd.factorize(key)[0]
    seq_start = np.r_[True, seq_code[1:] != seq_code[:-1]]
    patients, patient_code = np.unique(f["patient_id"].astype(str).to_numpy(), return_inverse=True)
    duration = (f["end_sec"] - f["start_sec"]).to_numpy(float)
    has_ref = "af_fraction" in f
    tf = f["af_fraction"].to_numpy(float) if has_ref else np.zeros(len(f))
    obs = np.bincount(patient_code, weights=duration, minlength=len(patients))
    rows, cols, vals, ep_patient = [], [], [], []
    if has_ref:
        s, e = runs_with_breaks(tf >= 0.5, seq_start)
        for k, (a, b) in enumerate(zip(s, e)):
            n = b - a
            rows += [k] * n; cols += list(range(a, b)); vals += [1.0 / n] * n
            ep_patient.append(patient_code[a])
    cover = sparse.csr_matrix((vals, (rows, cols)), shape=(len(ep_patient), len(f)))
    return Timeline(f, seq_start, seq_code, patient_code, patients, duration, tf, obs,
                    np.asarray(ep_patient, int), cover, has_ref)


def decode(p: np.ndarray, lam: float, shape: tuple[float, int, int], tl: Timeline) -> np.ndarray:
    """Alert mask. shape = (delta, gap, dur): runs of p >= lam that reach lam + delta, merged across gaps of
    <= gap windows, kept if >= dur windows. Monotone: raising lam can only remove alert windows."""
    delta, gap, dur = shape
    if lam <= 0:
        return np.ones(len(p), dtype=bool)
    onset = min(lam + delta, 0.995)
    starts, ends = runs_with_breaks(p >= lam, tl.seq_start)
    if len(starts) == 0:
        return np.zeros(len(p), dtype=bool)
    peak = np.maximum.reduceat(np.where(p >= lam, p, -1.0), starts)
    keep = peak >= onset
    starts, ends = starts[keep], ends[keep]
    if gap > 0 and len(starts) > 1:
        same = tl.seq_code[starts[1:]] == tl.seq_code[ends[:-1] - 1]
        close = same & ((starts[1:] - ends[:-1]) <= gap)
        starts, ends = starts[np.r_[True, ~close]], ends[np.r_[~close, True]]
    if dur > 1:
        keep = (ends - starts) >= dur
        starts, ends = starts[keep], ends[keep]
    out = np.zeros(len(p) + 1, dtype=np.int32)
    np.add.at(out, starts, 1); np.add.at(out, ends, -1)
    return np.cumsum(out[:-1]) > 0


def alert_intervals(pred: np.ndarray, tl: Timeline) -> pd.DataFrame:
    s, e = runs_with_breaks(pred, tl.seq_start)
    f = tl.frame
    return pd.DataFrame({"patient_id": f["patient_id"].to_numpy()[s], "record_id": f["record_id"].to_numpy()[s],
                         "start_sec": f["start_sec"].to_numpy()[s], "end_sec": f["end_sec"].to_numpy()[e - 1]})


def patient_counts(pred: np.ndarray, tl: Timeline) -> np.ndarray:
    n = len(tl.patients)
    detected = (tl.ep_cover @ pred.astype(float)) >= COVERAGE - 1e-9
    n_ep = np.bincount(tl.ep_patient, minlength=n)
    missed = np.bincount(tl.ep_patient, weights=~detected, minlength=n)
    s, e = runs_with_breaks(pred, tl.seq_start)
    if len(s):
        cs_af = np.r_[0, np.cumsum(tl.duration * tl.true_fraction)]
        cs_d = np.r_[0, np.cumsum(tl.duration)]
        true_alert = (cs_af[e] - cs_af[s]) >= ALERT_PRECISION * (cs_d[e] - cs_d[s]) - 1e-9
        pc = tl.patient_code[s]
        n_pred = np.bincount(pc, minlength=n); n_false = np.bincount(pc, weights=~true_alert, minlength=n)
    else:
        n_pred = np.zeros(n); n_false = np.zeros(n)
    pred_sec = np.bincount(tl.patient_code, weights=tl.duration * pred, minlength=n)
    fp_sec = np.bincount(tl.patient_code, weights=tl.duration * (1 - tl.true_fraction) * pred, minlength=n)
    return np.stack([n_ep, missed, n_pred, n_false, pred_sec, fp_sec], axis=1).astype(float)


def cvar(v: np.ndarray, q: float = 0.90) -> float:
    if len(v) == 0:
        return float("nan")
    k = max(1, int(math.ceil((1 - q) * len(v))))
    return float(np.mean(np.sort(v)[-k:]))


def objective(fa24: np.ndarray, fp_hours24: np.ndarray, tail_weight: float = 0.5) -> float:
    """Alert-load objective: mean + w * CVaR0.9 of false alerts per 24 h + mean false-alarm hours per 24 h."""
    return float(fa24.mean() + tail_weight * cvar(fa24) + fp_hours24.mean())


# ------------------------------------------------------------------ HMM smoothing
def hmm_transitions(tl: Timeline) -> tuple[float, float]:
    """Stay probabilities P(AF->AF), P(nonAF->nonAF) from reference labels of a *training* timeline."""
    y = (tl.true_fraction >= 0.5).astype(int)
    idx = np.flatnonzero(~tl.seq_start)
    frm, to = y[idx - 1], y[idx]
    stay1 = 1 - np.sum((frm == 1) & (to == 0)) / max(1, np.sum(frm == 1))
    stay0 = 1 - np.sum((frm == 0) & (to == 1)) / max(1, np.sum(frm == 0))
    return float(np.clip(stay1, 1e-6, 1 - 1e-6)), float(np.clip(stay0, 1e-6, 1 - 1e-6))


def smooth(p: np.ndarray, tl: Timeline, stay1: float, stay0: float, lag: int | None = None) -> np.ndarray:
    """Posterior P(AF_t | stream) of a two-state HMM with emission ratio p/(1-p).
    lag=None: forward-backward over each record (offline); lag=k: causal fixed-lag smoother using k future
    windows (k=0 is the forward filter)."""
    pc = np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1 - 1e-6)
    seq = tl.seq_code
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    lens = np.diff(np.r_[starts, len(p)])
    S, T = len(starts), int(lens.max())
    pos = np.arange(len(p)) - np.repeat(starts, lens); row = np.repeat(np.arange(S), lens)
    A = np.array([[stay0, 1 - stay0], [1 - stay1, stay1]])
    L = lag if lag is not None else T
    E = np.ones((S, T + L, 2)); E[row, pos, 0] = 1 - pc; E[row, pos, 1] = pc
    f = np.zeros((S, T, 2)); a = 0.5 * E[:, 0]; f[:, 0] = a / a.sum(-1, keepdims=True)
    for t in range(1, T):
        a = (f[:, t - 1] @ A) * E[:, t]; f[:, t] = a / a.sum(-1, keepdims=True)
    if lag is None:
        b = np.ones((S, T, 2))
        valid = np.zeros((S, T), bool); valid[row, pos] = True
        for t in range(T - 2, -1, -1):
            n_ = (E[:, t + 1] * b[:, t + 1]) @ A.T
            n_ = n_ / n_.sum(-1, keepdims=True)
            b[:, t] = np.where(valid[:, t + 1, None], n_, 1.0)
        g = b
    else:
        g = np.ones((S, T, 2))
        for k in range(lag, 0, -1):
            g = (E[:, k:k + T] * g) @ A.T; g = g / g.sum(-1, keepdims=True)
    post = f[..., 1] * g[..., 1] / (f[..., 0] * g[..., 0] + f[..., 1] * g[..., 1])
    return post[row, pos]
