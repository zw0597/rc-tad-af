"""Vectorised temporal alert decoding and patient-level endpoint accounting.

Decoder family (all operators are increasing in the threshold lambda, so the
per-episode coverage is non-increasing and the per-patient miss loss is
non-decreasing in lambda):
  1. hysteresis: runs of p >= lambda that contain at least one p >= lambda+Delta
  2. merge runs separated by <= g windows (same temporal sequence)
  3. drop runs shorter than d windows
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binom

DELTAS = (0.0, 0.1, 0.2)
GAPS = (0, 1, 2)
DURS = (1, 2, 4)
SHAPES = list(itertools.product(DELTAS, GAPS, DURS))
# Clinically admissible shapes: AF episodes are defined from 30 s, so rules that
# require alerts longer than 60 s (d = 4) cannot detect guideline-defined short
# episodes and are excluded from every selection procedure (18 shapes).
ACTIVE_RAW = [i for i, s in enumerate(SHAPES) if s[2] <= 2]
# Combined family: index s < NS is the raw stream, NS + s the HMM-smoothed stream
# (forward-backward posterior with transitions cross-fitted on the probe's training patients).
NS = len(SHAPES)
ACTIVE = ACTIVE_RAW + [NS + i for i in ACTIVE_RAW]


def shape_name(sg: int):
    return SHAPES[sg] if sg < NS else ("HMM",) + SHAPES[sg - NS]
LAMBDAS = np.round(np.concatenate([[0.0, 0.002, 0.005, 0.01], np.arange(0.02, 0.10, 0.01), np.arange(0.10, 0.951, 0.025), [0.96, 0.97, 0.98, 0.99]]), 4)
# LAMBDAS[0] = 0 is the formal always-on fallback (zero miss loss); it is never
# returned as an operating rule and signals abstention.
COVERAGE = 0.5
ALERT_PRECISION = 0.5
FIELDS = ("n_ep", "missed", "n_pred", "n_false", "pred_af_sec", "fp_sec")


@dataclass
class Timeline:
    """Sorted windows of one dataset with fixed reference structures."""
    frame: pd.DataFrame
    seq_start: np.ndarray        # bool, first window of a temporal sequence
    seq_code: np.ndarray         # int sequence id per window
    patient_code: np.ndarray     # int patient id per window
    patients: np.ndarray         # patient labels (index = code)
    duration: np.ndarray         # window duration (s)
    af_any: np.ndarray           # window overlaps any reference AF (for false-alert matching)
    true_af_sec: np.ndarray      # per patient
    obs_sec: np.ndarray          # per patient
    ep_patient: np.ndarray       # per reference episode -> patient code
    ep_cover: sparse.csr_matrix  # episodes x windows, overlap seconds / episode duration


def build_timeline(frame: pd.DataFrame, native: pd.DataFrame | None = None,
                   min_native_sec: float = 30.0) -> Timeline:
    f = frame.sort_values(["patient_id", "seq_id", "start_sec"]).reset_index(drop=True)
    seq_key = f["patient_id"].astype(str) + "|" + f["seq_id"].astype(str)
    seq_code = pd.factorize(seq_key)[0]
    seq_start = np.r_[True, seq_code[1:] != seq_code[:-1]]
    patients, patient_code = np.unique(f["patient_id"].astype(str).to_numpy(), return_inverse=True)
    duration = (f["end_sec"] - f["start_sec"]).to_numpy(float)
    true_fraction = f["true_fraction"].to_numpy(float)
    af_any = true_fraction > 0
    n_pat = len(patients)
    true_af_sec = np.bincount(patient_code, weights=duration * true_fraction, minlength=n_pat)
    obs_sec = np.bincount(patient_code, weights=duration, minlength=n_pat)
    rows, cols, vals, ep_patient = [], [], [], []
    if native is None:
        # window-derived reference episodes: maximal runs of positive windows per sequence
        lab = f["true_label"].to_numpy(int)
        starts, ends = runs_with_breaks(lab == 1, seq_start)
        for e, (s, t) in enumerate(zip(starts, ends)):
            length = t - s
            rows.extend([e] * length)
            cols.extend(range(s, t))
            vals.extend([1.0 / length] * length)
            ep_patient.append(patient_code[s])
    else:
        nat = native[native["duration_sec"].astype(float) >= min_native_sec]
        by_rec = {r: g for r, g in f.groupby(f["source_record_id"].astype(str), sort=False)}
        e = 0
        for ep in nat.itertuples(index=False):
            g = by_rec.get(str(ep.source_record_id))
            if g is None:
                continue
            st = g["start_sec"].to_numpy(float)
            en = g["end_sec"].to_numpy(float)
            ov = np.clip(np.minimum(en, ep.end_sec) - np.maximum(st, ep.start_sec), 0, None)
            hit = np.flatnonzero(ov > 0)
            dur = float(ep.end_sec - ep.start_sec)
            rows.extend([e] * len(hit))
            cols.extend(g.index.to_numpy()[hit].tolist())
            vals.extend((ov[hit] / dur).tolist())
            ep_patient.append(patient_code[g.index[0]])
            e += 1
    ep_cover = sparse.csr_matrix((vals, (rows, cols)), shape=(len(ep_patient), len(f)))
    tl = Timeline(f, seq_start, seq_code, patient_code, patients, duration, af_any,
                  true_af_sec, obs_sec, np.asarray(ep_patient, int), ep_cover)
    tl.true_fraction = true_fraction
    return tl


def runs_with_breaks(mask: np.ndarray, seq_start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = mask.astype(bool)
    prev = np.r_[False, m[:-1]] & ~seq_start
    nxt = np.r_[m[1:], False] & ~np.r_[seq_start[1:], True]
    starts = np.flatnonzero(m & ~prev)
    ends = np.flatnonzero(m & ~nxt) + 1
    return starts, ends


def decode(p: np.ndarray, lam: float, shape: tuple[float, int, int], tl: Timeline) -> np.ndarray:
    delta, gap, dur = shape
    if lam <= 0:
        return np.ones(len(p), dtype=bool)
    onset = min(lam + delta, 0.995)
    starts, ends = runs_with_breaks(p >= lam, tl.seq_start)
    if len(starts) == 0:
        return np.zeros(len(p), dtype=bool)
    # reduceat spans [start_i, start_{i+1}); windows between runs are masked to -1
    peak = np.maximum.reduceat(np.where(p >= lam, p, -1.0), starts)
    keep = peak >= onset
    starts, ends = starts[keep], ends[keep]
    if gap > 0 and len(starts) > 1:
        same_seq = tl.seq_code[starts[1:]] == tl.seq_code[ends[:-1] - 1]
        close = same_seq & ((starts[1:] - ends[:-1]) <= gap)
        group = np.r_[0, np.cumsum(~close)]
        new_starts = starts[np.r_[True, ~close]]
        new_ends = ends[np.r_[~close, True]]
        starts, ends = new_starts, new_ends
    if dur > 1:
        keep = (ends - starts) >= dur
        starts, ends = starts[keep], ends[keep]
    out = np.zeros(len(p) + 1, dtype=np.int32)
    np.add.at(out, starts, 1)
    np.add.at(out, ends, -1)
    return np.cumsum(out[:-1]) > 0


def patient_counts(pred: np.ndarray, tl: Timeline) -> np.ndarray:
    """Return (n_patients, 5) array with FIELDS."""
    n_pat = len(tl.patients)
    cover = tl.ep_cover @ pred.astype(float)
    detected = cover >= COVERAGE - 1e-9
    n_ep = np.bincount(tl.ep_patient, minlength=n_pat)
    missed = np.bincount(tl.ep_patient, weights=~detected, minlength=n_pat)
    starts, ends = runs_with_breaks(pred, tl.seq_start)
    if len(starts):
        # An alert is true only if reference AF covers at least ALERT_PRECISION of
        # its duration (symmetric to the 50% episode-coverage criterion); this
        # prevents long alerts from being counted as true by touching brief AF.
        cs_af = np.r_[0, np.cumsum(tl.duration * tl.true_fraction)]
        cs_dur = np.r_[0, np.cumsum(tl.duration)]
        overlaps = (cs_af[ends] - cs_af[starts]) >= ALERT_PRECISION * (cs_dur[ends] - cs_dur[starts]) - 1e-9
        pc = tl.patient_code[starts]
        n_pred = np.bincount(pc, minlength=n_pat)
        n_false = np.bincount(pc, weights=~overlaps, minlength=n_pat)
    else:
        n_pred = np.zeros(n_pat)
        n_false = np.zeros(n_pat)
    pred_sec = np.bincount(tl.patient_code, weights=tl.duration * pred, minlength=n_pat)
    fp_sec = np.bincount(tl.patient_code, weights=tl.duration * (1.0 - tl.true_fraction) * pred, minlength=n_pat)
    return np.stack([n_ep, missed, n_pred, n_false, pred_sec, fp_sec], axis=1).astype(float)


def grid_counts(p: np.ndarray, tl: Timeline) -> np.ndarray:
    """(n_shapes, n_lambdas, n_patients, 5) counts for one probability vector."""
    p = np.nan_to_num(p.astype(float), nan=0.0)
    out = np.zeros((len(SHAPES), len(LAMBDAS), len(tl.patients), len(FIELDS)))
    for si, shape in enumerate(SHAPES):
        for li, lam in enumerate(LAMBDAS):
            out[si, li] = patient_counts(decode(p, float(lam), shape, tl), tl)
    return out


# ----------------------------------------------------------------- summaries
def cvar(values: np.ndarray, q: float = 0.90) -> float:
    if len(values) == 0:
        return float("nan")
    k = max(1, int(math.ceil((1 - q) * len(values))))
    return float(np.mean(np.sort(values)[-k:]))


def patient_table(c: np.ndarray, tl: Timeline, idx: np.ndarray) -> pd.DataFrame:
    """c: (n_patients, 5) counts; idx: patient codes to keep."""
    d = pd.DataFrame(c[idx], columns=FIELDS)
    d["patient"] = tl.patients[idx]
    hours = tl.obs_sec[idx] / 3600.0
    d["obs_h"] = hours
    d["fa24"] = 24.0 * d["n_false"] / hours
    d["miss_rate"] = np.where(d["n_ep"] > 0, d["missed"] / d["n_ep"].clip(lower=1), np.nan)
    d["true_burden"] = tl.true_af_sec[idx] / tl.obs_sec[idx]
    d["pred_burden"] = d["pred_af_sec"] / tl.obs_sec[idx]
    d["fp_min24"] = 1440.0 * d["fp_sec"] / tl.obs_sec[idx]
    return d


def summarize(d: pd.DataFrame) -> dict[str, float]:
    fa = d["fa24"].to_numpy(float)
    ep = d["n_ep"].sum()
    pred = d["n_pred"].sum()
    return {
        "patients": len(d),
        "episodes": int(ep),
        "patient_miss_rate": float(np.nanmean(d["miss_rate"])),
        "episode_sensitivity": float(1 - d["missed"].sum() / ep) if ep else float("nan"),
        "episode_ppv": float(1 - d["n_false"].sum() / pred) if pred else float("nan"),
        "fa24_mean": float(fa.mean()),
        "fa24_median": float(np.median(fa)),
        "fa24_cvar90": cvar(fa),
        "frac_fa24_gt10": float(np.mean(fa > 10)),
        "alerts_per_episode": float(pred / ep) if ep else float("nan"),
        "burden_mae": float(np.mean(np.abs(d["pred_burden"] - d["true_burden"]))),
        "fp_min24": float(d["fp_min24"].mean()),
    }


# --------------------------------------------------------------- risk control
def hb_pvalue(rhat: float, n: int, alpha: float) -> float:
    """Hoeffding-Bentkus p-value for H0: E[L] > alpha, L in [0,1]."""
    if n == 0:
        return 1.0
    a = min(rhat, alpha)
    if a <= 0:
        h = math.log(1.0 / (1.0 - alpha))
    else:
        h = a * math.log(a / alpha) + (1 - a) * math.log((1 - a) / (1 - alpha))
    p_h = math.exp(-n * h)
    p_b = math.e * binom.cdf(math.ceil(n * rhat - 1e-12), n, alpha)
    return float(min(1.0, p_h, p_b))


TIME_WEIGHT = 1.0  # one hour of false-alarm time per 24 h counts like one false alert


def objective(fa: np.ndarray, tail_weight: float, fph: np.ndarray | None = None) -> float:
    """Burden objective: mean + w * CVaR0.9 of false alerts per 24 h, plus the mean
    false-alarm time (hours per 24 h) so that long alerts cannot hide false alarm time."""
    extra = 0.0 if fph is None else TIME_WEIGHT * float(fph.mean())
    return float(fa.mean() + tail_weight * cvar(fa) + extra)


def select(counts: np.ndarray, tl: Timeline, idx: np.ndarray, rule: str, alpha: float = 0.10,
           delta: float = 0.10, tail_weight: float = 0.5, shapes: list[int] | None = None) -> dict:
    """Select (shape, lambda) on tuning patients idx using counts (S, L, P, 5).

    rule: 'crc' - conformal risk control along lambda (marginal guarantee
                  E[L_new] <= alpha); requires a single, independently chosen shape;
          'rc'  - Learn-then-Test: per-shape fixed-sequence Hoeffding-Bentkus
                  tests at delta/|S| (Bonferroni across the shapes considered);
                  high-probability guarantee P(R <= alpha) >= 1 - delta;
          'emp' - minimise objective subject to empirical patient miss rate <= alpha
                  (no guarantee).
    In every case the burden objective is minimised over the admissible set.
    """
    if shapes is None:
        shapes = list(ACTIVE)
    shapes = list(shapes)
    if rule == "crc" and len(shapes) != 1:
        raise ValueError("CRC is applied to one pre-selected shape")
    c = counts[shapes][:, :, idx, :]
    n_ep = c[0, 0, :, 0]
    has_ep = n_ep > 0
    hours = tl.obs_sec[idx] / 3600.0
    miss = np.where(has_ep, c[..., 1] / np.maximum(c[..., 0], 1), 0.0)[..., has_ep]  # S,L,Pe
    risk = miss.mean(axis=-1)
    fa = 24.0 * c[..., 3] / hours  # S,L,P
    fph = 24.0 * (c[..., 5] / 3600.0) / hours  # false-alarm hours per 24 h
    n = int(has_ep.sum())
    S, L = risk.shape
    feasible = np.zeros((S, L), dtype=bool)
    if rule == "rc":
        level = delta / S
        for s in range(S):
            for l in range(L):  # ascending lambda = descending sensitivity
                if hb_pvalue(float(risk[s, l]), n, alpha) <= level:
                    feasible[s, l] = True
                else:
                    break
    elif rule == "crc":
        bound = (n * risk[0] + 1.0) / (n + 1.0)   # B = 1 for losses in [0, 1]
        for l in range(L):
            if bound[l] <= alpha:
                feasible[0, l] = True
            else:
                break
    elif rule == "emp":
        feasible = risk <= alpha
    else:
        raise ValueError(rule)
    obj = np.array([[objective(fa[s, l], tail_weight, fph[s, l]) for l in range(L)] for s in range(S)])
    feasible[:, 0] = False  # always-on fallback is not an operating rule
    if feasible.any():
        cand = np.where(feasible, obj, np.inf)
        s, l = np.unravel_index(np.argmin(cand), cand.shape)
        status = "certified" if rule in ("rc", "crc") else "feasible"
    else:
        # abstention: no informative rule is admissible; formal fallback = always-on
        s, l = 0, 0
        status = "abstain"
    sg = shapes[s]
    return {"shape": shape_name(sg), "lambda": float(LAMBDAS[l]), "s": int(sg), "l": int(l), "status": status,
            "tune_risk": float(risk[s, l]), "tune_obj": float(obj[s, l]), "n_cal": n,
            "n_certified": int(feasible.sum())}
