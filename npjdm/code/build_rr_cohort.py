#!/usr/bin/env python3
"""G2 feasibility: build a 30-s window table (RR/HRV features, AF label, patient, record, contiguous sequence)
from WFDB beat + rhythm annotations only, so every cohort is handled identically and no waveform is needed.

Rhythm intervals come from '+' annotations with aux_note '(AFIB', '(AFL', '(N', ... (WFDB convention).
A window is AF when >=50% of its duration lies in an AF interval (AFL counted as non-AF, sensitivity analysis
can change this). Beats: all annotation symbols that denote a QRS complex.

Usage: build_rr_cohort.py <cohort> ; writes ~/af66_work/npjdm/cohorts/<cohort>.parquet
"""
from __future__ import annotations

import os
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

warnings.filterwarnings("ignore")
RAW = Path(os.environ.get("AF_DATA_ROOT", Path.home() / "af_data")) / "data/raw"
OUT = Path.home() / "af66_work/npjdm/cohorts"
OUT.mkdir(parents=True, exist_ok=True)
BEATS = set("NLRBAaJSVrFejnE/fQ?")
WIN = 30.0
FEATURES = ["n_rr", "mean_rr", "std_rr", "cv_rr", "median_rr", "iqr_rr", "min_rr", "max_rr", "range_rr", "rmssd",
            "rmssd_norm", "pnn50", "pnn100", "mad_rr", "diff_std", "diff_median_abs", "short_rr_fraction",
            "long_rr_fraction"]


def rr_features(rr: np.ndarray) -> list[float]:
    rr = rr[(rr >= 0.25) & (rr <= 2.5)]
    n = rr.size
    if n < 3:
        return [float(n)] + [float("nan")] * (len(FEATURES) - 1)
    diff = np.diff(rr); ad = np.abs(diff)
    m, sd, med = rr.mean(), rr.std(), np.median(rr)
    q25, q75 = np.percentile(rr, [25, 75])
    rmssd = math.sqrt(np.mean(diff ** 2))
    return [n, m, sd, sd / m, med, q75 - q25, rr.min(), rr.max(), rr.max() - rr.min(), rmssd, rmssd / m,
            np.mean(ad > 0.05), np.mean(ad > 0.10), np.median(np.abs(rr - med)), diff.std(), np.median(ad),
            np.mean(rr < 0.60), np.mean(rr > 1.20)]


def rhythm_intervals(ann, fs: float, n_samples: int, default: str = "N") -> list[tuple[float, float, str]]:
    """Return [(start_s, end_s, label)] from '+' rhythm annotations; label in {'AF','AFL','other'}."""
    marks = [(s / fs, (a or "").strip("\x00").strip()) for s, sym, a in zip(ann.sample, ann.symbol, ann.aux_note)
             if sym in ("+", '"') and a and a.strip().startswith("(")]
    out, cur, t0 = [], default, 0.0
    for t, a in marks:
        if t > t0:
            out.append((t0, t, cur))
        cur, t0 = a, t
    out.append((t0, n_samples / fs, cur))
    norm = []
    for a, b, lab in out:
        l = lab.upper()
        norm.append((a, b, "AF" if l.startswith("(AFIB") or l.startswith("(AF") and not l.startswith("(AFL")
                     else ("AFL" if l.startswith("(AFL") else "other")))
    return norm


def af_intervals_from_list(pairs) -> list[tuple[float, float, str]]:
    return [(a, b, "AF") for a, b in pairs]


def windows_for_record(beats_s: np.ndarray, rhythm: list[tuple[float, float, str]], dur_s: float,
                       patient: str, record: str, seq: str) -> pd.DataFrame:
    n = int(dur_s // WIN)
    if n == 0:
        return pd.DataFrame()
    starts = np.arange(n) * WIN
    af = np.zeros(n)
    for a, b, lab in rhythm:
        if lab != "AF" or b <= a:
            continue
        lo = np.clip(starts, a, b); hi = np.clip(starts + WIN, a, b)
        af += np.maximum(hi - lo, 0)
    frac = af / WIN
    rr = np.diff(beats_s); rr_end = beats_s[1:]
    feats = []
    for s in starts:
        i, j = np.searchsorted(rr_end, s, "left"), np.searchsorted(rr_end, s + WIN, "right")
        feats.append(rr_features(rr[i:j]))
    df = pd.DataFrame(feats, columns=FEATURES)
    df.insert(0, "start_sec", starts); df.insert(1, "end_sec", starts + WIN)
    df.insert(0, "seq_id", seq); df.insert(0, "record_id", record); df.insert(0, "patient_id", patient)
    df["af_fraction"] = frac
    df["true_label"] = (frac >= 0.5).astype(int)
    return df


def read_beats(path: str, ext: str):
    ann = wfdb.rdann(path, ext)
    return ann


# ------------------------------------------------------------------ cohort readers
def cohort_afdb():
    d = RAW / "afdb/files"
    rows = []
    for rec in sorted({p.stem for p in d.glob("*.hea")}):
        if not (d / f"{rec}.qrs").exists() or not (d / f"{rec}.atr").exists():
            continue
        h = wfdb.rdheader(str(d / rec)); fs, n = h.fs, h.sig_len
        q = wfdb.rdann(str(d / rec), "qrs"); a = wfdb.rdann(str(d / rec), "atr")
        beats = q.sample[np.isin(q.symbol, list(BEATS))] / fs
        rows.append(windows_for_record(beats, rhythm_intervals(a, fs, n), n / fs, f"afdb_{rec}", rec, rec))
    return pd.concat(rows, ignore_index=True)


def cohort_shdb():
    d = next((RAW / "shdb-af").rglob("AdditionalData.csv")).parent
    meta = pd.read_csv(d / "AdditionalData.csv", dtype={"Data_ID": str, "Subject_ID": str})
    sid = dict(zip(meta.Data_ID.str.zfill(3), meta.Subject_ID))
    rows = []
    for hea in sorted(d.glob("*.hea")):
        rec = hea.stem
        if not (d / f"{rec}.atr").exists() or not (d / f"{rec}.qrs").exists():
            continue
        h = wfdb.rdheader(str(d / rec)); fs, n = h.fs, h.sig_len
        a = wfdb.rdann(str(d / rec), "atr"); q = wfdb.rdann(str(d / rec), "qrs")
        beats = q.sample[np.isin(q.symbol, list(BEATS))] / fs
        rows.append(windows_for_record(beats, rhythm_intervals(a, fs, n), n / fs, f"shdb_{sid.get(rec, rec)}", rec, rec))
    df = pd.concat(rows, ignore_index=True)
    return df, d / "AdditionalData.csv"


def cohort_cpsc():
    roots = sorted({p.parent for p in (RAW / "cpsc2021").rglob("*.hea")})
    rows = []
    for d in roots:
        for hea in sorted(d.glob("*.hea")):
            rec = hea.stem
            if not (d / f"{rec}.atr").exists():
                continue
            h = wfdb.rdheader(str(d / rec)); fs, n = h.fs, h.sig_len
            a = wfdb.rdann(str(d / rec), "atr")
            beats = a.sample[np.isin(a.symbol, list(BEATS))] / fs
            m = re.match(r"data_(\d+)_(\d+)", rec)
            patient = f"cpsc_{m.group(1)}" if m else f"cpsc_{rec}"
            rows.append(windows_for_record(beats, rhythm_intervals(a, fs, n), n / fs, patient, rec, rec))
    return pd.concat(rows, ignore_index=True)


def cohort_icentia(root: Path):
    rows = []
    for pdir in sorted(p for p in root.rglob("p?????") if p.is_dir()):
        pid = pdir.name
        for hea in sorted(pdir.glob("*.hea")):
            rec = hea.stem
            if not (pdir / f"{rec}.atr").exists() or (pdir / f"{rec}.atr").stat().st_size == 0:
                continue
            h = wfdb.rdheader(str(pdir / rec)); fs, n = h.fs, h.sig_len
            a = wfdb.rdann(str(pdir / rec), "atr")
            beats = a.sample[np.isin(a.symbol, list(BEATS))] / fs
            rows.append(windows_for_record(beats, rhythm_intervals(a, fs, n), n / fs, f"icentia_{pid}", rec, rec))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "afdb":
        df = cohort_afdb()
    elif which == "shdb":
        df, meta = cohort_shdb(); print("metadata:", meta)
    elif which == "cpsc":
        df = cohort_cpsc()
    elif which == "icentia_pilot":
        df = cohort_icentia(Path.home() / "af66_work/npjdm/icentia_pilot")
    elif which.startswith("icentia_dir="):
        d = Path(which.split("=", 1)[1]); which = "icentia_" + d.name
        df = cohort_icentia(d)
    else:
        raise SystemExit("unknown cohort")
    df["window_id"] = np.arange(len(df))
    df.to_parquet(OUT / f"{which}.parquet", index=False)
    g = df.groupby("patient_id")
    af_pat = (g.true_label.max() > 0).sum()
    print(f"{which}: patients {df.patient_id.nunique()}, records {df.record_id.nunique()}, windows {len(df):,}, "
          f"hours {len(df) * WIN / 3600:,.0f}, AF windows {df.true_label.mean():.3f}, patients with AF {af_pat}, "
          f"windows with <3 RR {(df.n_rr < 3).mean():.3f}")
