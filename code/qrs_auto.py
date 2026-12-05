#!/usr/bin/env python3
"""Automatic QRS detection (wfdb XQRS) on the raw ECG, RR/HRV features per 30-s window, and
validation of the detected beats against the reference beat annotations distributed with each
database (sensitivity and positive predictive value within +-150 ms).

The same 18 RR/HRV statistics are computed for both cohorts (the IRIDIA-AF feature set), so the
automatic stream uses no annotation-derived information at all.
Outputs: runs/rr_auto_{iridia,ltafdb}.parquet (window_id + features), runs/qrs_validation.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import wfdb
import wfdb.processing as wp

R = Path(os.environ.get("AF66_DATA_ROOT", str(Path(os.environ.get("AF66_DATA_ROOT", "./data_root")))))
RUNS = Path(os.environ.get("AF66_WORK", str(Path(os.environ.get("AF66_WORK", "."))))) / "runs"
LTAF = R / "data/raw/ltafdb_annotations"
CHUNK_S, PAD_S, TOL_S = 1800.0, 10.0, 0.150
FEATURES = ["n_rr", "mean_rr", "std_rr", "cv_rr", "median_rr", "iqr_rr", "min_rr", "max_rr", "range_rr", "rmssd",
            "rmssd_norm", "pnn50", "pnn100", "mad_rr", "diff_std", "diff_median_abs", "short_rr_fraction",
            "long_rr_fraction"]
BEATS = set("NLRBAaJSVrFejnE/fQ?")


def detect(x: np.ndarray, fs: float) -> np.ndarray:
    """XQRS in 30-min chunks with 10-s overlap; returns beat times (s)."""
    x = np.nan_to_num(np.asarray(x, float))
    n, step, pad = len(x), int(CHUNK_S * fs), int(PAD_S * fs)
    peaks = []
    for a in range(0, n, step):
        lo, hi = max(0, a - pad), min(n, a + step + pad)
        seg = x[lo:hi]
        if len(seg) < 5 * fs or np.std(seg) < 1e-6:
            continue
        try:
            q = wp.xqrs_detect(sig=seg, fs=fs, verbose=False)
        except Exception:
            continue
        q = q + lo
        peaks.append(q[(q >= a) & (q < min(n, a + step))])
    return np.unique(np.concatenate(peaks)) / fs if peaks else np.zeros(0)


def rr_features(rr: np.ndarray) -> dict:
    rr = np.asarray(rr, float)
    rr = rr[(rr >= 0.25) & (rr <= 2.5)]
    n = rr.size
    if n == 0:
        return {k: float("nan") for k in FEATURES} | {"n_rr": 0.0}
    diff = np.diff(rr); ad = np.abs(diff)
    m, sd, med = float(rr.mean()), float(rr.std()), float(np.median(rr))
    q25, q75 = np.percentile(rr, [25, 75])
    rmssd = float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0
    out = {"n_rr": float(n), "mean_rr": m, "std_rr": sd, "cv_rr": sd / m if m else 0.0, "median_rr": med,
           "iqr_rr": float(q75 - q25), "min_rr": float(rr.min()), "max_rr": float(rr.max()),
           "range_rr": float(rr.max() - rr.min()), "rmssd": rmssd, "rmssd_norm": rmssd / m if m else 0.0,
           "pnn50": float(np.mean(ad > 0.05)) if diff.size else 0.0,
           "pnn100": float(np.mean(ad > 0.10)) if diff.size else 0.0,
           "mad_rr": float(np.median(np.abs(rr - med))), "diff_std": float(diff.std()) if diff.size else 0.0,
           "diff_median_abs": float(np.median(ad)) if diff.size else 0.0,
           "short_rr_fraction": float(np.mean(rr < 0.60)), "long_rr_fraction": float(np.mean(rr > 1.20))}
    return {k: (float(v) if math.isfinite(float(v)) else float("nan")) for k, v in out.items()}


def window_rows(beats: np.ndarray, wins: pd.DataFrame) -> list[dict]:
    rr = np.diff(beats); rr_end = beats[1:]
    rows = []
    for w in wins.itertuples(index=False):
        lo = np.searchsorted(rr_end, w.start_sec, "left"); hi = np.searchsorted(rr_end, w.end_sec, "right")
        rows.append({"window_id": w.window_id, **rr_features(rr[lo:hi])})
    return rows


def match(det: np.ndarray, ref: np.ndarray) -> tuple[int, int, int]:
    """(true positives, detected, reference) with one-to-one nearest matching within TOL_S."""
    if len(det) == 0 or len(ref) == 0:
        return 0, len(det), len(ref)
    idx = np.clip(np.searchsorted(ref, det), 1, len(ref) - 1)
    near = np.where(np.abs(ref[idx - 1] - det) <= np.abs(ref[idx] - det), idx - 1, idx)
    ok = np.abs(ref[near] - det) <= TOL_S
    tp = len(np.unique(near[ok]))
    return tp, len(det), len(ref)


def iridia_job(args):
    source_file, wins = args
    with h5py.File(source_file, "r") as h:
        x = h["ecg"][:, 0]
    beats = detect(x, 200.0)
    # reference beats from the database RR file (cumulative RR, as used for the reference features)
    rr_path = Path(source_file.replace("_ecg_", "_rr_"))
    with h5py.File(rr_path, "r") as h:
        key = list(h.keys())[0]
        ref = np.cumsum(np.asarray(h[key][:], float) / 1000.0)
    # align the reference time origin to the detector by the median offset of the first 2,000 beats
    k = min(2000, len(beats), len(ref))
    off = 0.0
    if k > 10:
        idx = np.clip(np.searchsorted(ref, beats[:k]), 1, len(ref) - 1)
        d = np.where(np.abs(ref[idx - 1] - beats[:k]) <= np.abs(ref[idx] - beats[:k]), ref[idx - 1], ref[idx]) - beats[:k]
        off = float(np.median(d))
    return window_rows(beats, wins), match(beats, ref - off)


def ltafdb_job(args):
    rec, wins = args
    sig, fields = wfdb.rdsamp(str(LTAF / rec), channels=[0])
    fs = float(fields["fs"])
    beats = detect(sig[:, 0], fs)
    ann = wfdb.rdann(str(LTAF / rec), "atr")
    ref = np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in BEATS], float) / fs
    return window_rows(beats, wins), match(beats, ref)


def run(name, jobs, fn):
    rows, tp, nd, nr, per = [], 0, 0, 0, []
    with Pool(int(os.environ.get("AF66_PROCS", "16"))) as pool:
        for i, (r, (a, b, c)) in enumerate(pool.imap_unordered(fn, jobs)):
            rows += r; tp += a; nd += b; nr += c; per.append((a, b, c))
            if i % 20 == 0:
                print(name, i, "/", len(jobs), flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(RUNS / f"rr_auto_{name}.parquet", index=False)
    se = [a / c for a, b, c in per if c > 0]; ppv = [a / b for a, b, c in per if b > 0]
    return {"beats_reference": nr, "beats_detected": nd, "true_positive": tp, "sensitivity": tp / max(nr, 1),
            "ppv": tp / max(nd, 1), "per_file_sensitivity_median": float(np.median(se)),
            "per_file_ppv_median": float(np.median(ppv)), "files": len(per), "windows": len(df),
            "windows_nan": int(df["mean_rr"].isna().sum())}


def main():
    which = sys.argv[1:] or ["ltafdb", "iridia"]
    out = json.loads((RUNS / "qrs_validation.json").read_text()) if (RUNS / "qrs_validation.json").exists() else {}
    if "iridia" in which:
        man = pd.read_csv(R / "qa/iridia_rr_ml_patient_cv_full/manifests/dataset_manifest.csv",
                          usecols=["source_file", "window_id", "start_sec", "end_sec"])
        man["source_file"] = man["source_file"].map(
            lambda s: str(R / "data/raw/iridia-af/iridia-af-main/data/records" / Path(s).parent.name / Path(s).name))
        jobs = [(f, g[["window_id", "start_sec", "end_sec"]]) for f, g in man.groupby("source_file")]
        out["iridia"] = run("iridia", jobs, iridia_job)
        print(out["iridia"], flush=True)
    if "ltafdb" in which:
        man = pd.read_csv(R / "qa/ltafdb_annotation_manifest_v2_continuous/window_manifest.csv",
                          dtype={"source_record_id": str, "window_id": str})
        jobs = [(r, g[["window_id", "start_sec", "end_sec"]]) for r, g in man.groupby("source_record_id")]
        out["ltafdb"] = run("ltafdb", jobs, ltafdb_job)
        print(out["ltafdb"], flush=True)
    (RUNS / "qrs_validation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
