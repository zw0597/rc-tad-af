#!/usr/bin/env python3
"""Cache the central 10 s of every 30-s window (first ECG channel) at 125 Hz as float16 for CNN training.
Rows aligned to the cohort parquet (window_id order). Per-window z-score is applied at training time.

Usage: cache_waveforms.py <cohort>   -> ~/af66_work/npjdm/wave/<cohort>_125hz.npy  (n_windows, 1250)
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy import signal as sps

sys.path.insert(0, str(Path(__file__).parent))
from embed_ecgfounder_npjdm import record_path  # noqa: E402

C = Path.home() / "af66_work/npjdm/cohorts"
OUT = Path.home() / "af66_work/npjdm/wave"
OUT.mkdir(parents=True, exist_ok=True)
FS_OUT, SEC = 125, 10


def main(cohort):
    df = pd.read_parquet(C / f"{cohort}.parquet")
    n = len(df)
    W = np.lib.format.open_memmap(OUT / f"{cohort}_{FS_OUT}hz.npy", mode="w+", dtype=np.float16, shape=(n, FS_OUT * SEC))
    for i, (rec, idx) in enumerate(df.groupby("record_id", sort=False).indices.items()):
        h = wfdb.rdrecord(str(record_path(cohort, rec)), channels=[0])
        sig, fs = np.nan_to_num(h.p_signal[:, 0]), h.fs
        fr = Fraction(FS_OUT, int(round(fs))).limit_denominator(1000)
        x = sps.resample_poly(sig, fr.numerator, fr.denominator)   # whole record once, then slice
        for j in np.sort(idx):
            a = int(round((df.start_sec.iat[j] + 10.0) * FS_OUT)); seg = x[a:a + FS_OUT * SEC]
            if len(seg) < FS_OUT * SEC:
                seg = np.pad(seg, (0, FS_OUT * SEC - len(seg)))
            W[j] = seg.astype(np.float16)
        if i % 50 == 0:
            print(cohort, "records", i, flush=True)
    W.flush(); print("DONE", cohort, W.shape)


if __name__ == "__main__":
    main(sys.argv[1])
