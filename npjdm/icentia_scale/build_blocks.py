#!/usr/bin/env python3
"""Icentia11k full cohort: 30-s window table (RR features + AF label) from the reference annotations,
one parquet per 250-patient download block (only blocks whose download flag exists). Resumable.
Identical window definition and features to build_rr_cohort.py (same functions).
Each ~70-min segment is its own temporal sequence (episodes crossing segment borders are split; conservative).
"""
import os
import sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, wfdb
sys.path.insert(0, str(Path.home() / "af66_work/npjdm"))
import build_rr_cohort as b  # noqa: E402

warnings.filterwarnings("ignore")
ANN = Path(os.environ.get("AF_DATA_ROOT", Path.home() / "af_data")) / "data/raw/icentia11k_ann"
OUT = Path.home() / "af66_work/npjdm/icentia_scale/blocks"


def patient(pid):
    pdir = ANN / f"p{pid // 1000:02d}" / f"p{pid:05d}"
    rows = []
    for hea in sorted(pdir.glob("*.hea")):
        rec = hea.stem; atr = pdir / f"{rec}.atr"
        if not atr.exists() or atr.stat().st_size == 0:
            continue
        try:
            h = wfdb.rdheader(str(pdir / rec)); a = wfdb.rdann(str(pdir / rec), "atr")
        except Exception as e:  # corrupt file: record it, skip
            print("skip", rec, e, flush=True); continue
        beats = a.sample[np.isin(a.symbol, list(b.BEATS))] / h.fs
        rows.append(b.windows_for_record(beats, b.rhythm_intervals(a, h.fs, h.sig_len), h.sig_len / h.fs,
                                         f"icentia_p{pid:05d}", rec, rec))
    if not rows:
        return None
    d = pd.concat(rows, ignore_index=True)
    for c in b.FEATURES + ["af_fraction", "start_sec", "end_sec"]:
        d[c] = d[c].astype(np.float32)
    d["true_label"] = d["true_label"].astype(np.int8)
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(14) as pool:
        for a in range(0, 11000, 250):
            dst = OUT / f"block_{a:05d}.parquet"
            if dst.exists() or not (ANN / f".done_{a}").exists():
                continue
            t = time.time()
            parts = [d for d in pool.map(patient, range(a, a + 250), chunksize=4) if d is not None]
            df = pd.concat(parts, ignore_index=True)
            df.to_parquet(dst, index=False)
            print(f"block {a}: patients {df.patient_id.nunique()} windows {len(df):,} AF {df.true_label.mean():.4f} "
                  f"AF-patients {(df.groupby('patient_id').true_label.max() > 0).sum()} {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
