#!/usr/bin/env python3
"""Temporal (calendar-time) validation on IRIDIA-AF (IJMI revision).

IRIDIA-AF metadata carry the recording date of every record (2002-2018); record identifiers are
not chronological (Spearman rho = -0.09 with date). Patients are ordered by the date of their first
recording. The threshold is calibrated by CRC on the earlier patients and applied unchanged to the
later patients, which mimics deployment: a site calibrates on its historical recordings and the rule
then runs on future patients. The probability stream is the cross-fitted held-out stream (the probe
is not retrained), so the analysis isolates drift of the calibration population over time.
RC-TAD (transferred shape) is compared with the 60-s rule calibrated by the same CRC on the same
earlier patients. Patient-cluster bootstrap (1,000 resamples of later patients) gives 95% intervals.

Output: runs/temporal_iridia.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import ROOT, R, load
from robustness_extra import (ALPHA, STREAMS, counts, crc_prefix, miss_risk, pick, selected_shape,
                              stream_vector)

META = R / "data/raw/iridia-af/iridia-af-main/data/metadata.csv"
CUTS = [0.5, 0.6, 0.7]
B = 1000


def per_patient(C, tl, l, idx):
    d = al.patient_table(C[l], tl, idx)
    return d["miss_rate"].to_numpy(float), d["fa24"].to_numpy(float)


def main():
    frame, tl = load("iridia")
    meta = pd.read_csv(META)
    first = pd.to_datetime(meta.groupby("patient_id")["record_date"].min())
    date = first.reindex(tl.patients).to_numpy()
    order = np.argsort(date, kind="stable")
    rng = np.random.default_rng(20261206)
    rows = []
    for stream in STREAMS:
        smoothed, shape = selected_shape("iridia", stream)
        rules = {"RC-TAD": (stream_vector("iridia", stream, frame, smoothed), shape),
                 "CRC + 60 s": (stream_vector("iridia", stream, frame, False), (0.0, 0, 2))}
        Cs = {k: counts(p, tl, s) for k, (p, s) in rules.items()}
        for cut in CUTS:
            k = int(round(cut * len(order)))
            cal, tst = order[:k], order[k:]
            for rule, C in Cs.items():
                risk, n = miss_risk(C, tl, cal)
                l = pick(C, tl, crc_prefix(risk, n, ALPHA), cal)
                row = {"stream": stream, "rule": rule, "cal_fraction": cut, "cal_patients": n,
                       "test_patients": len(tst),
                       "cal_period": f"{pd.Timestamp(date[cal].min()).year}-{pd.Timestamp(date[cal].max()).year}",
                       "test_period": f"{pd.Timestamp(date[tst].min()).year}-{pd.Timestamp(date[tst].max()).year}"}
                if l is None:
                    rows.append({**row, "status": "abstain"}); continue
                miss, fa = per_patient(C, tl, l, tst)
                ok = ~np.isnan(miss)
                bm, bf = [], []
                for _ in range(B):
                    j = rng.integers(0, len(tst), len(tst))
                    mj = miss[j]; bm.append(np.nanmean(mj)); bf.append(fa[j].mean())
                rows.append({**row, "status": "admissible", "threshold": float(al.LAMBDAS[l]),
                             "miss": float(np.nanmean(miss)), "miss_lo": float(np.percentile(bm, 2.5)),
                             "miss_hi": float(np.percentile(bm, 97.5)), "fa24": float(fa.mean()),
                             "fa24_lo": float(np.percentile(bf, 2.5)), "fa24_hi": float(np.percentile(bf, 97.5)),
                             "test_with_af": int(ok.sum())})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "temporal_iridia.csv", index=False)


if __name__ == "__main__":
    main()
