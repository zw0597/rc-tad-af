#!/usr/bin/env python3
"""Detection latency of RC-TAD when run online.

The decoder operators are causal with bounded delay: an alert is raised at the first window t of a
run at which (i) the run has reached the onset level min(lambda + Delta, 0.995) and (ii) it has lasted
d windows; gap merging only decides whether a new run continues the previous alert. The smoother
adds its look-ahead: 0 windows for the forward filter, 4 windows (2 min) for the fixed-lag smoother;
forward-backward smoothing needs the whole record and is reported as offline.

Latency of a detected episode = time the first overlapping alert is raised - episode onset (window
start of the first annotated window), clipped at 0 when the alert was already active.
Output: runs/latency_summary.csv, runs/latency_episodes.csv
"""
from __future__ import annotations

import ast
import sys

import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import ROOT, load

LAG = {"": None, "_filt": 0, "_lag4": 4}


def raise_times(q, lam, shape, tl, end_sec, lag):
    delta, gap, dur = shape
    mask = al.decode(q, lam, shape, tl)
    starts, ends = al.runs_with_breaks(mask, tl.seq_start)
    onset = min(lam + delta, 0.995)
    rt = np.full(len(starts), np.nan)
    for i, (s, e) in enumerate(zip(starts, ends)):
        cm = np.maximum.accumulate(q[s:e])
        ok = np.flatnonzero((cm >= onset) & (np.arange(e - s) + 1 >= dur))
        if len(ok):
            rt[i] = end_sec[s + ok[0]] + 30.0 * lag
    return mask, starts, ends, rt


def main(datasets):
    rows, eps = [], []
    for ds in datasets:
        frame, tl = load(ds)
        start_sec = frame["start_sec"].to_numpy(float); end_sec = frame["end_sec"].to_numpy(float)
        # absolute time within each sequence is only needed for differences inside one sequence
        pat_fold = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
        cover = tl.ep_cover.tocsr()
        for mode, lag in LAG.items():
            d = ROOT / f"decoder_{ds}{mode}"
            if not (d / "selection_log.csv").exists():
                continue
            log = pd.read_csv(d / "selection_log.csv")
            hmm = pd.read_parquet(ROOT / f"streams_{ds}_hmm{mode}.parquet")
            hmm = frame[["window_id"]].merge(hmm, on="window_id", how="left", validate="one_to_one")
            for stream in ("ecgfounder", "rr_hgb"):
                lg = log[(log.stream == stream) & (log.rule == "RC-TAD")]
                lat_all, act_all, n_det, n_ep = [], [], 0, 0
                for _, r in lg.iterrows():
                    shp = ast.literal_eval(r["shape"])
                    smoothed = shp[0] == "HMM"
                    shape = tuple(shp[1:]) if smoothed else tuple(shp)
                    q = np.nan_to_num((hmm if smoothed else frame)[f"{stream}__out"].to_numpy(float))
                    eff_lag = (lag if smoothed else 0)
                    mask, st, en, rt = raise_times(q, float(r["lambda"]), shape, tl, end_sec,
                                                   0 if eff_lag is None else eff_lag)
                    test = set(np.flatnonzero(pat_fold == int(r["fold"])))
                    run_id = np.full(len(q), -1)
                    for i, (s, e) in enumerate(zip(st, en)):
                        run_id[s:e] = i
                    for e_i in np.flatnonzero(np.isin(tl.ep_patient, list(test))):
                        w = cover.indices[cover.indptr[e_i]:cover.indptr[e_i + 1]]
                        c = cover.data[cover.indptr[e_i]:cover.indptr[e_i + 1]]
                        n_ep += 1
                        if (c * mask[w]).sum() < al.COVERAGE - 1e-9:
                            continue
                        n_det += 1
                        onset_t = start_sec[w.min()]
                        ids = np.unique(run_id[w][run_id[w] >= 0])
                        t_raise = np.nanmin(rt[ids]) if len(ids) else np.nan
                        # alert already active at onset: the covering run was raised before the episode began
                        active = bool(np.isfinite(t_raise) and t_raise <= onset_t)
                        lat = (t_raise - onset_t) / 60.0 if (np.isfinite(t_raise) and not active) else np.nan
                        lat_all.append(lat); act_all.append(active)
                        eps.append({"dataset": ds, "mode": mode or "_fb", "stream": stream, "fold": int(r["fold"]),
                                    "episode": int(e_i), "latency_min": lat})
                la = np.asarray(lat_all, float)
                pct_active = 100 * float(np.mean(act_all)) if act_all else np.nan
                rows.append({"dataset": ds, "mode": (mode or "_fb")[1:], "stream": stream, "episodes": n_ep,
                             "detected": n_det,
                             "latency_median_min": float(np.nanmedian(la)),
                             "latency_q25_min": float(np.nanpercentile(la, 25)),
                             "latency_q75_min": float(np.nanpercentile(la, 75)),
                             "within_5min": float(np.nanmean(la[np.isfinite(la)] <= 5.0)), "new_alerts": int(np.isfinite(la).sum()),
                             "pct_already_active": pct_active, "offline": lag is None})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "latency_summary.csv", index=False)
    pd.DataFrame(eps).to_csv(ROOT / "latency_episodes.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["iridia", "ltafdb"])
