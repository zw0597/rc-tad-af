#!/usr/bin/env python3
"""Matched-operating-point audit of published AF alert definitions.

The deployment audit in the main text applies every definition with the same uncalibrated threshold
(p >= 0.5), so differences between definitions are confounded with differences in operating point. Here each
definition family (a shape) is swept over its probability threshold, and the definitions are compared at the
same false-alert load, which is the quantity a service can budget for.

For each dataset, classifier stream and definition: sweep the threshold over a grid, compute the qualifying
per-patient miss rate (episodes at least as long as the shortest episode the definition can detect) and the
mean false alerts per patient per 24 h. Then interpolate the miss rate at fixed alert loads.

Output: results/matched_operating_point.csv (curve), results/matched_summary.csv (miss at fixed loads)
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts"))
sys.path.insert(0, str(Path.home() / "af66_work/npjdm/audit"))
import alertlib as al  # noqa

NP = Path.home() / "af66_work/npjdm"
DATASETS = ["iridia", "ltafdb", "shdb", "cpsc", "afdb"]
GRID = np.round(np.arange(0.05, 0.981, 0.025), 3)
QUAL = {"ESC 30 s": 30, "60-s convention": 60, "ICM 2 min": 120, "Device 6 min": 360,
        "Apple 5-of-6": 3600, "Fitbit 11/11": 1800}
LOAD = [0.5, 1.0, 3.0, 10.0]


def masks(p, tl):
    """yield (name, callable(lam) -> bool mask)"""
    from deployment_audit import apple, fitbit
    yield "ESC 30 s", lambda l: al.decode(p, l, (0.0, 0, 1), tl)
    yield "60-s convention", lambda l: al.decode(p, l, (0.0, 0, 2), tl)
    yield "ICM 2 min", lambda l: al.decode(p, l, (0.0, 0, 4), tl)
    yield "Device 6 min", lambda l: al.decode(p, l, (0.0, 0, 12), tl)
    yield "Apple 5-of-6", lambda l: apple(p, tl, thr=l)
    yield "Fitbit 11/11", lambda l: fitbit(p, tl, thr=l)


def main():
    import run_decoders as rd
    rows, summ = [], []
    ep_sec = None
    for ds in DATASETS:
        frame, tl = rd.load(ds)
        ep_sec = np.diff(tl.ep_cover.indptr) * 30.0
        npat = len(tl.patients)
        for st in ("rr_hgb", "ecgfounder"):
            p = np.nan_to_num(frame[f"{st}__out"].to_numpy(float))
            for name, fn in masks(p, tl):
                q = ep_sec >= QUAL[name]
                nq = np.bincount(tl.ep_patient[q], minlength=npat)
                curve = []
                for lam in GRID:
                    m = fn(float(lam))
                    det = (tl.ep_cover @ m.astype(float)) >= al.COVERAGE - 1e-9
                    mq = np.bincount(tl.ep_patient[q], weights=~det[q], minlength=npat)
                    miss = float((mq[nq > 0] / nq[nq > 0]).mean()) if (nq > 0).any() else np.nan
                    c = al.patient_counts(m, tl)
                    d = al.patient_table(c, tl, np.arange(npat))
                    af = d[d.n_ep > 0]
                    all_miss = float(af.miss_rate.mean())
                    rows.append(dict(dataset=ds, stream=st, rule=name, lam=float(lam), qual_miss=miss,
                                     all_miss=all_miss, fa24=float(d.fa24.mean()), patients=npat))
                    curve.append((float(d.fa24.mean()), all_miss))
                curve = np.array(sorted(curve))
                fa, ms = curve[:, 0], curve[:, 1]
                ok = np.isfinite(ms)
                for load in LOAD:
                    # miss (all reference episodes, common denominator) at a matched alert load
                    v = float(np.interp(load, fa[ok], ms[ok])) if ok.sum() > 1 and fa[ok].min() <= load <= fa[ok].max() else np.nan
                    summ.append(dict(dataset=ds, stream=st, rule=name, load=load, miss_at_load=v,
                                     attainable=bool(np.isfinite(v)),
                                     fa_min=float(fa[ok].min()), fa_max=float(fa[ok].max())))
                print(ds, st, name, flush=True)
    pd.DataFrame(rows).to_csv(NP / "results/matched_operating_point.csv", index=False)
    s = pd.DataFrame(summ); s.to_csv(NP / "results/matched_summary.csv", index=False)
    print(s.pivot_table(index=["dataset", "rule"], columns="load", values="miss_at_load").round(3).to_string())


if __name__ == "__main__":
    main()
