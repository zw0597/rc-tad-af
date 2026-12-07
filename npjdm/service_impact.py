#!/usr/bin/env python3
"""What a monitoring service receives per 1,000 monitored patients (Icentia11k test fold, unchanged case mix).

Rules (all on the same out-of-fold RR-interval probabilities): the four published duration definitions applied as
published (p >= 0.5 for 30 s, 60 s, 2 min, 6 min), the threshold-only rule calibrated by conformal risk control
(alpha = 0.10), and the calibrated decoder (alpha = 0.10, shape and threshold from the Icentia11k service emulation:
smoothed (0, 2, 2), lambda = 0.10; threshold-only (0, 0, 2), lambda = 0.775; Supplementary Table 5).

Per rule: patients with AF whose AF raised no correct alert at all (missed diagnosis), patients with at least one
missed episode, and false alerts per 1,000 patient-days, each scaled to 1,000 monitored patients of the service
population, with 95% patient bootstrap intervals (1,000 resamples).
Output: results/service_impact.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts")); import alertlib as al  # noqa

D = Path.home() / "af66_work/npjdm/icentia_scale"; NP = Path.home() / "af66_work/npjdm"
TEST_FOLD = 4
RULES = {"ESC 30 s (p>=0.5)": ("p", 0.5, (0.0, 0, 1)), "60-s convention (p>=0.5)": ("p", 0.5, (0.0, 0, 2)),
         "ICM 2 min (p>=0.5)": ("p", 0.5, (0.0, 0, 4)), "Device 6 min (p>=0.5)": ("p", 0.5, (0.0, 0, 12)),
         "Threshold only, calibrated (60 s)": ("p", 0.775, (0.0, 0, 2)),
         "Calibrated decoder": ("p_hmm", 0.10, (0.0, 2, 2))}


def main():
    per = {r: [] for r in RULES}
    for b in sorted((D / "pred").glob("block_*.parquet")):
        f = pd.read_parquet(b); f = f[f.fold == TEST_FOLD]
        if not len(f):
            continue
        f = f.assign(end_sec=f.start_sec + 30.0)
        tl = al.build_timeline(f[["patient_id", "seq_id", "start_sec", "end_sec", "true_label", "true_fraction", "fold", "p", "p_hmm"]])
        fr = tl.frame
        for r, (col, lam, shape) in RULES.items():
            p = np.nan_to_num(fr[col].to_numpy(float))
            c = al.patient_counts(al.decode(p, lam, shape, tl), tl)
            d = al.patient_table(c, tl, np.arange(len(tl.patients)))
            per[r].append(d)
        print(b.stem, len(tl.patients), flush=True)
    rng = np.random.default_rng(20261207); rows = []
    for r, parts in per.items():
        d = pd.concat(parts, ignore_index=True)
        af = (d.n_ep > 0).to_numpy(); allm = af & (d.missed.to_numpy() >= d.n_ep.to_numpy()); anym = af & (d.missed.to_numpy() > 0)
        fa = d.n_false.to_numpy(); days = d.obs_h.to_numpy() / 24.0
        def stats(i):
            return 1000 * allm[i].mean(), 1000 * anym[i].mean(), 1000 * fa[i].sum() / days[i].sum(), 1000 * af[i].mean()
        est = stats(np.arange(len(d))); bs = np.array([stats(rng.integers(0, len(d), len(d))) for _ in range(1000)])
        lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
        rows.append(dict(rule=r, patients=len(d), af_patients=int(af.sum()), patient_days=float(days.sum()),
                         af_per_1000=est[3], undiagnosed_per_1000=est[0], undiagnosed_lo=lo[0], undiagnosed_hi=hi[0],
                         any_missed_per_1000=est[1], any_missed_lo=lo[1], any_missed_hi=hi[1],
                         false_alerts_per_1000_days=est[2], fa_lo=lo[2], fa_hi=hi[2],
                         check_miss=float(d.miss_rate[af].mean()), check_fa24=float(d.fa24.mean())))
    out = pd.DataFrame(rows); out.to_csv(NP / "results/service_impact.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
