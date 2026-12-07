#!/usr/bin/env python3
"""Can a site predict, before deployment, whether a rule can meet its target?

Proposition 2: every rule of the family whose alerts require at least d consecutive windows at probability >= lambda
misses every reference episode shorter than d x 30 s, so alpha >= share(episode length < d x 30 s) for that shape,
and alpha >= 1/(n+1) for any shape (Proposition 3). This script measures, per cohort, the share of episodes below each
minimum duration and compares it with the miss floor observed at the smallest threshold.

Output: results/floor_prediction.csv (per cohort, shape, stream) and results/episode_lengths.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts")); import alertlib as al  # noqa

NP = Path.home() / "af66_work/npjdm"; RUNS = Path.home() / "af66_work/runs"
ORDER = ["iridia", "ltafdb", "shdb", "cpsc", "afdb"]
SHAPES = {"30 s (d=1, no smoothing)": (0.0, 0, 1), "60 s (d=2, no smoothing)": (0.0, 0, 2),
          "HMM, d=1 (IRIDIA shape)": (0.2, 0, 1), "HMM, d=1 (ECG shape)": (0.2, 1, 1), "HMM, d=2": (0.0, 2, 2)}


def main():
    lens, floors = [], []
    for c in ORDER:
        frame, tl = al.build_timeline(pd.read_parquet(RUNS / f"streams_{c}.parquet")), None
        frame, tl = None, None
        st = pd.read_parquet(RUNS / f"streams_{c}.parquet")
        tl = al.build_timeline(st)
        sec = np.diff(tl.ep_cover.indptr) * 30.0
        lens.append(dict(cohort=c, episodes=len(sec), median_s=float(np.median(sec)), mean_s=float(sec.mean()),
                         share_lt30=float((sec < 30).mean()), share_lt60=float((sec < 60).mean()),
                         share_lt120=float((sec < 120).mean()), share_lt360=float((sec < 360).mean()),
                         share_lt1800=float((sec < 1800).mean()), share_lt3600=float((sec < 3600).mean())))
        for sname, shape in SHAPES.items():
            for stream, hmm in (("rr_hgb", not shape[0] == 0.0), ("ecgfounder", True)):
                f = RUNS / f"decoder_{c}" / f"counts_{stream}{'_hmm' if hmm else ''}.npz"
                if not f.exists():
                    continue
                z = np.load(f)["out"][al.SHAPES.index(shape)][1]   # lambda = 0.002
                has = z[:, 0] > 0
                floors.append(dict(cohort=c, shape=sname, stream=stream, min_len_s=shape[2] * 30,
                                   observed_floor=float((z[has, 1] / z[has, 0]).mean()),
                                   predicted_floor=float((sec < shape[2] * 30).mean())))
    pd.DataFrame(lens).to_csv(NP / "results/episode_lengths.csv", index=False)
    d = pd.DataFrame(floors); d.to_csv(NP / "results/floor_prediction.csv", index=False)
    print(pd.DataFrame(lens).round(3).to_string(index=False))
    print(d.round(3).to_string(index=False))
    print("\nagreement: observed >= predicted in", int((d.observed_floor >= d.predicted_floor - 1e-9).sum()), "of", len(d))
    print("Spearman", round(float(d[["predicted_floor"]].assign(o=d.observed_floor).corr(method="spearman").iloc[0, 1]), 3))


if __name__ == "__main__":
    main()
