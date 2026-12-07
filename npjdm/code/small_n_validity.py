#!/usr/bin/env python3
"""Operating characteristics of the guarantee at small calibration sizes (Icentia11k).

For a grid of targets alpha and numbers of calibration patients with AF, 300 random calibration sets are drawn from
folds 1-3, the threshold is calibrated, and the issued rule is applied to the fixed test fold. Reports the share of
sets in which no rule is issued, the mean held-out per-patient miss rate, the share of sets with held-out miss rate at
or below alpha, and the mean false alerts per 24 h. Output: results/small_n_validity.csv
"""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts")); import alertlib as al  # noqa
D = Path.home() / "af66_work/npjdm/icentia_scale"
REPS = 300
NS = [20, 50, 100, 200, 442]
ALPHAS = [0.05, 0.10, 0.20]
SHAPE = al.SHAPES.index((0.0, 2, 2)) + al.NS     # smoothed decoder selected on the selection fold


def main():
    zs = [np.load(f, allow_pickle=True) for f in sorted((D / "counts").glob("block_*.npz"))]
    C = np.concatenate([np.concatenate([z["raw"], z["hmm"]], axis=0) for z in zs], axis=2)
    obs = np.concatenate([z["obs_sec"] for z in zs]); fold = np.concatenate([z["fold"] for z in zs])
    tl = SimpleNamespace(obs_sec=obs)
    has = C[0, 0, :, 0] > 0
    pool = np.flatnonzero(np.isin(fold, [1, 2, 3])); test = np.flatnonzero(fold == 4)
    pool_af, pool_free = pool[has[pool]], pool[~has[pool]]
    rng = np.random.default_rng(20261207); rows = []
    for alpha in ALPHAS:
        for n in NS:
            abst, miss, fa, cover = [], [], [], []
            for _ in range(REPS):
                if n >= len(pool_af):
                    cal = np.concatenate([pool_af, pool_free])
                else:
                    caf = rng.choice(pool_af, n, replace=False)
                    k = int(round(n * len(pool_free) / len(pool_af)))
                    cal = np.concatenate([caf, rng.choice(pool_free, k, replace=False)])
                info = al.select(C, tl, cal, rule="crc", alpha=alpha, tail_weight=0.5, shapes=[SHAPE])
                if info["status"] != "certified":
                    abst.append(1); continue
                abst.append(0)
                c = C[SHAPE, info["l"]][test]; m = c[:, 0] > 0
                mr = (c[m, 1] / c[m, 0]).mean(); f24 = (24 * c[:, 3] / (obs[test] / 3600)).mean()
                miss.append(mr); fa.append(f24); cover.append(mr <= alpha + 1e-12)
            rows.append(dict(alpha=alpha, n_cal_af=n, reps=REPS, abstain_rate=float(np.mean(abst)),
                             mean_test_miss=float(np.mean(miss)) if miss else np.nan,
                             p_test_miss_le_alpha=float(np.mean(cover)) if cover else np.nan,
                             mean_fa24=float(np.mean(fa)) if fa else np.nan,
                             n_issued=len(miss)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(Path.home() / "af66_work/npjdm/results/small_n_validity.csv", index=False)


if __name__ == "__main__":
    main()
