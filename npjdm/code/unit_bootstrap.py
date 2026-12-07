#!/usr/bin/env python3
"""Patient-cluster bootstrap (1,000 resamples) of window F1 and sensitivity under window-random and patient-grouped
folds (cached out-of-fold probabilities from g2_analysis.py; same window order). Output: results/unit_bootstrap.csv"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path.home() / "af66_work/scripts")); import alertlib as al  # noqa
NP = Path.home() / "af66_work/npjdm"; rows = []
for c in ["cpsc", "shdb", "afdb"]:
    df = pd.read_parquet(NP / f"cohorts/{c}.parquet").rename(columns={"af_fraction": "true_fraction"})
    f = al.build_timeline(df).frame; y = f.true_label.to_numpy(int); z = np.load(NP / f"g2/oof_{c}.npz")
    pid = pd.factorize(f.patient_id)[0]; P = pid.max() + 1
    stats = {}
    for tag in ("pg", "pr"):
        pr = z[tag] >= 0.5
        tp = np.bincount(pid, (pr & (y == 1)), P); fp = np.bincount(pid, (pr & (y == 0)), P); fn = np.bincount(pid, (~pr & (y == 1)), P)
        stats[tag] = (tp, fp, fn)
    rng = np.random.default_rng(20261207); d_f1, d_se, f1s = [], [], {"pg": [], "pr": []}
    def f1(t, b): tp, fp, fn = [x[b].sum() for x in t]; return 2 * tp / (2 * tp + fp + fn), tp / (tp + fn)
    full = {k: f1(v, np.arange(P)) for k, v in stats.items()}
    for _ in range(1000):
        b = rng.integers(0, P, P); g = f1(stats["pg"], b); r = f1(stats["pr"], b)
        f1s["pg"].append(g[0]); f1s["pr"].append(r[0]); d_f1.append(r[0] - g[0]); d_se.append(r[1] - g[1])
    q = lambda v: (np.quantile(v, .025), np.quantile(v, .975))
    rows.append(dict(cohort=c, patients=P, f1_grouped=full["pg"][0], f1_random=full["pr"][0], f1_grouped_lo=q(f1s["pg"])[0], f1_grouped_hi=q(f1s["pg"])[1],
                     f1_random_lo=q(f1s["pr"])[0], f1_random_hi=q(f1s["pr"])[1], d_f1=full["pr"][0] - full["pg"][0], d_f1_lo=q(d_f1)[0], d_f1_hi=q(d_f1)[1],
                     d_sens=full["pr"][1] - full["pg"][1], d_sens_lo=q(d_se)[0], d_sens_hi=q(d_se)[1]))
o = pd.DataFrame(rows); o.to_csv(NP / "results/unit_bootstrap.csv", index=False); print(o.round(3).to_string(index=False))
