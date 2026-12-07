#!/usr/bin/env python3
"""After g2_analysis.py has cached OOF probabilities: (1) CPSC/SHDB CRC with a one-window rule to separate
data structure from rule choice; (2) record-length profile of CPSC."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, str(__import__("pathlib").Path.home() / "af66_work/scripts"))
import g2_analysis as g, alertlib as al
from sklearn.model_selection import GroupKFold
for name in ["cpsc", "shdb", "afdb"]:
    df = g.load(name); tl = al.build_timeline(df); df = tl.frame
    pg = np.load(g.OUT / f"oof_{name}.npz")["pg"]
    k = 5; pat_fold = np.zeros(len(tl.patients), int)
    for f, (tr, te) in enumerate(GroupKFold(k).split(df, df.true_label, df.patient_id)):
        pat_fold[np.unique(tl.patient_code[te])] = f
    for rname, shape in (("1-window threshold", (0.0, 0, 1)), ("1-window hysteresis+merge", (0.1, 1, 1))):
        pred = np.zeros(len(df), bool); abst = 0
        for f in range(k):
            lam, n = g.crc_lambda(pg, tl, np.flatnonzero(pat_fold != f), shape)
            wm = np.isin(tl.patient_code, np.flatnonzero(pat_fold == f))
            if lam is None:
                abst += 1; continue
            pred[wm] = al.decode(pg, lam, shape, tl)[wm]
        c = al.patient_counts(pred, tl); d = al.patient_table(c, tl, np.arange(len(tl.patients)))
        print(f"{name} {rname}: abstain {abst}/5, miss {d['miss_rate'].dropna().mean():.3f}, FA/24h {d['fa24'].mean():.2f}, >10/day {(d['fa24']>10).mean():.2f}", flush=True)
    rl = df.groupby("record_id").size() * 30 / 60
    print(f"{name} record length (min): median {rl.median():.1f}, <1 min {(rl<1).mean():.1%}, <5 min {(rl<5).mean():.1%}", flush=True)
