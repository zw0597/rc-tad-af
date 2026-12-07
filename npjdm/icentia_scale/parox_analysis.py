#!/usr/bin/env python3
"""Icentia11k case-mix analysis: miss rate in patients with a paroxysmal pattern (AF in <95% of windows and at least
one AF onset inside a segment) under (i) calibration on all patients and (ii) pattern-conditional (Mondrian)
calibration, with the decoder shape re-selected on the selection fold restricted to the same pattern.
Output: results/paroxysmal.csv"""
import glob, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts")); import alertlib as al  # noqa
D = Path(__file__).parent
rows = []
for f in sorted(glob.glob(str(D / "pred/block_*.parquet"))):
    d = pd.read_parquet(f, columns=["patient_id", "seq_id", "true_label"])
    s = pd.DataFrame({"af": d.groupby("patient_id").true_label.mean()})
    d["prev"] = d.groupby(["patient_id", "seq_id"]).true_label.shift()
    s["onsets"] = d[(d.prev == 0) & (d.true_label == 1)].groupby("patient_id").size().reindex(s.index).fillna(0)
    rows.append(s)
pat = pd.concat(rows)
zs = [np.load(f, allow_pickle=True) for f in sorted((D / "counts").glob("block_*.npz"))]
C = np.concatenate([np.concatenate([z["raw"], z["hmm"]], axis=0) for z in zs], axis=2)
obs = np.concatenate([z["obs_sec"] for z in zs]); fold = np.concatenate([z["fold"] for z in zs])
pats = np.concatenate([z["patients"] for z in zs]); pat = pat.reindex(pats)
tl = SimpleNamespace(obs_sec=obs); has = C[0, 0, :, 0] > 0
parox = has & (pat.af.to_numpy() < 0.95) & (pat.onsets.to_numpy() > 0)
free = ~has
test = np.flatnonzero(fold == 4)


def choose(idx, alpha):
    best, bo = None, np.inf
    for s in al.ACTIVE:
        i = al.select(C, tl, idx, rule="crc", alpha=alpha, tail_weight=0.5, shapes=[s])
        if i["status"] == "certified" and i["tune_obj"] < bo:
            best, bo = s, i["tune_obj"]
    return best


def ev(s, l):
    c = C[s, l][test]; mr = c[:, 1] / np.maximum(c[:, 0], 1); fa = 24 * c[:, 3] / (obs[test] / 3600)
    m = c[:, 0] > 0; pm = parox[test]
    return dict(test_miss_all=mr[m].mean(), test_miss_paroxysmal=mr[pm].mean(), test_miss_other_af=mr[m & ~pm].mean(),
                fa24_all=fa.mean(), fa24_paroxysmal=fa[pm].mean(), fa24_afree=fa[free[test]].mean(), n_test_parox=int(pm.sum()))


out = []
for alpha in (0.10, 0.15, 0.20):
    for lab, selm, poolm in [("calibrated on all patients", np.ones_like(has), np.ones_like(has)),
                             ("pattern-conditional", parox | free, parox | free)]:
        sel = np.flatnonzero((fold == 0) & selm); pool = np.flatnonzero(np.isin(fold, [1, 2, 3]) & poolm)
        s = choose(sel, alpha)
        r = dict(alpha=alpha, calibration=lab, shape=al.shape_name(s) if s is not None else None,
                 n_cal_af=int(has[pool].sum()))
        if s is None:
            r["status"] = "no feasible shape on selection fold"; out.append(r); continue
        i = al.select(C, tl, pool, rule="crc", alpha=alpha, tail_weight=0.5, shapes=[s])
        r.update(status=i["status"], lam=i["lambda"])
        if i["status"] == "certified":
            r.update(ev(s, i["l"]))
        out.append(r)
o = pd.DataFrame(out); o.to_csv(D / "results/paroxysmal.csv", index=False)
print(f"paroxysmal-pattern patients {parox.sum()} of {has.sum()} with AF")
print(o.round(3).to_string(index=False))
