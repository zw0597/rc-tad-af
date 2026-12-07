#!/usr/bin/env python3
"""G2 go/no-go: do the three findings replicate on new cohorts with the cheapest stream (RR/HRV + HGB)?

F1 unit   : window-random vs patient-grouped 5-fold CV on identical windows -> inflation of F1/sensitivity.
F2 site   : (a) F1-optimal threshold varies across patient folds and cohorts; (b) a threshold calibrated on
            one cohort (CRC, 10% per-patient miss target, 60-s rule) applied to another without recalibration
            vs local calibration (cross-fitted) -> miss rate / false alerts per 24 h.
F3 layer  : on identical out-of-fold probabilities, false alerts per 24 h and per-patient miss rate across
            conventional rules (fixed 0.5, 0.5 + 60 s, F1-optimal threshold, CRC-calibrated decoders).

Usage: g2_analysis.py cohortA [cohortB ...]  (parquets from build_rr_cohort.py)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, str(Path.home() / "af66_work/scripts"))
import alertlib as al  # noqa: E402

warnings.filterwarnings("ignore")
C = Path.home() / "af66_work/npjdm/cohorts"
OUT = Path.home() / "af66_work/npjdm/g2"
OUT.mkdir(parents=True, exist_ok=True)
FEAT = ["mean_rr", "std_rr", "cv_rr", "median_rr", "iqr_rr", "min_rr", "max_rr", "range_rr", "rmssd",
        "rmssd_norm", "pnn50", "pnn100", "mad_rr", "diff_std", "diff_median_abs", "short_rr_fraction",
        "long_rr_fraction", "n_rr"]
ALPHA = 0.10
SEED = 20261205


def model():
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=0.02,
                                          class_weight="balanced", random_state=SEED)


def load(name):
    df = pd.read_parquet(C / f"{name}.parquet")
    df = df.rename(columns={"af_fraction": "true_fraction"})
    df["cohort"] = name
    return df


def oof(df, splitter, groups=None):
    p = np.full(len(df), np.nan)
    X, y = df[FEAT].to_numpy(float), df.true_label.to_numpy(int)
    for tr, te in splitter.split(X, y, groups):
        m = model().fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return p


def f1_opt_threshold(p, y):
    grid = np.arange(0.05, 0.96, 0.025)
    return float(grid[np.argmax([f1_score(y, p >= t) for t in grid])])


def patient_endpoints(p, tl, lam, shape):
    c = al.patient_counts(al.decode(p, float(lam), shape, tl), tl)
    d = al.patient_table(c, tl, np.arange(len(tl.patients)))
    miss = d["miss_rate"].dropna()
    return {"miss": float(miss.mean()) if len(miss) else float("nan"), "fa24": float(d["fa24"].mean()),
            "fa24_p90": float(np.percentile(d["fa24"], 90)), "gt10": float((d["fa24"] > 10).mean())}


def crc_lambda(p, tl, idx, shape, alpha=ALPHA):
    """Largest admissible threshold under CRC on patients idx with AF. The per-patient miss loss is
    non-decreasing in lambda (decoder monotonicity), so the admissible set is a prefix of the grid and a
    binary search returns the same threshold as a full scan."""
    has = np.bincount(tl.ep_patient, minlength=len(tl.patients)) > 0
    cal = np.array([i for i in idx if has[i]])
    n = len(cal)
    grid = al.LAMBDAS[1:]

    def ok(lam):
        c = al.patient_counts(al.decode(p, float(lam), shape, tl), tl)
        r = np.mean(c[cal, 1] / c[cal, 0])
        return (n * r + 1) / (n + 1) <= alpha

    lo, hi = -1, len(grid) - 1          # invariant: grid[:lo+1] admissible
    if not ok(grid[0]):
        return None, n
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(grid[mid]):
            lo = mid
        else:
            hi = mid - 1
    return float(grid[lo]), n


def cohort_block(name):
    df = load(name)
    tl = al.build_timeline(df)
    df = tl.frame
    y = df.true_label.to_numpy(int)
    groups = df.patient_id.to_numpy()
    res = {"cohort": name, "patients": int(df.patient_id.nunique()), "windows": int(len(df)),
           "hours": float(len(df) * 30 / 3600), "af_patients": int((df.groupby("patient_id").true_label.max() > 0).sum()),
           "episodes": int(len(tl.ep_patient))}
    # F1 unit (leakage)
    k = min(5, df.patient_id.nunique())
    cache = OUT / f"oof_{name}.npz"
    if cache.exists():
        z = np.load(cache); pg, pr = z["pg"], z["pr"]
    else:
        pg = oof(df, GroupKFold(n_splits=k), groups)
        pr = oof(df, KFold(n_splits=k, shuffle=True, random_state=SEED))
        np.savez_compressed(cache, pg=pg, pr=pr)
    for tag, p in (("grouped", pg), ("random", pr)):
        res[f"f1_{tag}"] = float(f1_score(y, p >= 0.5)); res[f"sens_{tag}"] = float(((p >= 0.5) & (y == 1)).sum() / max(1, y.sum()))
    res["f1_inflation"] = res["f1_random"] - res["f1_grouped"]; res["sens_inflation"] = res["sens_random"] - res["sens_grouped"]
    # F2a threshold variability across patient folds
    thr = []
    for tr, te in GroupKFold(n_splits=k).split(df, y, groups):
        thr.append(f1_opt_threshold(pg[te], y[te]))
    res["f1opt_thr_folds"] = thr
    # F3 decision layer on identical out-of-fold probabilities
    rules = {"fixed 0.5": (0.5, (0.0, 0, 1)), "fixed 0.5 + 60 s": (0.5, (0.0, 0, 2)),
             "F1-optimal threshold": (f1_opt_threshold(pg, y), (0.0, 0, 1))}
    pat_fold = np.zeros(len(tl.patients), int)
    for f, (tr, te) in enumerate(GroupKFold(n_splits=k).split(df, y, groups)):
        pat_fold[np.unique(tl.patient_code[te])] = f
    # CRC-calibrated 60-s rule and hysteresis rule, cross-fitted: threshold from other folds' patients
    for rname, shape in (("CRC 60 s", (0.0, 0, 2)), ("CRC hysteresis+merge", (0.1, 1, 2))):
        pred = np.zeros(len(df), bool); abst = 0
        for f in range(k):
            lam, n = crc_lambda(pg, tl, np.flatnonzero(pat_fold != f), shape)
            if lam is None:
                abst += 1; lam = 0.0
            wmask = np.isin(tl.patient_code, np.flatnonzero(pat_fold == f))
            pred[wmask] = al.decode(pg, lam, shape, tl)[wmask]
        c = al.patient_counts(pred, tl); d = al.patient_table(c, tl, np.arange(len(tl.patients)))
        res[f"rule::{rname}"] = {"miss": float(d["miss_rate"].dropna().mean()), "fa24": float(d["fa24"].mean()),
                                 "fa24_p90": float(np.percentile(d["fa24"], 90)), "gt10": float((d["fa24"] > 10).mean()),
                                 "abstain_folds": abst}
    for rname, (lam, shape) in rules.items():
        res[f"rule::{rname}"] = patient_endpoints(pg, tl, lam, shape)
    return res, df, tl, pg


def cross_site(blocks):
    """F2b: train on A (all patients), calibrate CRC 60-s threshold on A's out-of-fold stream, apply to B."""
    rows = []
    names = list(blocks)
    for a in names:
        for b in names:
            if a == b:
                continue
            _, dfa, tla, pga = blocks[a]; _, dfb, tlb, pgb = blocks[b]
            m = model().fit(dfa[FEAT].to_numpy(float), dfa.true_label.to_numpy(int))
            pb = m.predict_proba(dfb[FEAT].to_numpy(float))[:, 1]
            lam_a, _ = crc_lambda(pga, tla, np.arange(len(tla.patients)), (0.0, 0, 2))
            lam_b, _ = crc_lambda(pb, tlb, np.arange(len(tlb.patients)), (0.0, 0, 2))
            row = {"source": a, "target": b, "lam_source": lam_a, "lam_target_local": lam_b,
                   "thr_f1_source": f1_opt_threshold(pga, dfa.true_label.to_numpy()),
                   "thr_f1_target": f1_opt_threshold(pb, dfb.true_label.to_numpy())}
            for tag, lam in (("transfer", lam_a), ("local_insample", lam_b)):
                if lam is None:
                    row[f"{tag}_status"] = "abstain"
                    continue
                row[f"{tag}_status"] = "rule"
                e = patient_endpoints(pb, tlb, lam, (0.0, 0, 2))
                row.update({f"{tag}_{k}": v for k, v in e.items()})
            rows.append(row); print("cross", a, "->", b, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    names = sys.argv[1:]
    blocks, summ = {}, []
    for n in names:
        r, df, tl, pg = cohort_block(n)
        blocks[n] = (r, df, tl, pg); summ.append(r)
        print(json.dumps(r, indent=1, default=float), flush=True)
    json.dump(summ, open(OUT / ("g2_" + "_".join(names) + ".json"), "w"), indent=1, default=float)
    if len(names) > 1:
        cross_site(blocks).to_csv(OUT / ("g2_cross_" + "_".join(names) + ".csv"), index=False)
