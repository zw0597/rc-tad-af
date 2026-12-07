#!/usr/bin/env python3
"""Nested patient-disjoint cross-fitted RR/HRV probability stream for the new cohorts, written in exactly the
schema of runs/streams_<dataset>.parquet used by smooth_streams.py and run_decoders.py.

Folds: 5 patient folds, AF-stratified (patients with and without AF dealt round-robin after a seeded shuffle).
Outer probe for fold j: trained on folds != j, predicts fold j (rr_hgb__out).
Inner probe for the pair (j, k): trained on folds not in {j, k}; a window in fold j gets rr_hgb__in{k}.
Model and features are identical to the RR/HRV stream of IRIDIA-AF and LTAFDB (18 RR features, HGB).

Usage: streams_rr_npjdm.py <cohort>   (cohort parquet from build_rr_cohort.py)
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

C = Path.home() / "af66_work/npjdm/cohorts"
RUNS = Path.home() / "af66_work/runs"
SEED = 20261128
FEAT = ["n_rr", "mean_rr", "std_rr", "cv_rr", "median_rr", "iqr_rr", "min_rr", "max_rr", "range_rr", "rmssd",
        "rmssd_norm", "pnn50", "pnn100", "mad_rr", "diff_std", "diff_median_abs", "short_rr_fraction",
        "long_rr_fraction"]


def fit_predict(xtr, ytr, xte):
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, l2_regularization=0.02, max_leaf_nodes=31,
                                       class_weight="balanced", random_state=SEED)
    return m.fit(xtr, ytr).predict_proba(xte)[:, 1]


def assign_folds(df, k=5):
    af = df.groupby("patient_id").true_label.max()
    rng = np.random.default_rng(SEED)
    fold = {}
    for grp in (af[af > 0].index.to_numpy(), af[af == 0].index.to_numpy()):
        g = grp.copy(); rng.shuffle(g)
        for i, p in enumerate(g):
            fold[p] = i % k
    return df.patient_id.map(fold).to_numpy(int)


def main(name):
    df = pd.read_parquet(C / f"{name}.parquet").sort_values(["patient_id", "record_id", "start_sec"]).reset_index(drop=True)
    out = pd.DataFrame({"dataset": name, "patient_id": df.patient_id, "source_record_id": df.record_id,
                        "seq_id": df.record_id, "window_id": df.window_id, "start_sec": df.start_sec,
                        "end_sec": df.end_sec, "true_label": df.true_label.astype(int),
                        "true_fraction": df.af_fraction.astype(float), "include": 1})
    out["fold"] = assign_folds(df)
    X = df[FEAT].to_numpy(np.float32); y = out.true_label.to_numpy(int); fold = out.fold.to_numpy()
    folds = sorted(np.unique(fold))
    p_out = np.full(len(df), np.nan); p_in = {k: np.full(len(df), np.nan) for k in folds}
    for j in folds:
        tr, te = fold != j, fold == j
        p_out[te] = fit_predict(X[tr], y[tr], X[te]); print(name, "outer", j, flush=True)
    for j, k in itertools.combinations(folds, 2):
        tr = (fold != j) & (fold != k); pm = (fold == j) | (fold == k)
        prob = fit_predict(X[tr], y[tr], X[pm]); idx = np.flatnonzero(pm); fj = fold[idx]
        p_in[k][idx[fj == j]] = prob[fj == j]; p_in[j][idx[fj == k]] = prob[fj == k]
        print(name, "pair", (j, k), flush=True)
    out["rr_hgb__out"] = p_out.astype(np.float32)
    for k in folds:
        out[f"rr_hgb__in{k}"] = p_in[k].astype(np.float32)
    dst = RUNS / f"streams_{name}.parquet"
    out.to_parquet(dst, index=False)
    print("wrote", dst, out.shape, "patients per fold", out.groupby("fold").patient_id.nunique().tolist(),
          "AF patients per fold", out[out.true_label == 1].groupby("fold").patient_id.nunique().tolist())


if __name__ == "__main__":
    main(sys.argv[1])
