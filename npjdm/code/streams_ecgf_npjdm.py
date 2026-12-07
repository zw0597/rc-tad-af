#!/usr/bin/env python3
"""Add the frozen-ECGFounder stream (nested patient-disjoint cross-fitted logistic probe on the 1,024-d
embedding; standardisation fitted on training patients; class-balanced) to runs/streams_<cohort>.parquet,
using the same patient folds as the RR/HRV stream. Probe settings identical to IRIDIA-AF/LTAFDB.

Usage: streams_ecgf_npjdm.py <cohort>
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RUNS = Path.home() / "af66_work/runs"
EMB = Path.home() / "af66_work/npjdm/emb"


def fit_predict(xtr, ytr, xte):
    sc = StandardScaler().fit(xtr)
    m = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs", C=1.0)
    return m.fit(sc.transform(xtr), ytr).predict_proba(sc.transform(xte))[:, 1]


def main(name, max_train=200_000, seed=20261128):
    st = pd.read_parquet(RUNS / f"streams_{name}.parquet")
    E = np.load(EMB / f"{name}_ecgfounder.npy", mmap_mode="r")
    assert (EMB / f"{name}_ecgfounder.progress").read_text().strip() == str(E.shape[0]), "embedding incomplete"
    X = np.asarray(E[st.window_id.to_numpy()], dtype=np.float32)
    y = st.true_label.to_numpy(int); fold = st.fold.to_numpy(int); folds = sorted(np.unique(fold))
    rng = np.random.default_rng(seed)

    def cap(mask):  # subsample very large training sets (stratified) to bound the cost of the probe
        idx = np.flatnonzero(mask)
        if len(idx) <= max_train:
            return idx
        out = []
        for c in (0, 1):
            ic = idx[y[idx] == c]
            out.append(rng.choice(ic, size=min(len(ic), max_train // 2), replace=False))
        return np.sort(np.concatenate(out))

    p_out = np.full(len(st), np.nan); p_in = {k: np.full(len(st), np.nan) for k in folds}
    for j in folds:
        tr = cap(fold != j); te = fold == j
        p_out[te] = fit_predict(X[tr], y[tr], X[te]); print(name, "ecgf outer", j, flush=True)
    for j, k in itertools.combinations(folds, 2):
        tr = cap((fold != j) & (fold != k)); pm = (fold == j) | (fold == k)
        prob = fit_predict(X[tr], y[tr], X[pm]); idx = np.flatnonzero(pm); fj = fold[idx]
        p_in[k][idx[fj == j]] = prob[fj == j]; p_in[j][idx[fj == k]] = prob[fj == k]
        print(name, "ecgf pair", (j, k), flush=True)
    st["ecgfounder__out"] = p_out.astype(np.float32)
    for k in folds:
        st[f"ecgfounder__in{k}"] = p_in[k].astype(np.float32)
    st.to_parquet(RUNS / f"streams_{name}.parquet", index=False)
    from sklearn.metrics import roc_auc_score
    print("wrote", name, "window AUROC out-of-fold: ecgfounder %.4f, rr_hgb %.4f" % (
        roc_auc_score(y, p_out), roc_auc_score(y, st.rr_hgb__out.to_numpy())))


if __name__ == "__main__":
    main(sys.argv[1])
