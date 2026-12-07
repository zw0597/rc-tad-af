#!/usr/bin/env python3
"""HMM forward-backward smoothing of probability streams.

The smoother is a two-state HMM whose stay probabilities are estimated from the
reference labels of the *same training patients as the probe* (cross-fitted), and whose emissions are the
class-balanced probe posteriors (likelihood ratio p/(1-p)). Because the
smoother depends neither on the threshold lambda nor on the target cohort's
calibration labels, applying the monotone decoder to the smoothed stream keeps
Proposition 1 and Theorem 1 intact.

Output per dataset D: runs/streams_D_hmm.parquet with, for every stream S,
  S__out, S__in{k}  smoothed with transitions fitted on the same training folds as
                    the corresponding probe (cross-fitted)
  S__devout         identical to S__out (used when D serves as development cohort)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.home() / "af66_work/runs"
OTHER = {"iridia": "ltafdb", "ltafdb": "iridia"}
STREAMS = ["ecgfounder", "rr_hgb"]


def ordered(ds: str) -> pd.DataFrame:
    f = pd.read_parquet(ROOT / f"streams_{ds}.parquet")
    f = f.sort_values(["patient_id", "seq_id", "start_sec"]).reset_index(drop=True)
    key = f["patient_id"].astype(str) + "|" + f["seq_id"].astype(str)
    f["seq_code"] = pd.factorize(key)[0]
    return f


def transitions(f: pd.DataFrame) -> tuple[float, float]:
    y = f["true_label"].to_numpy(int)
    same = np.r_[False, f["seq_code"].to_numpy()[1:] == f["seq_code"].to_numpy()[:-1]]
    idx = np.flatnonzero(same)
    frm, to = y[idx - 1], y[idx]
    stay1 = 1 - np.sum((frm == 1) & (to == 0)) / max(1, np.sum(frm == 1))
    stay0 = 1 - np.sum((frm == 0) & (to == 1)) / max(1, np.sum(frm == 0))
    return float(stay1), float(stay0)


def forward_backward(p: np.ndarray, seq: np.ndarray, stay1: float, stay0: float) -> np.ndarray:
    """Posterior P(AF_t | whole sequence); vectorised across sequences (padded)."""
    pc = np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1 - 1e-6)
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    lens = np.diff(np.r_[starts, len(p)])
    S, T = len(starts), lens.max()
    pos = np.arange(len(p)) - np.repeat(starts, lens)
    row = np.repeat(np.arange(S), lens)
    L1 = np.ones((S, T)); L0 = np.ones((S, T))
    L1[row, pos] = pc; L0[row, pos] = 1 - pc
    valid = np.zeros((S, T), bool); valid[row, pos] = True
    A = np.array([[stay0, 1 - stay0], [1 - stay1, stay1]])  # from state (0,1) -> to (0,1)
    f0 = np.zeros((S, T)); f1 = np.zeros((S, T))
    a0, a1 = 0.5 * L0[:, 0], 0.5 * L1[:, 0]
    z = a0 + a1; f0[:, 0], f1[:, 0] = a0 / z, a1 / z
    for t in range(1, T):
        p0 = f0[:, t - 1] * A[0, 0] + f1[:, t - 1] * A[1, 0]
        p1 = f0[:, t - 1] * A[0, 1] + f1[:, t - 1] * A[1, 1]
        a0, a1 = p0 * L0[:, t], p1 * L1[:, t]
        z = a0 + a1
        f0[:, t], f1[:, t] = a0 / z, a1 / z
    b0 = np.ones((S, T)); b1 = np.ones((S, T))
    for t in range(T - 2, -1, -1):
        v = valid[:, t + 1]
        n0 = A[0, 0] * L0[:, t + 1] * b0[:, t + 1] + A[0, 1] * L1[:, t + 1] * b1[:, t + 1]
        n1 = A[1, 0] * L0[:, t + 1] * b0[:, t + 1] + A[1, 1] * L1[:, t + 1] * b1[:, t + 1]
        z = n0 + n1
        b0[:, t] = np.where(v, n0 / z, 1.0)
        b1[:, t] = np.where(v, n1 / z, 1.0)
    post = f1 * b1 / (f1 * b1 + f0 * b0)
    return post[row, pos]


def fixed_lag(p: np.ndarray, seq: np.ndarray, stay1: float, stay0: float, lag: int) -> np.ndarray:
    """Causal posterior P(AF_t | p_{1:t+lag}); lag=0 is the forward filter. Available `lag` windows
    after window t, so the smoother never uses information beyond t+lag."""
    pc = np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1 - 1e-6)
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    lens = np.diff(np.r_[starts, len(p)])
    S, T = len(starts), lens.max()
    pos = np.arange(len(p)) - np.repeat(starts, lens)
    row = np.repeat(np.arange(S), lens)
    E = np.ones((S, T + lag, 2))
    E[row, pos, 0] = 1 - pc; E[row, pos, 1] = pc
    A = np.array([[stay0, 1 - stay0], [1 - stay1, stay1]])
    f = np.zeros((S, T, 2))
    a = 0.5 * E[:, 0]
    f[:, 0] = a / a.sum(-1, keepdims=True)
    for t in range(1, T):
        a = (f[:, t - 1] @ A) * E[:, t]
        f[:, t] = a / a.sum(-1, keepdims=True)
    g = np.ones((S, T, 2))
    for k in range(lag, 0, -1):
        g = (E[:, k:k + T] * g) @ A.T
        g = g / g.sum(-1, keepdims=True)
    post = f[..., 1] * g[..., 1] / (f[..., 0] * g[..., 0] + f[..., 1] * g[..., 1])
    return post[row, pos]


def transitions_on(f: pd.DataFrame, mask: np.ndarray) -> tuple[float, float]:
    """Stay probabilities from reference labels of the windows in `mask` (training patients)."""
    y = f["true_label"].to_numpy(int)
    seq = f["seq_code"].to_numpy()
    same = np.r_[False, seq[1:] == seq[:-1]] & mask & np.r_[False, mask[:-1]]
    idx = np.flatnonzero(same)
    frm, to = y[idx - 1], y[idx]
    stay1 = 1 - np.sum((frm == 1) & (to == 0)) / max(1, np.sum(frm == 1))
    stay0 = 1 - np.sum((frm == 0) & (to == 1)) / max(1, np.sum(frm == 0))
    return float(stay1), float(stay0)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fb", choices=["fb", "filt", "lag4"])
    ap.add_argument("--datasets", default="iridia,ltafdb")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    msuf = "" if args.mode == "fb" else f"_{args.mode}"
    lag = {"filt": 0, "lag4": 4}.get(args.mode)

    def smooth(p, seq, st1, st0):
        return forward_backward(p, seq, st1, st0) if lag is None else fixed_lag(p, seq, st1, st0, lag)
    log = {}
    for ds in args.datasets.split(","):
        f = ordered(ds + tag)
        streams = [c[:-5] for c in f.columns if c.endswith("__out")]
        fold = f["fold"].to_numpy(int)
        folds = sorted(np.unique(fold))
        seq = f["seq_code"].to_numpy()
        out = f[["dataset", "patient_id", "source_record_id", "seq_id", "window_id", "start_sec", "end_sec",
                 "true_label", "true_fraction", "include", "fold"]].copy()
        trans = {}
        for j in folds:  # outer probe for fold j: trained on folds != j
            trans[("out", j)] = transitions_on(f, fold != j)
        for j in folds:
            for k in folds:
                if k != j:  # inner probe for fold j when k is outer: trained on folds not in {j,k}
                    trans[(k, j)] = transitions_on(f, (fold != j) & (fold != k))
        for s in streams:
            res = {c: np.full(len(f), np.nan, np.float32) for c in ["out"] + [f"in{k}" for k in folds]}
            for j in folds:
                rows = fold == j
                post = smooth(f[f"{s}__out"].to_numpy(float), seq, *trans[("out", j)])
                res["out"][rows] = post[rows]
                for k in folds:
                    if k != j:
                        post = smooth(f[f"{s}__in{k}"].to_numpy(float), seq, *trans[(k, j)])
                        res[f"in{k}"][rows] = post[rows]
            for c, v in res.items():
                out[f"{s}__{c}"] = v
            out[f"{s}__devout"] = out[f"{s}__out"]
            print(ds, s, "done", flush=True)
        log[ds] = {str(k): v for k, v in trans.items()}
        out.to_parquet(ROOT / f"streams_{ds}{tag}_hmm{msuf}.parquet", index=False)
    dsuf = "" if args.datasets == "iridia,ltafdb" else "_" + args.datasets.replace(",", "_")
    (ROOT / f"hmm_transitions{tag}{msuf}{dsuf}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
