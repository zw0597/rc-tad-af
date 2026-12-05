#!/usr/bin/env python3
"""Three additional robustness analyses (AIIM revision).

A. Quasi-prospective (temporal) validation: calibrate the threshold on the earlier
   60% of patients of a cohort, apply it unchanged to the later 40% (and the
   reverse split). Isolates drift in the calibration population; the probe is the
   cross-fitted one, i.e. not retrained, so the test is about threshold drift, not
   model drift.
B. Second risk control: on Icentia11k, where 247 of 267 patients have no AF, bound
   the expected false-alert rate of patients without AF (CRC on loss min(B_i/beta,1))
   and report what that bound costs in miss rate on the 20 AF patients. Also the
   joint operating point (both bounds).
C. Cross-site transfer: calibrate the threshold on one cohort and apply it, without
   recalibration, to the other; compare with local calibration.

Outputs: runs/quasi_prospective.csv, runs/dual_risk.csv, runs/cross_site.csv
"""
from __future__ import annotations

import ast
import json

import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import ROOT, load

ALPHA = 0.10
BETA = 1.0          # false alerts per 24 h, patients without AF
DELTA = 0.10
TAIL_W = 0.5
STREAMS = ["ecgfounder", "rr_hgb"]


def selected_shape(ds: str, stream: str):
    log = pd.read_csv(ROOT / f"decoder_{ds}" / "selection_log.csv")
    sub = log[(log.rule == "RC-TAD") & (log.stream == stream)]
    if not len(sub):
        return None
    t = ast.literal_eval(sub["shape"].mode().iloc[0])
    return (True, tuple(t[1:])) if t[0] == "HMM" else (False, tuple(t))


def stream_vector(ds: str, stream: str, frame, smoothed: bool) -> np.ndarray:
    if smoothed:
        h = pd.read_parquet(ROOT / f"streams_{ds}_hmm.parquet")
        q = frame[["window_id"]].merge(h, on="window_id", how="left")[f"{stream}__out"].to_numpy(float)
        return np.nan_to_num(q)
    return np.nan_to_num(frame[f"{stream}__out"].to_numpy(float))


def counts(p: np.ndarray, tl, shape) -> np.ndarray:
    out = np.zeros((len(al.LAMBDAS), len(tl.patients), 6))
    for i, lam in enumerate(al.LAMBDAS):
        out[i] = al.patient_counts(al.decode(p, float(lam), shape, tl), tl)
    return out


def miss_risk(C, tl, idx):
    n_ep = C[:, idx, 0]
    has = n_ep[0] > 0
    miss = np.where(has, C[:, idx, 1] / np.maximum(n_ep, 1), 0.0)
    return miss[:, has].mean(1), int(has.sum())


def fa_per24(C, tl, idx):
    hours = tl.obs_sec[idx] / 3600.0
    return 24.0 * C[:, idx, 3] / hours


def crc_prefix(risk, n, alpha):
    """Largest lambda whose prefix is admissible (loss increasing in lambda)."""
    bound = (n * risk + 1.0) / (n + 1.0)
    ok = bound <= alpha
    feasible = np.cumsum(~ok) == 0
    return feasible


def crc_suffix(risk, n, beta):
    """Smallest lambda whose suffix (all larger thresholds) is admissible (loss decreasing)."""
    bound = (n * risk + 1.0) / (n + 1.0)
    ok = bound <= beta
    feasible = np.flip(np.cumprod(np.flip(ok.astype(int)))).astype(bool)
    return feasible


def objective_at(C, tl, l, idx):
    hours = tl.obs_sec[idx] / 3600.0
    fa = 24.0 * C[l, idx, 3] / hours
    fph = 24.0 * (C[l, idx, 5] / 3600.0) / hours
    return al.objective(fa, TAIL_W, fph)


def pick(C, tl, feasible, idx):
    feasible = feasible.copy()
    feasible[0] = False          # lambda = 0 is the always-on fallback, not a rule
    if not feasible.any():
        return None
    obj = np.array([objective_at(C, tl, l, idx) for l in range(len(al.LAMBDAS))])
    l = int(np.argmin(np.where(feasible, obj, np.inf)))
    return l


def metrics(C, tl, l, idx):
    d = al.patient_table(C[l], tl, idx)
    if "miss_rate" in d:
        m = d["miss_rate"].dropna()
        mr = float(m.mean()) if len(m) else float("nan")
    return {"miss": mr, "fa24": float(d["fa24"].mean()), "alerted": float((d["n_pred"] > 0).mean())}


def main():
    rows_a, rows_b, rows_c = [], [], []
    cache = {}
    for ds in ["iridia", "ltafdb", "icentia"]:
        frame, tl = load(ds)
        n_ep = np.bincount(tl.ep_patient, minlength=len(tl.patients))
        for stream in STREAMS:
            shp = selected_shape(ds, stream)
            if shp is None:
                continue
            smoothed, shape = shp
            p = stream_vector(ds, stream, frame, smoothed)
            C = counts(p, tl, shape)
            cache[(ds, stream)] = (tl, C, n_ep)
            print("counts done", ds, stream, shape, flush=True)

    # ---- A. quasi-prospective
    for (ds, stream), (tl, C, n_ep) in cache.items():
        order = np.argsort(tl.patients)
        cut = int(round(0.6 * len(order)))
        for name, cal, tst in [("early->late", order[:cut], order[cut:]),
                               ("late->early", order[cut:], order[:cut])]:
            risk, n = miss_risk(C, tl, cal)
            feas = crc_prefix(risk, n, ALPHA)
            l = pick(C, tl, feas, cal)
            if l is None:
                rows_a.append({"dataset": ds, "stream": stream, "split": name, "threshold": 0,
                               "cal_patients": n, "test_patients": int((n_ep[tst] > 0).sum()),
                               "miss": float("nan"), "fa24": float("nan"), "status": "abstain"})
                continue
            m = metrics(C, tl, l, tst)
            rows_a.append({"dataset": ds, "stream": stream, "split": name,
                           "threshold": float(al.LAMBDAS[l]), "cal_patients": n,
                           "test_patients": int((n_ep[tst] > 0).sum()),
                           "miss": m["miss"], "fa24": m["fa24"], "status": "certified"})
            print("A", rows_a[-1], flush=True)
    pd.DataFrame(rows_a).to_csv(ROOT / "quasi_prospective.csv", index=False)

    # ---- B. dual risk on Icentia11k (247 without AF)
    tl, C, n_ep = cache[("icentia", "ecgfounder")]
    af = np.flatnonzero(n_ep > 0)
    non = np.flatnonzero(n_ep == 0)
    fa = fa_per24(C, tl, non)
    loss = np.minimum(fa / BETA, 1.0)
    fa_feas = crc_suffix(loss.mean(1), len(non), ALPHA)
    # miss bound (20 AF patients) for reference
    risk, n = miss_risk(C, tl, af)
    miss_feas = crc_prefix(risk, n, ALPHA)
    fa_feas = fa_feas.copy(); fa_feas[0] = False
    # binary second risk: share of patients without AF who receive any alert
    any_alert = (C[:, non, 2] > 0).astype(float)
    pat_feas = crc_suffix(any_alert.mean(1), len(non), 0.10)
    pat_feas = pat_feas.copy(); pat_feas[0] = False
    l_pat = int(np.flatnonzero(pat_feas)[0]) if pat_feas.any() else None
    l_fa = int(np.flatnonzero(fa_feas)[0]) if fa_feas.any() else None
    l_miss = pick(C, tl, miss_feas, af)
    l_joint = pick(C, tl, fa_feas & miss_feas, af)
    for tag, l in [("miss-only", l_miss), ("fa-only", l_fa), ("fa-patient", l_pat), ("joint", l_joint)]:
        if l is None:
            rows_b.append({"rule": tag, "threshold": float("nan"), "nonAF_fa24": float("nan"),
                           "nonAF_alerted": float("nan"), "AF_miss": float("nan")})
            continue
        d_non = al.patient_table(C[l], tl, non)
        m = metrics(C, tl, l, af)
        rows_b.append({"rule": tag, "threshold": float(al.LAMBDAS[l]),
                       "nonAF_fa24": float(d_non["fa24"].mean()),
                       "nonAF_alerted": float((d_non["n_pred"] > 0).mean()),
                       "AF_miss": m["miss"]})
        print("B", rows_b[-1], flush=True)
    nn = len(non)
    grid = pd.DataFrame({"lambda": al.LAMBDAS,
                         "miss_hat_AF": risk, "miss_bound": (n * risk + 1) / (n + 1),
                         "fa_loss_hat": loss.mean(1), "fa_loss_bound": (nn * loss.mean(1) + 1) / (nn + 1),
                         "alerted_hat": any_alert.mean(1), "alerted_bound": (nn * any_alert.mean(1) + 1) / (nn + 1),
                         "nonAF_fa24": fa.mean(1)})
    grid.to_csv(ROOT / "dual_risk_grid.csv", index=False)
    pd.DataFrame(rows_b).to_csv(ROOT / "dual_risk.csv", index=False)

    # ---- C. cross-site transfer without recalibration
    for stream in STREAMS:
        if ("iridia", stream) not in cache or ("ltafdb", stream) not in cache:
            continue
        for src, dst in [("iridia", "ltafdb"), ("ltafdb", "iridia")]:
            tls, Cs, nes = cache[(src, stream)]
            tld, Cd, ned = cache[(dst, stream)]
            risk, n = miss_risk(Cs, tls, np.arange(len(tls.patients)))
            feas = crc_prefix(risk, n, ALPHA)
            l = pick(Cs, tls, feas, np.arange(len(tls.patients)))
            if l is None:
                continue
            # local calibration for reference
            risk_d, n_d = miss_risk(Cd, tld, np.arange(len(tld.patients)))
            feas_d = crc_prefix(risk_d, n_d, ALPHA)
            l_d = pick(Cd, tld, feas_d, np.arange(len(tld.patients)))
            m = metrics(Cd, tld, l, np.arange(len(tld.patients)))
            m_d = metrics(Cd, tld, l_d, np.arange(len(tld.patients))) if l_d is not None else {}
            rows_c.append({"stream": stream, "train": src, "test": dst,
                           "lambda_transfer": float(al.LAMBDAS[l]),
                           "lambda_local": float(al.LAMBDAS[l_d]) if l_d is not None else float("nan"),
                           "miss_transfer": m["miss"], "fa24_transfer": m["fa24"],
                           "miss_local": m_d.get("miss", float("nan")),
                           "fa24_local": m_d.get("fa24", float("nan"))})
            print("C", rows_c[-1], flush=True)
    pd.DataFrame(rows_c).to_csv(ROOT / "cross_site.csv", index=False)


if __name__ == "__main__":
    main()
