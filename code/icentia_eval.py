#!/usr/bin/env python3
"""Locked third-cohort evaluation on Icentia11k (protocol: runs/icentia_protocol.json).

Shape pre-specified: (HMM, 0.2, 1, 1), the shape selected on IRIDIA-AF as development cohort for the
ECGFounder stream (the one transferred to LTAFDB). Threshold: CRC on tuning patients of the other
folds (alpha = 0.10). Endpoints over all patients and separately over the patients without AF.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import alertlib as al
import compare_published as cp
from run_decoders import ROOT, bootstrap, counts_for, load, nested, rule_specs

DS, STREAM, ALPHA = "icentia", "ecgfounder", 0.10
SHAPE = (0.2, 1, 1)
OUT = ROOT / "decoder_icentia"


def crc_grid(fn, frame, tl, cols, pat_fold):
    """CRC-calibrate a monotone rule fn(p, lam) fold by fold; returns per-patient test table + log."""
    def grid(p):
        p = np.nan_to_num(p.astype(float), nan=0.0)
        return np.stack([al.patient_counts(np.ones(len(p), bool) if lam <= 0 else fn(p, float(lam)), tl)
                         for lam in al.LAMBDAS])[None]
    c_out = grid(cols["out"])
    parts, log = [], []
    for k in sorted(np.unique(pat_fold)):
        tune, test = np.flatnonzero(pat_fold != k), np.flatnonzero(pat_fold == k)
        info = al.select(grid(cols[f"in{k}"]), tl, tune, rule="crc", alpha=ALPHA, tail_weight=0.5, shapes=[0])
        d = al.patient_table(c_out[0, info["l"]], tl, test); d["fold"] = k
        parts.append(d)
        log.append({"fold": int(k), "lambda": info["lambda"], "status": info["status"], "n_cal": info["n_cal"],
                    "n_certified": info["n_certified"]})
    return pd.concat(parts, ignore_index=True), log


def stream_cols(frame, path=None):
    src = frame if path is None else frame[["window_id"]].merge(pd.read_parquet(path), on="window_id", how="left",
                                                                 validate="one_to_one")
    return {c.split("__")[1]: src[c].to_numpy(float) for c in src.columns if c.startswith(f"{STREAM}__")}


def main():
    OUT.mkdir(exist_ok=True)
    frame, tl = load(DS)
    pat_fold = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
    counts = counts_for(DS, STREAM, frame, tl)
    dev_shape = al.NS + al.SHAPES.index(SHAPE)
    specs = {k: v for k, v in rule_specs(dev_shape, dev_shape, None).items()
             if k in ("Fixed 0.5", "Fixed 0.5 + 60 s", "Window-F1 threshold", "HMM-Viterbi", "Empirical constraint",
                      "CRC + 60 s", "RC-TAD")}
    tables, log = nested(counts, tl, frame, STREAM, specs, ALPHA, 0.10)
    logs = [dict(x, rule=x["rule"]) for x in log]
    raw = stream_cols(frame)
    lag4 = stream_cols(frame, ROOT / "streams_icentia_hmm_lag4.parquet")
    # causal RC-TAD: same shape on the 2-min fixed-lag smoothed stream
    t, lg = crc_grid(lambda p, lam: al.decode(p, lam, SHAPE, tl), frame, tl, lag4, pat_fold)
    tables["RC-TAD (causal, 2-min lag)"] = t
    logs += [dict(x, rule="RC-TAD (causal, 2-min lag)", stream=STREAM) for x in lg]
    # published rules, raw (threshold 0.5) and CRC-calibrated, plus local window conformal
    p_out = np.nan_to_num(raw["out"])
    allp = np.arange(len(tl.patients))
    for r, fn in cp.RULE_FN.items():
        tables[r] = al.patient_table(al.patient_counts(fn(p_out, tl), tl), tl, allp)
        t, lg = crc_grid(lambda p, lam, fn=fn: fn(p, tl, lam), frame, tl, raw, pat_fold)
        tables[r + " + CRC"] = t
        logs += [dict(x, rule=r + " + CRC", stream=STREAM) for x in lg]
    conf = []
    for k in sorted(np.unique(pat_fold)):
        test = np.flatnonzero(pat_fold == k)
        m = ((frame["fold"] != k) & (frame["true_label"] == 1)).to_numpy()
        thr = cp.conformal_threshold(raw[f"in{k}"][m], ALPHA)
        d = al.patient_table(al.patient_counts(al.decode(p_out, thr, (0.0, 0, 1), tl), tl), tl, test); d["fold"] = k
        conf.append(d)
        logs.append({"rule": "Window conformal (local)", "stream": STREAM, "fold": int(k), "lambda": thr})
    tables["Window conformal (local)"] = pd.concat(conf, ignore_index=True)
    tables = {r: t.sort_values("patient").reset_index(drop=True) for r, t in tables.items()}
    for r, t in tables.items():
        t.to_csv(OUT / f"patients_{STREAM}_{r.replace(' ', '_').replace('/', '').replace(',', '')}.csv", index=False)
    summ, dl = bootstrap(tables, "RC-TAD", 1000, 20261128)
    summ.to_csv(OUT / "summary.csv", index=False); dl.to_csv(OUT / "paired_vs_rctad.csv", index=False)
    pd.DataFrame(logs).to_csv(OUT / "selection_log.csv", index=False)
    # patients without AF: false-alert load
    rng = np.random.default_rng(20261128)
    rows = []
    for r, t in tables.items():
        na = t[t["n_ep"] == 0]
        fa, fpm = na["fa24"].to_numpy(), na["fp_min24"].to_numpy()
        k = max(1, int(np.ceil(0.1 * len(fa))))
        bs = [fa[rng.integers(0, len(fa), len(fa))].mean() for _ in range(1000)]
        rows.append({"rule": r, "patients": len(na), "fa24_mean": fa.mean(), "fa24_lo": np.quantile(bs, 0.025),
                     "fa24_hi": np.quantile(bs, 0.975), "fa24_median": np.median(fa),
                     "fa24_cvar90": np.sort(fa)[-k:].mean(), "pct_zero_fa": 100 * np.mean(fa == 0),
                     "pct_gt10": 100 * np.mean(fa > 10), "fp_min24": fpm.mean()})
    nonaf = pd.DataFrame(rows); nonaf.to_csv(OUT / "nonaf_summary.csv", index=False)
    print(summ[["rule", "patient_miss_rate", "patient_miss_rate_lo", "patient_miss_rate_hi", "episode_sensitivity",
                "episode_ppv", "fa24_mean", "fa24_cvar90", "fp_min24"]].round(4).to_string(index=False))
    print(nonaf.round(3).to_string(index=False))
    st = pd.DataFrame(logs)
    print(st[st.rule.isin(["RC-TAD", "RC-TAD (causal, 2-min lag)"])][["rule", "fold", "lambda", "status"]].to_string())
    (OUT / "report.json").write_text(json.dumps({"patients": int(len(tl.patients)),
                                                 "af_patients": int((np.bincount(tl.ep_patient, minlength=len(tl.patients)) > 0).sum()),
                                                 "episodes": int(tl.ep_cover.shape[0]), "windows": int(len(frame)),
                                                 "hours": float(tl.obs_sec.sum() / 3600)}, indent=2))


if __name__ == "__main__":
    main()
