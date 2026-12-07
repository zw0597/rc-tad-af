#!/usr/bin/env python3
"""Quasi-prospective validation: calibrate the decision rule on earlier patients of a cohort and apply it, unchanged,
to later patients. IRIDIA-AF is ordered by the recording date of each patient's first record (calendar time);
LTAFDB by record number and Icentia11k by patient index (de-identification order, not calendar time).
Rules: the decoder shape transferred from the other development cohort (both classifiers) and the 60-s threshold-only rule.
Output: results/quasi_prospective.csv"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts"))
import alertlib as al  # noqa
RUNS = Path.home() / "af66_work/runs"; NP = Path.home() / "af66_work/npjdm"
META = Path(os.environ.get("IRIDIA_METADATA", Path.home() / "data/iridia-af/data/metadata.csv"))   # metadata.csv of the IRIDIA-AF release
SHAPES = {"transferred shape": ("ecgfounder", (0.2, 2, 2), True), "threshold only (60 s)": ("rr_hgb", (0.0, 0, 2), False),
          "transferred shape (RR)": ("rr_hgb", (0.2, 0, 1), True)}
CUTS = [0.5, 0.6, 0.7]
B = 1000


def counts(c, stream):
    if not (RUNS / f"decoder_{c}" / f"counts_{stream}.npz").exists():   # Icentia11k: service-emulation blocks
        zs = [np.load(f, allow_pickle=True) for f in sorted((Path.home() / "af66_work/npjdm/icentia_scale/counts").glob("block_*.npz"))]
        out = {"out": np.concatenate([np.concatenate([z["raw"], z["hmm"]], axis=0) for z in zs], axis=2),
               "fold": np.concatenate([z["fold"] for z in zs])}
        return out
    out = {}
    for key in ["out"] + [f"in{k}" for k in range(5)]:
        raw = np.load(RUNS / f"decoder_{c}" / f"counts_{stream}.npz")[key]
        hmm = np.load(RUNS / f"decoder_{c}" / f"counts_{stream}_hmm.npz")[key]
        out[key] = np.concatenate([raw, hmm], axis=0)
    return out


def order_patients(c, tl):
    if c == "iridia":
        meta = pd.read_csv(META)
        first = pd.to_datetime(meta.groupby("patient_id")["record_date"].min())
        return np.argsort(first.reindex(tl.patients).to_numpy(), kind="stable"), "recording date"
    if c == "ltafdb":
        rec = tl.frame.groupby(tl.patient_code).source_record_id.first().reindex(range(len(tl.patients)))
        num = rec.str.extract(r"(\d+)")[0].astype(int).to_numpy()
        return np.argsort(num, kind="stable"), "record number"
    key = tl.frame.groupby(tl.patient_code).patient_id.first().reindex(range(len(tl.patients))).to_numpy()
    return np.argsort(key, kind="stable"), "patient index"


def main():
    rows = []
    for c in ["iridia", "ltafdb"]:
        f = RUNS / f"streams_{c}.parquet"
        if not f.exists():
            continue
        tl = al.build_timeline(pd.read_parquet(f, columns=["patient_id", "seq_id", "source_record_id", "start_sec",
                                                           "end_sec", "true_label", "true_fraction", "fold"]))
        order, how = order_patients(c, tl)
        pfold = (counts(c, "rr_hgb")["fold"] if c == "icentia"
                 else tl.frame.groupby(tl.patient_code).fold.first().reindex(range(len(tl.patients))).to_numpy())
        for name, spec in SHAPES.items():
            stream, shape, hmm = spec
            C = counts(c, stream); s = al.SHAPES.index(shape) + (al.NS if hmm else 0)
            for cut in CUTS:
                k = int(round(cut * len(order))); cal, tst = order[:k], order[k:]
                n_af = int((C["out"][s, 0, cal, 0] > 0).sum())
                # the classifier is fixed and cross-fitted, so every patient has an out-of-fold probability; only the
                # calibration population moves in time, which is what this analysis isolates
                cnt = C["out"][s]
                risk = (cnt[:, cal, 1] / np.maximum(cnt[:, cal, 0], 1))
                has = cnt[0, cal, 0] > 0
                r = risk[:, has].mean(1); n = int(has.sum())
                bound = (n * r + 1) / (n + 1)
                ok = np.flatnonzero((bound <= 0.10) & (al.LAMBDAS > 0))
                row = dict(cohort=c, order=how, rule=name, cut=cut, cal_patients=len(cal), n_af_cal=n,
                           test_patients=len(tst))
                if len(ok) == 0:
                    rows.append({**row, "status": "abstain"}); continue
                l = int(ok.max())
                d = al.patient_table(C["out"][s, l], tl, tst); af = d[d.n_ep > 0]
                rng = np.random.default_rng(20261207)
                mr, fa = af.miss_rate.to_numpy(), d.fa24.to_numpy(); mb, fb = [], []
                for _ in range(B):
                    i = rng.integers(0, len(mr), len(mr)); j = rng.integers(0, len(fa), len(fa))
                    mb.append(mr[i].mean()); fb.append(fa[j].mean())
                rows.append({**row, "status": "issued", "lam": float(al.LAMBDAS[l]), "miss": float(mr.mean()),
                             "miss_lo": float(np.percentile(mb, 2.5)), "miss_hi": float(np.percentile(mb, 97.5)),
                             "fa24": float(fa.mean()), "fa24_lo": float(np.percentile(fb, 2.5)),
                             "fa24_hi": float(np.percentile(fb, 97.5)), "n_af_test": int(len(mr))})
    d = pd.DataFrame(rows); d.to_csv(NP / "results/quasi_prospective.csv", index=False)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
