#!/usr/bin/env python3
"""Joint selection of decoder shape and threshold on the same calibration patients, with a high-probability
guarantee (Learn-then-Test: fixed-sequence Hoeffding-Bentkus tests at delta/|S| across shapes), evaluated exactly
like the transferred and split rules. Output: results/joint_selection.csv"""
import sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts"))
import alertlib as al  # noqa
RUNS = Path.home() / "af66_work/runs"; NP = Path.home() / "af66_work/npjdm"
ORDER = ["iridia", "ltafdb", "shdb", "cpsc", "afdb"]
STREAMS = ["ecgfounder", "rr_hgb"]


def all_counts(c, stream):
    out = {}
    for key in ["out"] + [f"in{k}" for k in range(5)]:
        raw = np.load(RUNS / f"decoder_{c}" / f"counts_{stream}.npz")[key]
        hmm = np.load(RUNS / f"decoder_{c}" / f"counts_{stream}_hmm.npz")[key]
        out[key] = np.concatenate([raw, hmm], axis=0)
    return out


def main():
    rows = []
    for c in ORDER:
        fr = pd.read_parquet(RUNS / f"streams_{c}.parquet", columns=["patient_id", "seq_id", "start_sec", "end_sec", "true_label", "fold", "true_fraction"])
        tl = al.build_timeline(fr)
        pfold = tl.frame.groupby(tl.patient_code).fold.first().reindex(range(len(tl.patients))).to_numpy()
        for st in STREAMS:
            C = all_counts(c, st)
            for k in range(5):
                cal = np.flatnonzero(pfold != k)
                info = al.select(C[f"in{k}"], tl, cal, rule="rc", alpha=0.10, delta=0.10, tail_weight=0.5, shapes=al.ACTIVE)
                row = dict(cohort=c, stream=st, fold=k, status=info["status"], shape=info["shape"], lam=info["lambda"])
                if info["status"] != "abstain":
                    test = np.flatnonzero(pfold == k)
                    d = al.patient_table(C["out"][info["s"], info["l"]], tl, test)
                    af = d[d.n_ep > 0]
                    row.update(miss=float(af.miss_rate.mean()), fa24=float(d.fa24.mean()), n_af=int(len(af)),
                               frac_gt10=float((d.fa24 > 10).mean()))
                rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(NP / "results/joint_selection.csv", index=False)
    g = d.groupby(["cohort", "stream"])
    print(d.to_string(index=False))
    print(g.agg(folds_ok=("status", lambda s: (s != "abstain").sum()), miss=("miss", "mean"), fa24=("fa24", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
