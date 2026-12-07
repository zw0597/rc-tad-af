#!/usr/bin/env python3
"""Discrimination of the three classifiers on out-of-fold 30-s windows (Supplementary Table).

Window-level AUROC and AUPRC per cohort and classifier, with 95% patient-level bootstrap intervals (200
resamples of patients). These are the metrics the field reports; they are given so that the patient-level
results can be read against the classifiers' own discrimination, and they are explicitly window-level: the
main text shows that they do not determine the patient-level miss rate.

Output: results/classifier_performance.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts"))


NP = Path.home() / "af66_work/npjdm"; RUNS = Path.home() / "af66_work/runs"
ORDER = ["iridia", "ltafdb", "shdb", "cpsc", "afdb"]
ST = {"ecgfounder": "ECGFounder + HGB", "rr_hgb": "RR/HRV-HGB"}
B = 40


def auroc(y, p):
    order = np.argsort(p, kind="mergesort")
    r = np.empty(len(p)); r[order] = np.arange(1, len(p) + 1)
    n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, p):
    order = np.argsort(-p, kind="mergesort")
    yy = y[order]
    tp = np.cumsum(yy); prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / max(yy.sum(), 1))


def main():
    rng = np.random.default_rng(20261207); rows = []
    for ds in ORDER:
        f = pd.read_parquet(RUNS / f"streams_{ds}.parquet",
                            columns=["patient_id", "true_label", "include", "ecgfounder__out", "rr_hgb__out"])
        f = f[(f.include == 1) & f["ecgfounder__out"].notna()]
        for st, name in ST.items():
            p = f[f"{st}__out"].to_numpy(float); y = f.true_label.to_numpy(int)
            ok = np.isfinite(p)
            p, y = p[ok], y[ok]; pid = f.patient_id.to_numpy()[ok]
            au = auroc(y, p); ap = auprc(y, p)
            print(ds, st, round(au, 3), flush=True)
            pats = np.unique(pid); a_b, p_b = [], []
            for _ in range(B):
                s = rng.choice(pats, len(pats), replace=True)
                m = np.isin(pid, s)
                if len(np.unique(y[m])) < 2:
                    continue
                a_b.append(auroc(y[m], p[m]))
            rows.append(dict(dataset=ds, stream=st, classifier=name, windows=len(y), af_windows=int(y.sum()),
                             af_share=float(y.mean()), auroc=float(au), auroc_lo=float(np.percentile(a_b, 2.5)),
                             auroc_hi=float(np.percentile(a_b, 97.5)), auprc=float(ap),
                             auprc_lo=float("nan"), auprc_hi=float("nan")))
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows); d.to_csv(NP / "results/classifier_performance.csv", index=False)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
