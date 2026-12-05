#!/usr/bin/env python3
"""Post hoc (not pre-specified) diagnostics of the locked Icentia11k result: smallest certifiable alpha per
fold for the transferred shape, and the out-of-fold miss-rate / false-alert trade-off across thresholds."""
import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import ROOT, counts_for, load

frame, tl = load("icentia")
c = counts_for("icentia", "ecgfounder", frame, tl)
s = al.NS + al.SHAPES.index((0.2, 1, 1))
pf = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
af = np.bincount(tl.ep_patient, minlength=len(tl.patients)) > 0
hours = tl.obs_sec / 3600
rows = []
for k in range(5):
    tune = np.flatnonzero((pf != k) & af); n = len(tune)
    cc = c[f"in{k}"][s][:, tune, :]
    risk = (cc[..., 1] / np.maximum(cc[..., 0], 1)).mean(-1)
    rows.append({"fold": k, "n_af_tuning": n, "min_certifiable_alpha": float(((n * risk + 1) / (n + 1))[1:].min()),
                 "min_tuning_risk": float(risk[1:].min())})
pd.DataFrame(rows).to_csv(ROOT / "decoder_icentia" / "posthoc_min_alpha.csv", index=False)
co = c["out"][s]
curve = []
for l, lam in enumerate(al.LAMBDAS[1:], start=1):
    curve.append({"lambda": float(lam), "miss_rate": float((co[l][af, 1] / np.maximum(co[l][af, 0], 1)).mean()),
                  "fa24_nonaf": float((24 * co[l][~af, 3] / hours[~af]).mean()),
                  "fa_min24_nonaf": float((24 * 60 * (co[l][~af, 5] / 3600) / hours[~af]).mean())})
pd.DataFrame(curve).to_csv(ROOT / "decoder_icentia" / "posthoc_tradeoff.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
cv = pd.DataFrame(curve); print(cv.miss_rate.min(), cv.fa24_nonaf.min(), cv.fa24_nonaf.max())
