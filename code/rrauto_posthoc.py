#!/usr/bin/env python3
"""Post hoc: smallest admissible risk level per fold for the transferred shape on the LTAFDB automatic-QRS
RR stream (run with AF66_TAG=rrauto)."""
import ast

import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import ROOT, counts_for, load

frame, tl = load("ltafdb")
c = counts_for("ltafdb", "rr_auto", frame, tl)
lg = pd.read_csv(ROOT / "decoder_ltafdb_rrauto" / "selection_log.csv")
lg = lg[(lg.rule == "RC-TAD") & (lg.stream == "rr_auto")]
shp = ast.literal_eval(lg["shape"].iloc[0])
s = (al.NS if shp[0] == "HMM" else 0) + al.SHAPES.index(tuple(shp[1:] if shp[0] == "HMM" else shp))
pf = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
af = np.bincount(tl.ep_patient, minlength=len(tl.patients)) > 0
rows = []
for k in range(5):
    tune = np.flatnonzero((pf != k) & af); n = len(tune)
    risk = (c[f"in{k}"][s][:, tune, 1] / np.maximum(c[f"in{k}"][s][:, tune, 0], 1)).mean(-1)
    rows.append({"fold": k, "shape": str(shp), "n_af_tuning": n, "min_tuning_risk": float(risk[1:].min()),
                 "min_admissible_alpha": float(((n * risk + 1) / (n + 1))[1:].min())})
out = pd.DataFrame(rows); out.to_csv(ROOT / "decoder_ltafdb_rrauto" / "posthoc_min_alpha.csv", index=False)
print(out.round(3).to_string(index=False))
