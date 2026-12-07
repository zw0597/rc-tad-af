#!/usr/bin/env python3
"""Reliability (calibration) of the cross-fitted held-out window probabilities (IJMI revision,
IJMEDI checklist item 19). Reliability curves (10 equal-width bins), Brier score and expected calibration
error (ECE, 10 equal-width bins) for each cohort and stream. Output: figs/figA_calibration.pdf,
runs/probe_calibration.csv."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_decoders import ROOT, load

plt.rcParams.update({"font.family": "STIX Two Text", "mathtext.fontset": "stix", "font.size": 7.5,
                     "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.5, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})
FIGS = ROOT.parent / "figs"
DS = {"iridia": "IRIDIA-AF", "ltafdb": "LTAFDB"}
ST = {"ecgfounder": ("ECGFounder", "#0072B2"), "rr_hgb": ("RR/HRV-HGB", "#D55E00")}
rows = []
fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.0))
for ax, ds in zip(axes, DS):
    frame, tl = load(ds)
    y = frame["true_label"].to_numpy()
    met = []
    keep = ((y == 0) | (y == 1)) & frame["include"].to_numpy(bool)
    for st, (lab, col) in ST.items():
        p = frame[f"{st}__out"].to_numpy(float)
        m = keep & np.isfinite(p)
        pp, yy = p[m], y[m].astype(float)
        brier = float(np.mean((pp - yy) ** 2))
        edges = np.linspace(0, 1, 11)
        b = np.clip(np.digitize(pp, edges[1:-1]), 0, 9)
        occ = [k for k in range(10) if (b == k).any()]
        mp = np.array([pp[b == k].mean() for k in occ])
        my = np.array([yy[b == k].mean() for k in occ])
        w = np.array([(b == k).mean() for k in occ])
        ece = float(np.sum(w * np.abs(mp - my)))
        rows.append({"dataset": ds, "stream": st, "windows": int(m.sum()), "brier": brier, "ece": ece})
        ax.plot(mp, my, marker="o", ms=3, lw=1.1, color=col, label=lab)
        met.append(f"{lab}: Brier {brier:.3f}, ECE {ece:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", lw=0.7, color="#888888")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted AF probability")
    ax.set_title(DS[ds] + "\n" + "\n".join(met), loc="left", fontsize=6.8, linespacing=1.3)
    ax.legend(frameon=False, loc="upper left", handlelength=1.4)
    ax.grid(alpha=0.25, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("Observed AF fraction")
fig.tight_layout()
fig.savefig(FIGS / "figA_calibration.pdf", bbox_inches="tight"); fig.savefig(FIGS / "figA_calibration.png", dpi=200, bbox_inches="tight")
pd.DataFrame(rows).to_csv(ROOT / "probe_calibration.csv", index=False)
print(pd.DataFrame(rows).to_string())
