#!/usr/bin/env python3
"""Graphical abstract (v2): data-driven summary of RC-TAD's contributions.

A  Problem: a real held-out IRIDIA-AF stream; a fixed 0.5 threshold fragments it
   into many false alerts, RC-TAD issues few alerts and still detects the episode.
B  Method: monotone decoder family -> conformal risk control of one threshold,
   with the real CRC calibration curve of that fold; shape transferred from the
   development cohort.
C  Burden: false alerts per 24 h (held-out, four settings) for fixed 0.5,
   fixed 0.5 + 60 s and RC-TAD.
D  Guarantee: mean true miss rate versus calibration size (population bootstrap)
   for RC-TAD and empirical tuning.
All values are read from the study outputs.
"""
from __future__ import annotations
import os

import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import counts_for, load

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 6.6, "axes.titlesize": 7.0, "axes.labelsize": 6.6,
                     "xtick.labelsize": 6.0, "ytick.labelsize": 6.0, "legend.fontsize": 6.0, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
RUNS = Path(os.environ.get("AF66_WORK", ".")) / "runs"
OUT = Path(os.environ.get("AF66_WORK", ".")) / "submission_eswa"
C_AF, C_FIX, C_60, C_RC, C_EMP, C_Q = "#B2182B", "#8C8C8C", "#E69F00", "#542788", "#CC79A7", "#E08214"
STREAM, PATIENT, SEQ, START, NWIN, ALPHA = "ecgfounder", "patient_019", "record_019_ecg_00", 2040, 600, 0.10

# ------------------------------------------------------------------ data
frame, tl = load("iridia")
log = pd.read_csv(RUNS / "decoder_iridia" / "selection_log.csv")
log = log[(log.stream == STREAM) & (log.rule == "RC-TAD")].set_index("fold")
hm = pd.read_parquet(RUNS / "streams_iridia_hmm.parquet", columns=["window_id", f"{STREAM}__out"])
q_all = frame[["window_id"]].merge(hm, on="window_id", how="left")[f"{STREAM}__out"].to_numpy(float)
p_all = frame[f"{STREAM}__out"].to_numpy(float)
g = frame[(frame.patient_id == PATIENT) & (frame.seq_id == SEQ)]
fold = int(g.fold.iloc[0]); shape = ast.literal_eval(log.loc[fold, "shape"])[1:]; lam = float(log.loc[fold, "lambda"])
ii = g.index.to_numpy()[START:START + NWIN]
hh = (np.r_[0, np.cumsum((g.end_sec - g.start_sec).to_numpy())[:-1]] / 3600)[START:START + NWIN]
p, q, ref = p_all[ii], q_all[ii], frame.loc[ii, "true_label"].to_numpy() == 1


def runs(m):
    m = np.r_[False, m, False].astype(int); d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


onset = min(lam + shape[0], 0.995)
hy = np.zeros(len(q), bool)
for a, b in runs(q >= lam):
    if q[a:b].max() >= onset:
        hy[a:b] = True
me = hy.copy(); r_ = runs(hy)
for (a1, b1), (a2, b2) in zip(r_[:-1], r_[1:]):
    if a2 - b1 <= shape[1]:
        me[b1:a2] = True
fin = np.zeros(len(q), bool)
for a, b in runs(me):
    if b - a >= shape[2]:
        fin[a:b] = True
fixed = p >= 0.5

counts = counts_for("iridia", STREAM, frame, tl)
pat_fold = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
tune = np.flatnonzero(pat_fold != fold)
c = counts[f"in{fold}"][al.NS + al.SHAPES.index(tuple(shape))][:, tune, :]
has = c[0, :, 0] > 0
risk = np.array([np.mean(c[l, has, 1] / c[l, has, 0]) for l in range(len(al.LAMBDAS))])
n = int(has.sum()); bound = (n * risk + 1) / (n + 1); L = al.LAMBDAS

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(7.6, 3.15))
fig.text(0.008, 0.975, "RC-TAD: conformal risk-controlled alerting that bounds missed AF episodes",
         fontsize=8.8, fontweight="bold", va="top")
fig.text(0.008, 0.905, "Any AF probability stream  →  episode alerts with a finite-sample bound on the expected "
         "per-patient miss rate and 11–60× fewer false alerts than a fixed 0.5 threshold", fontsize=6.8, va="top", color="#333333")
gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.55, 1.05, 0.95], left=0.085, right=0.99, top=0.74, bottom=0.17,
                      wspace=0.36)

def title(ax, s):
    ax.set_title(s, loc="left", fontweight="bold", fontsize=7.0, pad=4)

# A ---------------------------------------------------------------- problem
gA = gs[0].subgridspec(4, 1, height_ratios=[2.0, 0.42, 0.42, 0.42], hspace=0.08)
ax = fig.add_subplot(gA[0])
ax.plot(hh, p, lw=0.4, color=C_FIX)
ax.plot(hh, q, lw=0.9, color=C_Q)
ax.axhline(lam, color=C_RC, lw=0.6, ls="--")
ax.text(hh[0] + 1.62, 0.62, "probe $p_t$", color=C_FIX, fontsize=6.0)
ax.text(hh[0] + 1.62, 0.45, "smoothed $q_t$", color=C_Q, fontsize=6.0)
ax.text(hh[0] + 0.05, lam - 0.13, "$\\hat\\lambda$", color=C_RC, fontsize=6.2)
ax.set_xlim(hh[0], hh[-1]); ax.set_ylim(-0.03, 1.05); ax.set_yticks([0, 1]); ax.tick_params(labelbottom=False)
title(ax, "A  Problem: fragmented alerts")
ax.set_ylabel("p(AF)", labelpad=0)
for k, (name, m, col) in enumerate([("reference", ref, C_AF), ("fixed 0.5", fixed, C_FIX), ("RC-TAD", fin, C_RC)]):
    a2 = fig.add_subplot(gA[k + 1], sharex=ax)
    a2.fill_between(hh, 0, m.astype(float), step="post", color=col, lw=0)
    a2.set_yticks([]); a2.set_ylim(0, 1)
    for sp in ("left", "top", "right"):
        a2.spines[sp].set_visible(False)
    a2.spines["bottom"].set_linewidth(0.3)
    nr = len(runs(m))
    a2.text(-0.02, 0.5, name, transform=a2.transAxes, ha="right", va="center", fontsize=5.9)
    a2.text(0.01, 0.5, f"{nr} {'episode' if k == 0 else ('alerts' if nr != 1 else 'alert')}",
            transform=a2.transAxes, va="center", fontsize=5.8)
    if k < 2:
        a2.tick_params(labelbottom=False, length=0)
    else:
        a2.set_xlabel("time (h), held-out patient", labelpad=0.5)

# B ---------------------------------------------------------------- method
axB = fig.add_subplot(gs[1]); axB.set_xlim(0, 1); axB.set_ylim(0, 1); axB.axis("off")
title(axB, "B  Method: monotone decoder + CRC")
steps = ["HMM\nsmooth", "hysteresis\nλ, λ+Δ", "merge\n≤ g", "duration\n≥ d"]
for i, st in enumerate(steps):
    x = 0.0 + i * 0.25
    axB.add_patch(plt.Rectangle((x, 0.81), 0.215, 0.17, fc="white", ec="#333333", lw=0.6))
    axB.text(x + 0.1075, 0.895, st, ha="center", va="center", fontsize=5.5)
    if i < 3:
        axB.add_patch(FancyArrowPatch((x + 0.217, 0.895), (x + 0.248, 0.895), arrowstyle="-|>", mutation_scale=5,
                                      lw=0.6, color="#444444"))
axB.text(0.0, 0.745, "Prop. 1  miss loss $L_i(\\lambda)$ is monotone in λ", fontsize=6.0, va="top")
axB.text(0.0, 0.655, "Thm 1  $\\frac{n\\hat R_n(\\hat\\lambda)+1}{n+1}\\leq\\alpha\\ \\Rightarrow\\ "
         "\\mathbb{E}[L_{\\rm new}]\\leq\\alpha$", fontsize=6.2, va="top")
axB.text(0.0, 0.515, "shape from a development cohort; λ local", fontsize=6.0, va="top", color="#333333")
axC = axB.inset_axes([0.13, 0.0, 0.86, 0.37])
axC.axvspan(L[1], L[np.flatnonzero(bound <= ALPHA)].max(), color="#000000", alpha=0.06, lw=0)
axC.plot(L[1:], risk[1:], color="#333333", lw=0.9)
axC.plot(L[1:], bound[1:], color=C_RC, lw=0.9, ls="--")
axC.axhline(ALPHA, color=C_AF, lw=0.7, ls=":")
axC.axvline(lam, color=C_Q, lw=0.8)
axC.text(0.03, 0.040, "tuning $\\hat R_n$", fontsize=5.7, color="#333333")
axC.text(0.03, 0.078, "CRC bound", fontsize=5.7, color=C_RC)
axC.text(0.03, ALPHA + 0.007, "α = 0.1", fontsize=5.7, color=C_AF)
axC.text(lam - 0.02, 0.128, f"$\\hat\\lambda$ = {lam:g}", ha="right", fontsize=5.8, color=C_Q)
axC.set_xlim(0, 1); axC.set_ylim(0, 0.16); axC.set_yticks([0, 0.1]); axC.set_xticks([0, 0.5, 1])
axC.set_xlabel("threshold λ", labelpad=0); axC.set_ylabel("miss rate", labelpad=1)

# C ---------------------------------------------------------------- burden
axD = fig.add_subplot(gs[2])
vals = {"Fixed 0.5": [], "Fixed 0.5 + 60 s": [], "RC-TAD": []}
for ds in ("iridia", "ltafdb"):
    sm = pd.read_csv(RUNS / f"decoder_{ds}" / "summary.csv")
    for st in ("ecgfounder", "rr_hgb"):
        r = sm[sm.stream == st].set_index("rule")
        for k in vals:
            vals[k].append(r.loc[k, "fa24_mean"])
x = np.array([0, 1, 2.4, 3.4]); w = 0.27
for j, (k, col) in enumerate(zip(vals, (C_FIX, C_60, C_RC))):
    axD.bar(x + (j - 1) * w, vals[k], w, color=col, label=k)
for i in range(4):
    red = 100 * (1 - vals["RC-TAD"][i] / vals["Fixed 0.5"][i])
    axD.text(x[i], 2200 if i % 2 == 0 else 700, f"−{red:.0f}%", ha="center", fontsize=5.8, color=C_RC,
             fontweight="bold")
axD.set_yscale("log"); axD.set_xticks(x); axD.set_xticklabels(["FM", "RR", "FM", "RR"], fontsize=6.0)
axD.text(0.5, -0.20, "IRIDIA-AF", transform=axD.get_xaxis_transform(), ha="center", fontsize=6.0)
axD.text(2.9, -0.20, "LTAFDB", transform=axD.get_xaxis_transform(), ha="center", fontsize=6.0)
axD.set_ylabel("false alerts per 24 h", labelpad=1)
title(axD, "C  Result: alert load")
axD.legend(loc="upper right", frameon=False, fontsize=5.6, handlelength=0.9, bbox_to_anchor=(1.02, 0.80))
axD.set_ylim(0.1, 6000); axD.set_yticks([0.1, 1, 10, 100])

# D ---------------------------------------------------------------- guarantee
axE = fig.add_subplot(gs[3])
v = pd.read_csv(RUNS / "decoder_ltafdb" / "validity_pop_ecgfounder.csv")
for rule, col, lab, mk in (("Empirical constraint", C_EMP, "empirical tuning", "D"), ("RC-TAD", C_RC, "RC-TAD", "o")):
    m = v[v.rule == rule].groupby("n_cal")["true_risk"].mean()
    axE.plot(m.index, m.values, marker=mk, ms=2.6, lw=1.0, color=col)
    axE.text(m.index[-1], m.values[-1] + (0.017 if rule != "RC-TAD" else -0.016), lab, ha="right", fontsize=5.9,
             color=col)
axE.axhline(ALPHA, color=C_AF, lw=0.7, ls=":")
axE.text(80, ALPHA - 0.011, "target α", ha="right", fontsize=5.8, color=C_AF)
axE.set_ylim(0, 0.13); axE.set_yticks([0, 0.05, 0.1]); axE.set_xticks([10, 40, 80])
axE.set_xlabel("calibration patients n", labelpad=0.5); axE.set_ylabel("expected true miss rate", labelpad=1)
title(axE, "D  Result: guarantee")
axE.text(0.97, 0.04, "population bootstrap\nLTAFDB, ECGFounder", transform=axE.transAxes, ha="right", fontsize=5.5,
         color="#555555")

fig.savefig(OUT / "Graphical_Abstract.pdf")
fig.savefig(OUT / "Graphical_Abstract.png", dpi=300)
fig.savefig(OUT / "Graphical_Abstract.tif", dpi=300)
print("ok", [len(runs(m)) for m in (ref, fixed, fin)], lam, n)
