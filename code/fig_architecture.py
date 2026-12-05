#!/usr/bin/env python3
"""Fig. 1 - architecture of RC-TAD (methods schematic).

(a) evidence layer: frozen ECGFounder Net1D (official configuration; output channels x length per stage)
    with GAP and logistic probe, and the RR/HRV branch, cross-fitted into test and tuning streams;
(b) decision layer: D_{s,lambda} = F_d o M_g o H_{lambda,Delta} o S_h, with a worked toy example computed
    with exactly these operator definitions;
(c) calibration: development-cohort shape selection and local conformal risk control.
Thumbnails in (a) are real IRIDIA-AF data (patient 019 around the first AF onset).
"""
from __future__ import annotations
import os

from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams.update({"font.family": "STIX Two Text", "mathtext.fontset": "stix", "font.size": 7.0,
                     "pdf.fonttype": 42, "axes.linewidth": 0.5})
INK, GREY, LIGHT, ACC, RED = "#1A1A1A", "#6B6B6B", "#EDEDED", "#1F4E79", "#A50F15"
OUT = Path(os.environ.get("AF66_WORK", ".")) / "figs"
RAW = Path(os.environ.get("AF66_DATA_ROOT", "./data_root")) / "data/raw/iridia-af/iridia-af-main/data/records"
REC = "record_019"

fig = plt.figure(figsize=(6.5, 4.75))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 73); ax.axis("off")


def box(x, y, w, h, ec=INK, fc="white", lw=0.6, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, ec=ec, fc=fc, lw=lw, ls=ls))


def arrow(p0, p1, color=INK, lw=0.7):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0))


def t(x, y, s, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    ax.text(x, y, s, **kw)


def panel(y, label):
    ax.plot([0.8, 99.2], [y, y], color=GREY, lw=0.4)
    ax.text(0.8, y - 0.6, label, fontsize=8.0, va="top", ha="left", fontweight="bold")


# ======================================================================= (a) evidence layer
panel(72.6, "(a)  Evidence layer: frozen representations, nested patient-disjoint cross-fitting")
# real ECG thumbnail (central 10 s of a 30-s AF window)
labs = pd.read_csv(RAW / REC / f"{REC}_ecg_labels.csv")
s0 = int(labs.start_qrs_index.iloc[0]) + 200 * 120
ecg = h5py.File(RAW / REC / f"{REC}_ecg_00.h5", "r")["ecg"][s0 + 2000:s0 + 4000, 0].astype(float)
ecg = (ecg - np.median(ecg)) / (np.percentile(ecg, 99.5) - np.percentile(ecg, 0.5))
axe = fig.add_axes([0.012, 0.825, 0.12, 0.072]); axe.plot(ecg, lw=0.35, color=INK); axe.axis("off")
t(7.2, 58.6, r"$x_{i,t}\in\mathbb{R}^{1\times 5000}$", fontsize=7.0)
t(7.2, 56.3, "10 s, 500 Hz, z-scored", fontsize=6.0, color=GREY)
arrow((13.6, 62.0), (15.6, 62.0))
# Net1D
box(15.6, 54.0, 46.4, 16.0, ec=GREY, ls=(0, (3, 2)), lw=0.5)
t(38.8, 68.6, r"ECGFounder Net1D $\phi$ (frozen, 30.7 M parameters)", fontsize=6.8)
stages = [("stem", 64, 2500, None), ("$S_1$", 64, 1250, 2), ("$S_2$", 160, 625, 2), ("$S_3$", 160, 313, 2),
          ("$S_4$", 400, 157, 3), ("$S_5$", 400, 79, 3), ("$S_6$", 1024, 40, 4), ("$S_7$", 1024, 20, 4)]
xs, W, G, yc = 17.0, 3.5, 1.6, 62.4
for i, (nm, ch, ln, nb) in enumerate(stages):
    h = 2.6 + 5.0 * (ch / 1024) ** 0.6
    box(xs, yc - h / 2, W, h, ec=INK, fc="white" if nb is None else LIGHT, lw=0.5)
    t(xs + W / 2, yc + h / 2 + 0.9, nm, fontsize=6.3)
    if nb:
        t(xs + W / 2, yc, f"{nb}", fontsize=6.0, color=GREY)
    t(xs + W / 2, yc - h / 2 - 1.7, f"{ch}×{ln}", fontsize=5.2, color=GREY)
    if i < len(stages) - 1:
        arrow((xs + W, yc), (xs + W + G, yc), lw=0.5)
    xs += W + G
t(38.8, 55.2, r"block: $1{\times}1$ conv $\rightarrow$ grouped conv ($k{=}16$) $\rightarrow$ $1{\times}1$ conv "
  r"$\rightarrow$ SE $\rightarrow$ $+$ skip; Swish", fontsize=6.0, color=GREY)
arrow((62.0, yc), (64.2, yc))
box(64.2, 58.4, 7.0, 8.0, fc=LIGHT, lw=0.5)
t(67.7, 63.6, "GAP", fontsize=6.4)
t(67.7, 60.6, r"$z_{i,t}\in\mathbb{R}^{1024}$", fontsize=6.0)
arrow((71.2, yc), (73.2, yc))
box(73.2, 57.6, 14.4, 9.6)
t(80.4, 64.6, "logistic probe", fontsize=6.6)
t(80.4, 61.2, r"$p_{i,t}=\sigma(w^{\top}\tilde z_{i,t}+b)$", fontsize=7.0)
t(80.4, 58.9, r"$\tilde z$: standardised, $\ell_2$, balanced", fontsize=5.6, color=GREY)
# RR branch with real tachogram
rr_file = RAW / REC / f"{REC}_rr_00.h5"
with h5py.File(rr_file, "r") as hf:
    rr = np.asarray(hf[list(hf.keys())[0]][:], float) / 1000.0
tb = np.cumsum(rr); onset = labs.start_qrs_index.iloc[0] / 200.0
m = (tb > onset - 300) & (tb < onset + 300)
axr = fig.add_axes([0.012, 0.672, 0.12, 0.062])
axr.scatter((tb[m] - onset) / 60, rr[m], s=0.6, color=INK, lw=0); axr.axvline(0, color=RED, lw=0.5, ls="--")
axr.set_xticks([]); axr.set_yticks([]); [sp.set_visible(False) for sp in axr.spines.values()]
t(1.0, 47.4, r"RR intervals $r_{i,t}$ (AF onset: dashed)", fontsize=5.8, color=GREY, ha="left")
arrow((13.6, 51.6), (64.2, 51.6), color=INK)
box(64.2, 48.4, 23.4, 6.4)
t(75.9, 52.8, r"18/20 RR/HRV statistics $\rightarrow$ HGB", fontsize=6.4)
t(75.9, 50.2, r"$p_{i,t}=f_{\rm HGB}(r_{i,t})$", fontsize=6.6)
# cross-fitted streams
box(89.4, 47.6, 9.8, 19.6, fc=LIGHT, lw=0.6)
t(94.3, 64.9, "streams", fontsize=6.6)
t(94.3, 61.6, r"$p^{\rm out}_{i,t}$", fontsize=7.4)
t(94.3, 59.4, r"probe $\notin$ fold $j$", fontsize=5.4, color=GREY)
t(94.3, 55.9, r"$p^{{\rm in},k}_{i,t}$", fontsize=7.4)
t(94.3, 53.7, r"probe $\notin\{j,k\}$", fontsize=5.4, color=GREY)
t(94.3, 49.6, r"$K{=}5$: 15 fits", fontsize=5.4, color=GREY)
arrow((87.6, yc), (89.4, yc)); arrow((87.6, 51.6), (89.4, 51.6))

# ======================================================================= (b) decision layer
panel(45.6, r"(b)  Decision layer: $D_{s,\lambda}=F_d\circ M_g\circ H_{\lambda,\Delta}\circ S_h$, "
            r"shape $s=(h,\Delta,g,d)$, threshold $\lambda$")
ops = [(r"$S_h$  smoothing", r"$q_t=P(\mathrm{AF}_t\mid p_{1:T})$", r"two-state HMM (or none)"),
       (r"$H_{\lambda,\Delta}$  hysteresis", r"keep runs of $\{q_t\geq\lambda\}$ reaching", r"$\min(\lambda+\Delta,0.995)$"),
       (r"$M_g$  gap merging", r"join runs separated", r"by $\leq g$ windows"),
       (r"$F_d$  minimum duration", r"drop runs shorter", r"than $d$ windows")]
bx0, bw, bg = 1.4, 19.4, 1.6
for i, (hd, l1, l2) in enumerate(ops):
    x = bx0 + i * (bw + bg)
    box(x, 34.6, bw, 8.6)
    t(x + bw / 2, 41.2, hd, fontsize=7.0)
    t(x + bw / 2, 38.4, l1, fontsize=6.1)
    t(x + bw / 2, 36.2, l2, fontsize=6.1)
    arrow((x + bw, 38.9), (x + bw + bg, 38.9))
xo = bx0 + 4 * (bw + bg)
box(xo, 34.6, 99.2 - xo, 8.6, fc=LIGHT)
t(xo + (99.2 - xo) / 2, 41.2, r"alerts $a_{i,t}(\lambda)$", fontsize=7.0)
t(xo + (99.2 - xo) / 2, 38.4, r"$L_i(\lambda)$, $B_i$, $T_i$", fontsize=6.4)
t(xo + (99.2 - xo) / 2, 36.2, "50% matching rules", fontsize=5.6, color=GREY)

# worked toy example (computed with the operator definitions above)
rng = np.random.default_rng(3)
q = np.clip(0.06 + 0.05 * rng.standard_normal(56), 0, 1)
q[6:8] = [0.62, 0.58]                     # brief spike below the onset level -> removed by H
q[17:31] = [0.75, 0.86, 0.93, 0.95, 0.62, 0.91, 0.94, 0.96, 0.92, 0.95, 0.66, 0.93, 0.90, 0.78]
q[21] = 0.40                              # one-window dropout inside the episode -> joined by M
q[38:40] = [0.72, 0.92]                   # short burst reaching onset
q[46] = 0.88                              # single window -> removed by F (d = 2)
lam, delta, g, d = 0.55, 0.30, 1, 2


def runs(mk):
    mk = np.r_[False, mk, False].astype(int); df = np.diff(mk)
    return list(zip(np.flatnonzero(df == 1), np.flatnonzero(df == -1)))


H = np.zeros(len(q), bool)
for a, b in runs(q >= lam):
    if q[a:b].max() >= min(lam + delta, 0.995):
        H[a:b] = True
M = H.copy(); r_ = runs(H)
for (a1, b1), (a2, b2) in zip(r_[:-1], r_[1:]):
    if a2 - b1 <= g:
        M[b1:a2] = True
F = np.zeros(len(q), bool)
for a, b in runs(M):
    if b - a >= d:
        F[a:b] = True
axq = fig.add_axes([0.10, 0.315, 0.60, 0.11])
axq.step(np.arange(len(q)), q, where="mid", color=INK, lw=0.6)
axq.axhline(lam, color=ACC, lw=0.6, ls="--"); axq.axhline(lam + delta, color=ACC, lw=0.6, ls=":")
axq.set_xlim(-0.5, len(q) - 0.5); axq.set_ylim(0, 1.05); axq.set_yticks([0, 1]); axq.set_xticks([])
axq.tick_params(labelsize=5.5, length=1.5)
for sp in ("top", "right"):
    axq.spines[sp].set_visible(False)
axq.text(len(q) + 0.3, lam, r"$\lambda$", fontsize=6.4, va="center", color=ACC)
axq.text(len(q) + 0.3, lam + delta, r"$\lambda{+}\Delta$", fontsize=6.4, va="center", color=ACC)
axq.set_ylabel(r"$q_t$", fontsize=6.6, labelpad=1)
rows = [(r"$H_{\lambda,\Delta}$", H, GREY), (r"$M_g$", M, GREY), (r"$F_d$", F, ACC)]
for k, (nm, mk, col) in enumerate(rows):
    axk = fig.add_axes([0.10, 0.287 - 0.028 * k, 0.60, 0.022])
    axk.fill_between(np.arange(len(q) + 1) - 0.5, 0, np.r_[mk, mk[-1]].astype(float), step="post", color=col, lw=0)
    axk.set_xlim(-0.5, len(q) - 0.5); axk.set_ylim(0, 1); axk.axis("off")
    axk.text(-1.2, 0.5, nm, fontsize=6.2, ha="right", va="center")
    axk.text(len(q) + 0.3, 0.5, f"{len(runs(mk))} alert{'s' if len(runs(mk)) != 1 else ''}", fontsize=5.8,
             va="center", color=GREY)
t(85.3, 28.0, "worked example", fontsize=6.4)
t(85.3, 25.6, rf"$\lambda={lam}$, $\Delta={delta}$, $g={g}$, $d={d}$", fontsize=6.0, color=GREY)
t(85.3, 22.0, "spike below the onset level,\none-window dropout and an\nisolated window are removed\nor joined; the episode survives",
  fontsize=5.6, color=GREY, linespacing=1.15)
t(50, 15.9, r"Proposition 1: $\lambda<\lambda'\Rightarrow\{t:a_{i,t}(\lambda')=1\}\subseteq\{t:a_{i,t}(\lambda)=1\}$, "
  r"hence $L_i(\lambda)$ is non-decreasing in $\lambda$", fontsize=6.6)

# ======================================================================= (c) calibration
panel(14.2, "(c)  Calibration")
box(1.4, 0.8, 45.6, 11.2)
t(24.2, 10.3, r"development cohort: shape selection", fontsize=6.8)
t(24.2, 7.3, r"$J(s)=\overline{B}+w\,\mathrm{CVaR}_{0.9}(B)+\overline{T}$,   $w=0.5$", fontsize=6.8)
t(24.2, 4.4, r"$s^\star=\arg\min_{s\in\mathcal{S}}J(D_{s,\hat\lambda(s)})$,   $|\mathcal{S}|=36$", fontsize=6.8)
t(24.2, 2.0, r"$s^\star$ transferred to the target site", fontsize=5.8, color=GREY)
box(49.0, 0.8, 50.2, 11.2)
t(74.1, 10.3, r"target site: conformal risk control on $n$ tuning patients", fontsize=6.8)
t(74.1, 7.3, r"$\Lambda_\alpha=\{\lambda:\ \frac{n}{n+1}\hat R_n(\lambda')+\frac{1}{n+1}\leq\alpha\ \ \forall\lambda'\leq\lambda\}$,"
  r"  $\hat\lambda=\arg\min_{\lambda\in\Lambda_\alpha}J$", fontsize=6.6)
t(74.1, 4.4, r"Theorem 1:  $\mathbb{E}\,[L_{n+1}(D_{s^\star,\hat\lambda})]\leq\alpha$", fontsize=7.0, color=ACC)
t(74.1, 2.0, r"exchangeable patients; abstain ($\hat\lambda=0$) if $\Lambda_\alpha\setminus\{0\}=\emptyset$",
  fontsize=5.8, color=GREY)
ax.plot([1.4, 0.45, 0.45], [6.4, 6.4, 38.9], color=GREY, lw=0.6)
arrow((0.45, 38.9), (1.4, 38.9), color=GREY, lw=0.6)
t(0.9, 30.0, r"$s^\star$", fontsize=6.6, ha="left", color=GREY)
arrow((97.0, 12.0), (97.0, 34.6), color=GREY, lw=0.6)
t(96.2, 13.1, r"$\hat\lambda$", fontsize=6.6, ha="right", color=GREY)

OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig0_architecture.pdf")
fig.savefig(OUT / "fig0_architecture.png", dpi=220)
print("toy alerts H/M/F:", len(runs(H)), len(runs(M)), len(runs(F)))
