#!/usr/bin/env python3
"""Fig. 1 (v2): data-driven overview of RC-TAD with model architecture.

(a) Representation stage: real IRIDIA-AF window, frozen ECGFounder Net1D backbone
    with tensor shapes, logistic probe, and RR/HRV branch with a real RR tachogram.
(b) Nested patient-disjoint cross-fitting matrix.
(c) Decoder stages on a real held-out stream.
(d) Conformal risk control of lambda on the real tuning patients of that fold.
(e) Development-cohort shape selection (LTAFDB -> IRIDIA-AF, ECGFounder).
All numbers are computed from the study outputs.
"""
from __future__ import annotations
import os

from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import counts_for, load

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7.2, "axes.labelsize": 6.8,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
RAW = Path(os.environ.get("AF66_DATA_ROOT", "./data_root")) / "data/raw/iridia-af/iridia-af-main/data/records"
RUNS = Path(os.environ.get("AF66_WORK", ".")) / "runs"
OUT = Path(os.environ.get("AF66_WORK", ".")) / "figs"
C_AF, C_FM, C_RR, C_DEC, C_RC, C_GR = "#B2182B", "#2166AC", "#1B7837", "#E08214", "#542788", "#8C8C8C"
STREAM = "ecgfounder"
PATIENT, SEQ, START, NWIN = "patient_019", "record_019_ecg_00", 2040, 600   # 5-h held-out segment
ALPHA = 0.10

log = pd.read_csv(RUNS / "decoder_iridia" / "selection_log.csv")
log = log[(log.stream == STREAM) & (log.rule == "RC-TAD")].set_index("fold")

fig = plt.figure(figsize=(6.5, 7.3))
outer = fig.add_gridspec(3, 1, height_ratios=[0.72, 1.25, 1.0], hspace=0.46, left=0.075, right=0.975, top=0.988,
                         bottom=0.055)


def label(ax, s, x=-0.06, y=1.0):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top", ha="left")


def arrow(ax, xy0, xy1, color="#444444", lw=0.8, ms=7):
    ax.add_patch(FancyArrowPatch(xy0, xy1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0))


# ================================================================== (a)
frame, tl = load("iridia")
rowA = outer[0].subgridspec(2, 3, width_ratios=[1.0, 1.0, 1.55], height_ratios=[0.30, 1.0], wspace=0.42, hspace=0.02)
axT = fig.add_subplot(rowA[0, :]); axT.axis("off")
axT.text(-0.045, 1.0, "(a)", fontsize=8.5, fontweight="bold", va="top", ha="left", transform=axT.transAxes)
axT.text(0.0, 1.0, "Input signals and the resulting cross-fitted probability streams (IRIDIA-AF, patient 019)",
         fontsize=7.4, va="top", ha="left", transform=axT.transAxes)
rec = PATIENT.replace("patient", "record")
ecg = h5py.File(RAW / rec / f"{rec}_ecg_00.h5", "r")["ecg"]
labs = pd.read_csv(RAW / rec / f"{rec}_ecg_labels.csv")
on_s = int(labs.start_qrs_index.iloc[0])
s0 = on_s + 200 * 120   # 2 min after the first AF onset
x = ecg[s0:s0 + 6000, 0]
x = (x - np.median(x)) / (np.percentile(x, 99.5) - np.percentile(x, 0.5) + 1e-9)
ax1 = fig.add_subplot(rowA[1, 0])
ax1.plot(np.arange(6000) / 200, x, lw=0.3, color="#222222")
ax1.axvspan(10, 20, color=C_FM, alpha=0.13, lw=0)
ax1.set_xlim(0, 30); ax1.set_yticks([]); ax1.set_xticks([0, 10, 20, 30]); ax1.spines["left"].set_visible(False)
ax1.set_xlabel("time (s)", labelpad=1)
ax1.set_title("30-s AF window (shaded: ECGFounder input)", fontsize=6.4, loc="left", pad=2)
rr = h5py.File(RAW / rec / f"{rec}_rr_00.h5", "r")["rr"][:] / 1000.0
rrl = pd.read_csv(RAW / rec / f"{rec}_rr_labels.csv")
on = int(rrl.start_rr_index.iloc[0])
seg = rr[on - 500:on + 500]
tt = np.cumsum(seg) / 60.0; tt -= tt[499]
ax2 = fig.add_subplot(rowA[1, 1])
ax2.plot(tt, seg, ".", ms=0.9, color=C_RR)
ax2.axvline(0, color=C_AF, lw=0.7, ls="--")
ax2.set_xlabel("minutes from AF onset", labelpad=1); ax2.set_ylabel("RR interval (s)", labelpad=1)
ax2.set_title("RR intervals (database beat annotations)", fontsize=6.4, loc="left", pad=2)
g = frame[frame.seq_id == SEQ]
mins = ((g.start_sec.to_numpy() + 15.0) - on_s / 200.0) / 60.0
keep = (mins > -30) & (mins < 30)
ax3 = fig.add_subplot(rowA[1, 2])
yl = g["true_label"].to_numpy()[keep]
ax3.fill_between(mins[keep], -0.06, -0.01, where=yl == 1, step="mid", color=C_AF, lw=0, label="reference AF")
ax3.step(mins[keep], g["ecgfounder__out"].to_numpy()[keep], where="mid", lw=0.7, color=C_FM, label="ECGFounder")
ax3.step(mins[keep], g["rr_hgb__out"].to_numpy()[keep], where="mid", lw=0.7, color=C_RR, label="RR/HRV")
ax3.axhline(0.5, color="#999999", lw=0.5, ls=":")
ax3.set_xlim(-30, 30); ax3.set_ylim(-0.08, 1.05)
ax3.set_xlabel("minutes from AF onset", labelpad=1); ax3.set_ylabel(r"$p^{\rm out}_{t}$", labelpad=1)
ax3.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=5.8, handlelength=1.4,
           borderaxespad=0.1, columnspacing=1.0)

# ================================================================== row 2: (b) + (c)
row2 = outer[1].subgridspec(1, 2, width_ratios=[0.36, 1.0], wspace=0.42)
axB = fig.add_subplot(row2[0]); label(axB, "b", x=-0.30, y=1.08)
K = 5
M = np.eye(K)
axB.imshow(M, cmap=matplotlib.colors.ListedColormap(["#F0F0F0", "#9E9E9E"]), vmin=0, vmax=1)
for j in range(K):
    for k in range(K):
        txt = "out" if j == k else "in"
        axB.text(k, j, txt, ha="center", va="center", fontsize=5.8, style="italic")
axB.set_xticks(range(K)); axB.set_yticks(range(K)); axB.tick_params(length=0, pad=1)
axB.set_xlabel("outer test fold $k$"); axB.set_ylabel("fold $j$ of the window")
axB.set_title("Nested cross-fitting", fontsize=7.2, fontweight="bold", pad=3)
for s in axB.spines.values():
    s.set_visible(False)
axB.text(0.5, -0.25, "out: test probability, probe on folds ≠ j\n"
         "in: tuning probability for fold k,\n      probe on folds ∉ {j, k}\n15 probes per stream",
         transform=axB.transAxes, ha="center", va="top", fontsize=5.4)

hm = pd.read_parquet(RUNS / "streams_iridia_hmm.parquet", columns=["window_id", f"{STREAM}__out"])
q_all = frame[["window_id"]].merge(hm, on="window_id", how="left")[f"{STREAM}__out"].to_numpy(float)
p_all = frame[f"{STREAM}__out"].to_numpy(float)
g = frame[(frame.patient_id == PATIENT) & (frame.seq_id == SEQ)]
fold = int(g.fold.iloc[0])
shape = eval(log.loc[fold, "shape"])[1:]
lam = float(log.loc[fold, "lambda"])
ii = g.index.to_numpy()[START:START + NWIN]
hh = (np.r_[0, np.cumsum((g.end_sec - g.start_sec).to_numpy())[:-1]] / 3600)[START:START + NWIN]
p, q = p_all[ii], q_all[ii]
ref = frame.loc[ii, "true_label"].to_numpy() == 1


def runs(m):
    m = np.r_[False, m, False].astype(int); d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


onset_level = min(lam + shape[0], 0.995)
thr = q >= lam
hyst = np.zeros(len(q), bool)
for a, b in runs(thr):
    if q[a:b].max() >= onset_level:
        hyst[a:b] = True
merged = hyst.copy(); r_ = runs(hyst)
for (a1, b1), (a2, b2) in zip(r_[:-1], r_[1:]):
    if a2 - b1 <= shape[1]:
        merged[b1:a2] = True
final = np.zeros(len(q), bool)
for a, b in runs(merged):
    if b - a >= shape[2]:
        final[a:b] = True
fixed = p >= 0.5

gsC = row2[1].subgridspec(7, 1, height_ratios=[2.6, 0.36, 0.36, 0.36, 0.36, 0.36, 0.36], hspace=0.10)
axC = fig.add_subplot(gsC[0]); label(axC, "c", x=-0.12, y=1.30)
axC.plot(hh, p, lw=0.45, color=C_GR, label="probe output $p_t$")
axC.plot(hh, q, lw=1.0, color=C_DEC, label="HMM posterior $q_t$")
axC.axhline(lam, color=C_RC, lw=0.8, ls="--", label=f"offset $\\hat\\lambda$ = {lam:g}")
axC.axhline(onset_level, color=C_RC, lw=0.8, ls=":", label=f"onset min($\\hat\\lambda$+Δ, 0.995)")
axC.set_ylabel("AF probability"); axC.set_ylim(-0.03, 1.05); axC.set_xlim(hh[0], hh[-1])
axC.tick_params(labelbottom=False)
axC.legend(loc="lower left", frameon=False, ncol=2, bbox_to_anchor=(0.0, 1.0), columnspacing=1.0, handlelength=1.6,
           borderaxespad=0.2, fontsize=5.8)
axC.set_title(f"Held-out stream, {PATIENT.replace('_', ' ')} (fold {fold}); "
              f"$s^\\ast$ = (HMM, {shape[0]}, {shape[1]}, {shape[2]})", loc="left", fontsize=7, pad=24)
rows = [("reference AF", ref, C_AF), ("fixed 0.5 on $p_t$", fixed, C_GR), ("$q_t\\geq\\hat\\lambda$", thr, "#FDB863"),
        ("hysteresis", hyst, C_DEC), (f"+ merge (g = {shape[1]})", merged, C_DEC),
        (f"+ duration (d = {shape[2]})", final, C_RC)]
for k, (name, m, col) in enumerate(rows):
    ax = fig.add_subplot(gsC[k + 1], sharex=axC)
    ax.fill_between(hh, 0, m.astype(float), step="post", color=col, lw=0)
    ax.set_yticks([]); ax.set_ylim(0, 1)
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.3)
    ax.text(-0.008, 0.5, name, transform=ax.transAxes, ha="right", va="center", fontsize=5.7)
    n_al = len(runs(m))
    lab_ = f"{n_al} episode" if k == 0 else f"{n_al} alert{'s' if n_al != 1 else ''}"
    ax.text(0.006, 0.5, lab_, transform=ax.transAxes, ha="left", va="center", fontsize=5.5, color="#333333")
    if k < len(rows) - 1:
        ax.tick_params(labelbottom=False, length=0)
    else:
        ax.set_xlabel("time in recording (h)", labelpad=1)

# ================================================================== row 3: (d) + (e)
row3 = outer[2].subgridspec(1, 2, width_ratios=[1.0, 0.78], wspace=0.42)
axD = fig.add_subplot(row3[0]); label(axD, "d", x=-0.13, y=1.10)
counts = counts_for("iridia", STREAM, frame, tl)
pat_fold = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
tune = np.flatnonzero(pat_fold != fold)
s_idx = al.NS + al.SHAPES.index(tuple(shape))
c = counts[f"in{fold}"][s_idx][:, tune, :]
has = c[0, :, 0] > 0
risk = np.array([np.mean(c[l, has, 1] / c[l, has, 0]) for l in range(len(al.LAMBDAS))])
n = int(has.sum())
bound = (n * risk + 1) / (n + 1)
hours = tl.obs_sec[tune] / 3600
fa = 24 * c[..., 3] / hours; fph = 24 * (c[..., 5] / 3600) / hours
J = np.array([al.objective(fa[l], 0.5, fph[l]) for l in range(len(al.LAMBDAS))])
L = al.LAMBDAS
adm = np.zeros(len(L), bool)
for l in range(len(L)):
    if bound[l] <= ALPHA:
        adm[l] = True
    else:
        break
adm[0] = False
lhat = L[np.flatnonzero(adm)][np.argmin(J[adm])]
assert abs(lhat - lam) < 1e-9, (lhat, lam)
lmax = L[np.flatnonzero(adm)].max()
axD.axvspan(L[1], lmax, color="#000000", alpha=0.06, lw=0)
axD.plot(L[1:], risk[1:], color="#333333", lw=1.0, label="tuning miss rate $\\hat R_n(\\lambda)$")
axD.plot(L[1:], bound[1:], color=C_RC, lw=1.0, ls="--", label="CRC bound $(n\\hat R_n+1)/(n+1)$")
axD.axhline(ALPHA, color=C_AF, lw=0.8, ls=":")
axD.text(0.01, ALPHA + 0.003, "α = 0.10", color=C_AF, fontsize=5.8, va="bottom")
axD.text(0.42, 0.012, f"admissible set $\\Lambda_\\alpha$ (n = {n} tuning patients)", fontsize=5.6, color=C_RC,
         ha="center")
axD.set_xlim(0, 1.0); axD.set_ylim(0, 0.2)
axD.set_xlabel("threshold λ"); axD.set_ylabel("per-patient miss rate")
axD2 = axD.twinx()
axD2.plot(L[1:], J[1:], color=C_DEC, lw=1.0, label="alert-load objective $J(\\lambda)$")
axD2.set_ylabel("$J$ (false-alert equivalents / 24 h)", color=C_DEC)
axD2.tick_params(axis="y", colors=C_DEC); axD2.spines["right"].set_visible(True); axD2.spines["right"].set_color(C_DEC)
jl = J[np.flatnonzero(L == lhat)[0]]
axD2.plot([lhat], [jl], "o", ms=3.5, color=C_DEC)
axD2.annotate(f"$\\hat\\lambda$ = {lhat:g}", (lhat, jl), xytext=(-34, 12), textcoords="offset points", fontsize=6,
              color=C_DEC, arrowprops=dict(arrowstyle="-", lw=0.5, color=C_DEC))
axD2.set_ylim(0, J[1:].max() * 2.1)
h1, l1 = axD.get_legend_handles_labels(); h2, l2 = axD2.get_legend_handles_labels()
axD.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False)
axD.set_title(f"Local conformal risk control of λ (IRIDIA-AF, outer fold {fold})", loc="left", fontsize=7)

axE = fig.add_subplot(row3[1]); label(axE, "e", x=-0.36, y=1.10)
dev_frame, dev_tl = load("ltafdb")
dev = counts_for("ltafdb", STREAM, dev_frame, dev_tl, role="dev")["out"]
allp = np.arange(len(dev_tl.patients))
rowsE = [(d_, g_) for d_ in al.DELTAS for g_ in al.GAPS]
colsE = [(h_, d_) for h_ in ("none", "HMM") for d_ in (1, 2)]
H = np.full((len(rowsE), len(colsE)), np.nan)
for r, (dl, gp) in enumerate(rowsE):
    for cidx, (hm_, du) in enumerate(colsE):
        si = al.SHAPES.index((dl, gp, du)) + (al.NS if hm_ == "HMM" else 0)
        info = al.select(dev, dev_tl, allp, rule="crc", alpha=ALPHA, tail_weight=0.5, shapes=[si])
        H[r, cidx] = info["tune_obj"] if info["status"] == "certified" else np.nan
axE.imshow(np.log10(H), cmap="YlOrBr", aspect="auto", vmin=np.log10(np.nanmin(H)) - 0.1)
best = np.unravel_index(np.nanargmin(H), H.shape)
for r in range(H.shape[0]):
    for cidx in range(H.shape[1]):
        v = H[r, cidx]
        axE.text(cidx, r, "–" if np.isnan(v) else f"{v:.1f}", ha="center", va="center", fontsize=5.4,
                 color="white" if v > 20 else "black", fontweight="bold" if (r, cidx) == best else "normal")
axE.add_patch(Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1, fill=False, ec=C_RC, lw=1.5))
axE.set_xticks(range(len(colsE))); axE.set_xticklabels([f"{h_}\nd = {d_}" for h_, d_ in colsE], fontsize=5.6)
axE.set_yticks(range(len(rowsE))); axE.set_yticklabels([f"Δ = {d_}, g = {g_}" for d_, g_ in rowsE], fontsize=5.5)
axE.tick_params(length=0, pad=1)
for s in axE.spines.values():
    s.set_visible(False)
axE.set_title("Shape selection on the development cohort\n(LTAFDB, ECGFounder): $J$ at CRC-calibrated λ",
              loc="left", fontsize=7)

fig.savefig(OUT / "fig1_framework.pdf")
fig.savefig(OUT / "fig1_framework.png", dpi=220)
print("fold", fold, "shape", shape, "lam", lam, "n", n, "dev best", rowsE[best[0]], colsE[best[1]],
      "alerts fixed/thr/hyst/merge/final", [len(runs(m)) for m in (fixed, thr, hyst, merged, final)],
      "hours", hh[0], hh[-1])
