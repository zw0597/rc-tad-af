#!/usr/bin/env python3
"""npj Digital Medicine figures, v2 (vector PDF + 600-dpi PNG), drawn from the analysis outputs.

Colour system (dataviz validator, light mode, all-pairs: PASS for the three hues; neutral ink is a role, not a series):
  rules:        transferred shape #2a78d6 (circle), local shape #1baf7a (triangle), threshold only #eb6834 (square),
                uncalibrated HMM-Viterbi #52514e (diamond)
  classifiers:  ECGFounder #2a78d6 (circle), RR-interval #eb6834 (square), 1-D CNN #1baf7a (triangle)
Every series also carries its own marker or a direct label (green fails 3:1 contrast on its own).
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

NP = Path.home() / "af66_work/npjdm"; RUNS = Path.home() / "af66_work/runs"; FIG = NP / "figs_v2"
sys.path.insert(0, str(Path.home() / "af66_work/scripts")); sys.path.insert(0, str(NP / "audit"))
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, GREEN, NEUT = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
RULE = {"RC-TAD": (BLUE, "o", "Transferred shape"), "RC-TAD (local shape)": (GREEN, "^", "Local shape"),
        "CRC + 60 s": (ORANGE, "s", "Threshold only (60 s)"), "HMM-Viterbi": (NEUT, "D", "HMM-Viterbi (uncalibrated)")}
CLF = {"ecgfounder": (BLUE, "o", "ECGFounder"), "rr_hgb": (ORANGE, "s", "RR-interval"), "cnn": (GREEN, "^", "1-D CNN")}
ORDER = ["iridia", "ltafdb", "shdb", "cpsc", "afdb"]
NAME = {"iridia": "IRIDIA-AF", "ltafdb": "LTAFDB", "shdb": "SHDB-AF", "cpsc": "CPSC-2021", "afdb": "AFDB", "icentia": "Icentia11k"}
DEV = {"iridia": "ltafdb", "ltafdb": "iridia", "shdb": "iridia", "cpsc": "iridia", "afdb": "iridia"}
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
                     "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 600, "legend.frameon": False, "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                     "axes.titlesize": 7, "axes.titleweight": "normal", "legend.fontsize": 6.3, "pdf.fonttype": 42})


def mn(t):
    return str(t).replace("-", "−")


def letter(ax, s, dx=-0.13, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("saved", name, flush=True)


TT = pd.read_csv(NP / "results/transfer_summary.csv")
AA = pd.read_csv(NP / "results/attainable_alpha.csv")


def row(c, st, r, dev=None, s="2clf"):
    d = TT[(TT.target == c) & (TT.dev == (dev or DEV[c])) & (TT.stream == st) & (TT.rule == r) & (TT.set == s)]
    return d.iloc[0] if len(d) else None


# ======================================================================= Fig 1
def fig1():
    import alertlib as al
    import run_decoders as rd
    from deployment_audit import apple
    frame, tl = rd.load("iridia")
    p = np.nan_to_num(frame["rr_hgb__out"].to_numpy(float))
    seqmask = (frame.patient_id == "patient_018") & (frame.seq_id == "record_018_ecg_00")
    T0 = 18000
    idx = np.flatnonzero(seqmask.to_numpy() & (frame.start_sec.to_numpy() >= T0) & (frame.start_sec.to_numpy() < T0 + 8 * 3600))
    rules = [("30-s definition", al.decode(p, .5, (0., 0, 1), tl)), ("6-min device definition", al.decode(p, .5, (0., 0, 12), tl)),
             ("Apple 5-of-6 scheme", apple(p, tl)), (r"Calibrated decoder ($\hat\lambda$ = 0.80)", al.decode(p, .80, (0.1, 0, 2), tl))]
    t = (frame.start_sec.to_numpy()[idx] - T0) / 3600; y = frame.true_label.to_numpy()[idx]; tf = frame.true_fraction.to_numpy()[idx]

    fig = plt.figure(figsize=(7.2, 6.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], width_ratios=[1.25, 1.0], hspace=0.62, wspace=0.32)
    # ---- a: one patient, four rules
    gsa = gs[0, 0].subgridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.08)
    ax = fig.add_subplot(gsa[0])
    for a, b in zip(*al.runs_with_breaks(y == 1, np.r_[True, np.zeros(len(y) - 1, bool)])):
        ax.axvspan(t[a], t[b - 1] + 0.5 / 60 * 60 / 60, color="#f6d8c9", lw=0, zorder=0)
    ax.plot(t, p[idx], color=INK, lw=0.6)
    ax.axhline(0.5, color=MUTED, lw=0.5, ls=(0, (3, 2))); ax.text(8.02, 0.5, "0.5", fontsize=5.8, color=MUTED, va="center")
    ax.set_ylabel("AF probability"); ax.set_ylim(0, 1.05); ax.set_xlim(0, 8); ax.tick_params(labelbottom=False)
    ax.set_title("One IRIDIA-AF patient, 8 h, held-out RR-interval probabilities", loc="left", color=INK)
    letter(ax, "a", dx=-0.16)
    ax2 = fig.add_subplot(gsa[1], sharex=ax)
    seq0 = np.r_[True, np.zeros(len(idx) - 1, bool)]
    for k, (lab, m) in enumerate(rules):
        yy = len(rules) - 1 - k
        mm = m[idx]
        for a, b in zip(*al.runs_with_breaks(mm, seq0)):
            true = tf[a:b].mean() >= 0.5
            ax2.add_patch(Rectangle((t[a], yy - 0.32), t[b - 1] - t[a] + 0.5 / 60 * 60 / 60, 0.64,
                                    color=BLUE if true else ORANGE, lw=0))
        cov = []
        for a, b in zip(*al.runs_with_breaks(y == 1, seq0)):
            cov.append(mm[a:b].mean() >= 0.5)
        ax2.text(8.1, yy, f"{sum(cov)}/{len(cov)} found", fontsize=5.8, va="center", color=INK2)
    ax2.set_yticks(range(len(rules))); ax2.set_yticklabels([r[0] for r in rules][::-1], fontsize=6.2)
    ax2.set_ylim(-0.6, len(rules) - 0.4); ax2.set_xlabel("hours"); ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax.legend(handles=[Patch(color="#f6d8c9", label="reference AF"), Patch(color=BLUE, label="alert on AF"), Patch(color=ORANGE, label="false alert")],
              loc="upper center", bbox_to_anchor=(0.45, -1.62), ncol=3, handlelength=1.0, columnspacing=1.0, fontsize=5.8)

    # ---- b: conformal risk control on the calibration patients of this fold (and an external site)
    ax = fig.add_subplot(gs[0, 1])

    def curve(c, stream, shape_idx, hmm, fold):
        fr = pd.read_parquet(RUNS / f"streams_{c}.parquet", columns=["patient_id", "fold"])
        z = np.load(RUNS / f"decoder_{c}" / f"counts_{stream}{'_hmm' if hmm else ''}.npz")
        pats = np.unique(fr.patient_id.astype(str)); pf = fr.groupby(fr.patient_id.astype(str)).fold.first().reindex(pats).to_numpy()
        cnt = z[f"in{fold}"][shape_idx]  # (L, P, 6)
        cal = pf != fold; has = cnt[0, :, 0] > 0; m = cal & has
        miss = (cnt[:, m, 1] / np.maximum(cnt[:, m, 0], 1)).mean(1); n = m.sum()
        return al.LAMBDAS, miss, (n * miss + 1) / (n + 1), n
    lam, r, bnd, n = curve("iridia", "rr_hgb", al.SHAPES.index((0.1, 0, 2)), False, 0)
    ax.plot(lam, r, color=BLUE, lw=1.2, label=f"IRIDIA-AF: calibration miss rate (n = {n})")
    ax.plot(lam, bnd, color=BLUE, lw=0.8, ls=(0, (3, 1.5)), label=r"conformal bound $(n\hat R+1)/(n+1)$")
    ok = np.flatnonzero((bnd <= 0.10) & (lam > 0)); lh = lam[ok].max()
    ax.scatter([lh], [bnd[lam == lh][0]], s=22, color=BLUE, zorder=4, edgecolor="white", lw=0.6)
    ax.annotate(r"$\hat\lambda$ = %.3f: rule issued" % lh, (lh, bnd[lam == lh][0]), xytext=(-105, 34), textcoords="offset points",
                fontsize=6, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    lam2, r2, b2, n2 = curve("shdb", "rr_hgb", al.SHAPES.index((0.2, 0, 1)), True, 0)
    ax.plot(lam2[1:], b2[1:], color=ORANGE, lw=1.2, label=f"SHDB-AF, shape fitted on IRIDIA-AF (n = {n2})")
    ax.text(0.02, 0.395, f"SHDB-AF bound at the smallest λ: {b2[1]:.2f} > α, so abstain", fontsize=6, color=INK2)
    ax.axhline(0.10, color=INK, lw=0.6); ax.text(0.02, 0.106, "target α = 0.10", fontsize=6, ha="left", color=INK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.62); ax.set_xlabel(r"decoder threshold $\lambda$"); ax.set_ylabel("per-patient miss rate")
    ax.set_title("Raising λ only removes alerts, so the miss rate is monotone", loc="left")
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1.6); grid(ax, "both"); letter(ax, "b", dx=-0.17)

    # ---- c: design matrix
    ax = fig.add_subplot(gs[1, 0])
    cols = ["iridia", "ltafdb", "shdb", "cpsc", "afdb", "icentia"]
    cty = ["BE", "US", "JP", "CN", "US", "CA"]
    rows_ = [("Evaluation unit (Fig. 2)", [0, 0, 2, 2, 2, 0]), ("Decision-layer transfer (Fig. 3)", [2, 2, 2, 2, 2, 0]),
             ("Three classifiers (Fig. 4)", [0, 0, 2, 2, 2, 0]), ("Published definitions (Fig. 5)", [2, 2, 2, 2, 2, 0]),
             ("Service size and case mix (Fig. 6)", [0, 0, 0, 0, 0, 2])]
    for i, (lab, v) in enumerate(rows_):
        yy = len(rows_) - 1 - i
        ax.text(-0.3, yy, lab, ha="right", va="center", fontsize=6.4)
        ax.plot([-0.2, 5.4], [yy, yy], color=GRID, lw=0.5, zorder=0)
        for j, u in enumerate(v):
            ax.scatter(j, yy, s=46 if u else 8, color=INK if u else "#cfcdc8", zorder=2)
    for j, (c, k) in enumerate(zip(cols, cty)):
        ax.text(j - 0.1, len(rows_) - 0.45, NAME[c], rotation=40, ha="left", va="bottom", fontsize=6.3)
        ax.text(j, -0.9, k, ha="center", fontsize=6, color=INK2)
    ax.set_xlim(-0.5, 5.6); ax.set_ylim(-1.1, len(rows_) + 1.9); ax.axis("off")
    ax.text(-0.3, -0.9, "country", ha="right", fontsize=6, color=INK2)
    ax.text(-4.3, len(rows_) + 1.75, "Analyses and cohorts", fontsize=7, va="bottom")
    ax.text(-4.75, len(rows_) + 1.75, "c", fontsize=9, fontweight="bold", va="bottom")

    # ---- d: cohorts differ in what an evaluation can reach
    ax = fig.add_subplot(gs[1, 1])
    t1 = pd.read_csv(NP / "paper/table1_cohorts.csv")
    key = {"IRIDIA-AF": "iridia", "LTAFDB": "ltafdb", "SHDB-AF": "shdb", "CPSC-2021": "cpsc", "AFDB": "afdb", "Icentia11k": "icentia"}
    for r_ in t1.itertuples():
        s = 18 + 200 * np.sqrt(r_.patients / 11000)
        ax.scatter(r_.hours_per_patient, 100 * r_.af_time_share, s=s, color="#d7e6f8", edgecolor=BLUE, lw=0.8, zorder=3)
        off = {"Icentia11k": (8, -3), "CPSC-2021": (7, 2), "AFDB": (7, 2), "LTAFDB": (7, 2), "SHDB-AF": (7, -7), "IRIDIA-AF": (7, 2)}[r_.cohort]
        ax.annotate(f"{r_.cohort}\n{r_.patients:,} patients", (r_.hours_per_patient, 100 * r_.af_time_share), xytext=off,
                    textcoords="offset points", fontsize=5.8, color=INK, va="center")
    ax.set_xscale("log"); ax.set_xlim(2.5, 400); ax.set_ylim(0, 62)
    ax.set_xlabel("recorded hours per patient"); ax.set_ylabel("share of time in AF (%)")
    ax.set_title("Cohorts differ in recording length and AF burden", loc="left")
    grid(ax, "both"); letter(ax, "d", dx=-0.17)
    save(fig, "Fig1")


# ======================================================================= Fig 2
def fig2():
    rows = {r["cohort"]: r for r in json.load(open(NP / "g2/g2_afdb_cpsc_shdb.json"))}
    ub = pd.read_csv(NP / "results/unit_bootstrap.csv").set_index("cohort")
    coh = ["cpsc", "shdb", "afdb"]; lab = [NAME[c] for c in coh]
    col = {"cpsc": BLUE, "shdb": ORANGE, "afdb": GREEN}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw=dict(wspace=0.42))
    ax = axes[0]
    for i, c in enumerate(coh):
        u = ub.loc[c]
        ax.errorbar(i - 0.15, u.f1_random, yerr=[[u.f1_random - u.f1_random_lo], [u.f1_random_hi - u.f1_random]], fmt="o", ms=4.5,
                    color=MUTED, mfc="white", lw=0.8, capsize=0)
        ax.errorbar(i + 0.15, u.f1_grouped, yerr=[[u.f1_grouped - u.f1_grouped_lo], [u.f1_grouped_hi - u.f1_grouped]], fmt="s", ms=4.5,
                    color=INK, lw=0.8, capsize=0)
        ax.plot([i - 0.15, i + 0.15], [u.f1_random, u.f1_grouped], color=MUTED, lw=0.6)
        ax.text(i, 0.995, mn(f"Δ +{u.d_f1:.3f}"), ha="center", va="top", fontsize=6, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=6.3); ax.set_ylim(0.74, 1.0); ax.set_ylabel("window F1 (threshold 0.5)")
    ax.set_xlim(-0.55, 2.55); grid(ax)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=4.5, label="windows split at random"),
                       Line2D([], [], marker="s", ls="", color=INK, ms=4.5, label="patients split into folds")], loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=5.8)
    ax.set_title("Same windows, two split policies", loc="left", pad=9); letter(ax, "a", dx=-0.26)
    ax = axes[1]
    for i, c in enumerate(coh):
        v = np.asarray(rows[c]["f1opt_thr_folds"], float)
        ax.plot([i, i], [v.min(), v.max()], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        ax.scatter(np.full(5, i), v, s=16, color=INK, zorder=3, edgecolor="white", lw=0.4)
        ax.text(i, v.min() - 0.06, f"{v.min():.2f}–{v.max():.2f}", fontsize=5.8, ha="center", va="top", color=INK2)
    ax.axhline(0.5, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=6.3); ax.set_ylim(-0.12, 1.02); ax.set_xlim(-0.5, 2.5)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel("F1-optimal threshold in each fold"); grid(ax)
    ax.set_title("Where the 'best' threshold lands", loc="left", pad=9); letter(ax, "b", dx=-0.26)
    ax = axes[2]
    rr = [("rule::fixed 0.5", "threshold 0.5", "o"), ("rule::fixed 0.5 + 60 s", "0.5 sustained 60 s", "s"), ("rule::F1-optimal threshold", "F1-optimal threshold", "^")]
    for c in coh:
        xs = [rows[c][k]["fa24"] for k, _, _ in rr]; ys = [rows[c][k]["miss"] for k, _, _ in rr]
        ax.plot(xs, ys, color=col[c], lw=0.7, alpha=0.6)
        for (k, l, mk), x, y_ in zip(rr, xs, ys):
            ax.scatter(x, y_, marker=mk, s=24, color=col[c], edgecolor="white", lw=0.5, zorder=3)
    ax.set_xlabel("false alerts per patient per 24 h"); ax.set_ylabel("per-patient miss rate"); ax.set_xlim(0, 62); ax.set_ylim(0, 0.27)
    h1 = [Line2D([], [], color=col[c], lw=1.2, label=NAME[c]) for c in coh]
    h2 = [Line2D([], [], marker=m, ls="", color=INK2, ms=4, label=l) for _, l, m in rr]
    l1 = ax.legend(handles=h1, loc="upper right", fontsize=5.8, bbox_to_anchor=(1.02, 1.0)); ax.add_artist(l1)
    ax.legend(handles=h2, loc="upper center", fontsize=5.8, bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=0.8, handletextpad=0.3)
    grid(ax, "both"); ax.set_title("One probability stream, three rules", loc="left", pad=9); letter(ax, "c", dx=-0.26)
    save(fig, "Fig2")


# ======================================================================= Fig 3
def fig3():
    fig = plt.figure(figsize=(7.2, 5.7))
    gt = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.42, left=0.31, right=0.98, top=0.95, bottom=0.62)
    gb = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.62, left=0.09, right=0.98, top=0.44, bottom=0.12)
    gs = {(0, 0): gt[0], (0, 1): gt[1], (1, 0): gb[0], (1, 1): gb[1]}
    # a: folds that issued a rule (cohort x rule x classifier), as a shaded table
    ax = fig.add_subplot(gs[(0, 0)])
    rules = ["RC-TAD", "RC-TAD (local shape)", "CRC + 60 s"]
    ylab, M = [], []
    for r in rules:
        for st in ["ecgfounder", "rr_hgb"]:
            ylab.append(f"{RULE[r][2]} · {CLF[st][2]}")
            M.append([int(row(c, st, r).folds_ok) if row(c, st, r) is not None else 0 for c in ORDER])
    M = np.array(M)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("g", ["#fbeee8", "#f3c3ad", "#d7e6f8", "#2a78d6"])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=5, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]}/5", ha="center", va="center", fontsize=6.2, color="white" if M[i, j] == 5 else INK)
    ax.set_xticks(range(5)); ax.set_xticklabels([NAME[c] for c in ORDER], rotation=30, ha="right", fontsize=6.2)
    ax.set_yticks(range(len(ylab))); ax.set_yticklabels(ylab, fontsize=6)
    ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_xticks(np.arange(-.5, 5, 1), minor=True); ax.set_yticks(np.arange(-.5, len(ylab), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
    for yy in (1.5, 3.5):
        ax.axhline(yy, color="white", lw=3)
    ax.set_title("Outer folds in which a guaranteed rule was issued", loc="left"); letter(ax, "a", dx=-0.78, dy=1.03)
    # b: smallest attainable alpha vs floor
    ax = fig.add_subplot(gs[(0, 1)])
    nfa = {"iridia": 152, "ltafdb": 82, "shdb": 71, "cpsc": 53, "afdb": 23}
    ax.axvspan(0.05, 0.10, color="#eef3fb", lw=0, zorder=-1)
    for i, c in enumerate(ORDER):
        yy = 4 - i
        ax.plot([0, 0.32], [yy, yy], color=GRID, lw=0.5, zorder=0)
        ax.scatter(1 / (nfa[c] + 1), yy, marker="|", s=70, color=INK, zorder=3, lw=1.2)
        for k, st in enumerate(["ecgfounder", "rr_hgb"]):
            d = AA[(AA.target == c) & (AA.dev == DEV[c]) & (AA.stream == st) & (AA.rule == "RC-TAD") & (AA.set == "2clf")]
            v = float(d.smallest_alpha.iloc[0]) if len(d) and pd.notna(d.smallest_alpha.iloc[0]) else np.nan
            if np.isfinite(v):
                ax.scatter(v, yy + (0.14 if k else -0.14), marker=CLF[st][1], s=24, color=CLF[st][0], edgecolor="white", lw=0.5, zorder=4)
    ax.set_yticks(range(5)); ax.set_yticklabels([NAME[c] for c in ORDER][::-1], fontsize=6.3); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.32); ax.set_ylim(-0.6, 5.3); ax.set_xlabel("smallest target α that could be guaranteed")
    ax.text(0.075, 4.55, "fitting sites", fontsize=5.6, ha="center", color=INK2)
    ax.legend(handles=[Line2D([], [], marker="|", ls="", color=INK, ms=6, mew=1.2, label="data floor 1/(n+1)"),
                       Line2D([], [], marker="o", ls="", color=BLUE, ms=4, label="ECGFounder"),
                       Line2D([], [], marker="s", ls="", color=ORANGE, ms=4, label="RR-interval")],
              loc="upper right", fontsize=5.8, bbox_to_anchor=(1.02, 1.02))
    ax.set_title("The strictest promise the site can keep", loc="left"); letter(ax, "b", dx=-0.3, dy=1.03)
    # c: miss vs false alerts with CIs (RR-interval)
    ax = fig.add_subplot(gs[(1, 0)])
    ab = {"iridia": "I", "ltafdb": "L", "shdb": "S", "cpsc": "C", "afdb": "A"}
    off = {"RC-TAD": (4, 3), "RC-TAD (local shape)": (4, -8), "CRC + 60 s": (4, 3), "HMM-Viterbi": (4, 3)}
    for r in ["RC-TAD", "RC-TAD (local shape)", "CRC + 60 s", "HMM-Viterbi"]:
        col, mk, lab = RULE[r]
        for c in ORDER:
            d = row(c, "rr_hgb", r)
            if d is None or pd.isna(d["miss"]):
                continue
            ye = [[d["miss"] - d.miss_lo], [d.miss_hi - d["miss"]]] if pd.notna(d.miss_lo) else None
            ax.errorbar(d.fa24, d["miss"], yerr=ye, fmt=mk, ms=4.2, color=col, mec="white", mew=0.4, elinewidth=0.6, capsize=0,
                        zorder=3, alpha=0.95)
            ax.annotate(ab[c], (d.fa24, d["miss"]), xytext=off[r], textcoords="offset points", fontsize=5.6, color=col)
    ax.axhline(0.10, color=INK, lw=0.6); ax.text(0.33, 0.108, "target α = 0.10", fontsize=5.8, color=INK)
    ax.set_xscale("log"); ax.set_xlim(0.3, 80); ax.set_ylim(-0.01, 0.40)
    ax.set_xlabel("false alerts per patient per 24 h"); ax.set_ylabel("held-out per-patient miss rate"); grid(ax, "both")
    ax.legend(handles=[Line2D([], [], marker=RULE[r][1], ls="", color=RULE[r][0], ms=4, label=RULE[r][2]) for r in RULE],
              loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=5.8, ncol=2, columnspacing=0.8, handletextpad=0.3)
    ax.set_title("What a kept promise costs (RR-interval)", loc="left"); letter(ax, "c", dx=-0.2, dy=1.03)
    ax.text(0.02, 0.98, "I, L: fitting sites\nS, C, A: external sites\nbars: 95% CI", transform=ax.transAxes, ha="left", va="top",
            fontsize=5.6, color=INK2, bbox=dict(fc="white", ec="none", pad=0.8))
    # d: SHDB-AF with shapes from three sources
    ax = fig.add_subplot(gs[(1, 1)])
    src = [("iridia", "2clf", "IRIDIA-AF"), ("ltafdb", "2clf", "LTAFDB"), ("cpsc", "3clf", "CPSC-2021")]
    for k, (dv, s_, lab) in enumerate(src):
        d = row("shdb", "rr_hgb", "RC-TAD", dev=dv, s=s_)
        f = int(d.folds_ok)
        ax.barh(2 - k, f, color=BLUE, height=0.5)
        txt = "abstained in every fold" if f == 0 else f"miss {d['miss']:.3f}\n{d.fa24:.1f} false alerts/24 h"
        ax.text(f + 0.15 if f else 0.1, 2 - k, txt, va="center", fontsize=5.8, color=INK)
    loc_ = row("shdb", "rr_hgb", "RC-TAD (local shape)")
    ax.barh(-1, int(loc_.folds_ok), color=GREEN, height=0.5)
    ax.text(int(loc_.folds_ok) + 0.15, -1, f"miss {loc_['miss']:.3f}\n{loc_.fa24:.1f} false alerts/24 h", va="center", fontsize=5.8)
    ax.set_yticks([2, 1, 0, -1]); ax.set_yticklabels(["shape from IRIDIA-AF", "shape from LTAFDB", "shape from CPSC-2021", "shape chosen locally"], fontsize=6.2)
    ax.tick_params(axis="y", length=0); ax.set_xlim(0, 8.2); ax.set_xticks([0, 1, 2, 3, 4, 5]); ax.set_xlabel("outer folds with a rule (of 5)")
    ax.spines["bottom"].set_bounds(0, 5); ax.spines["left"].set_visible(False)
    ax.set_title("SHDB-AF: it depends on where the shape came from", loc="left"); letter(ax, "d", dx=-0.45, dy=1.03)
    save(fig, "Fig3")


# ======================================================================= Fig 4
def fig4():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(NP / "audit/audit_*.csv")) if "patients" not in f])
    rules = ["ESC 30 s", "60-s convention", "ICM 2 min", "Device 6 min", "Apple 5-of-6", "Fitbit 11/11", "Window conformal", "Window-F1"]
    lab = {"ESC 30 s": "30 s (clinical AF)", "60-s convention": "60 s (convention)", "ICM 2 min": "2 min (insertable monitor)",
           "Device 6 min": "6 min (device-detected AF)", "Apple 5-of-6": "Apple 5-of-6 tachograms", "Fitbit 11/11": "Fitbit 11 tachograms (30 min)",
           "Window conformal": "window conformal (10%)", "Window-F1": "window F1-optimal"}
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.05], wspace=0.12)
    from matplotlib.colors import LinearSegmentedColormap
    cm_b = LinearSegmentedColormap.from_list("b", ["#f5f8fd", "#9cc0ec", "#1f5fae"])
    cm_o = LinearSegmentedColormap.from_list("o", ["#fdf6f2", "#f4b08f", "#b8461a"])
    for p_, (col, title, fmt, cmap, vmax) in enumerate([("qual_patient_miss_rate", "Missed qualifying episodes", "{:.2f}", cm_b, 0.35),
                                                        ("fa24_mean", "False alerts per patient per 24 h", "{:.1f}", cm_o, 60)]):
        ax = fig.add_subplot(gs[p_])
        m = np.full((len(rules), 5), np.nan)
        for i, r in enumerate(rules):
            for j, c in enumerate(ORDER):
                v = d[(d.stream == "rr_hgb") & (d.rule == r) & (d.dataset == c)][col]
                m[i, j] = float(v.iloc[0]) if len(v) else np.nan
        ax.imshow(m, cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
        for i in range(len(rules)):
            for j in range(5):
                ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=5.8, color="white" if m[i, j] > 0.62 * vmax else INK)
        ax.set_xticks(range(5)); ax.set_xticklabels([NAME[c] for c in ORDER], rotation=45, ha="right", fontsize=5.9)
        ax.set_yticks(range(len(rules))); ax.set_yticklabels([lab[r] for r in rules] if p_ == 0 else [], fontsize=6.2)
        ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_xticks(np.arange(-.5, 5, 1), minor=True); ax.set_yticks(np.arange(-.5, len(rules), 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.0); ax.tick_params(which="minor", length=0)
        ax.set_title(title, loc="left"); letter(ax, "ab"[p_], dx=-0.09 if p_ else -0.62, dy=1.03)
    ax = fig.add_subplot(gs[2])
    for i, r in enumerate(rules):
        for st, off in (("rr_hgb", 0.13), ("ecgfounder", -0.13)):
            v = d[(d.stream == st) & (d.rule == r)].fa24_mean.to_numpy()
            yy = len(rules) - 1 - i + off
            ax.plot([v.min(), v.max()], [yy, yy], color=CLF[st][0], lw=0.8, alpha=0.6)
            ax.scatter(v, np.full(len(v), yy), marker=CLF[st][1], s=10, color=CLF[st][0], edgecolor="white", lw=0.3, zorder=3)
    ax.set_xscale("symlog", linthresh=0.1); ax.set_xlim(-0.01, 120); ax.set_yticks(range(len(rules))); ax.set_yticklabels([])
    ax.set_ylim(-0.6, len(rules) - 0.4); ax.set_xlabel("false alerts per 24 h (five cohorts)"); grid(ax, "x")
    ax.set_xticks([0, 0.1, 1, 10, 100]); ax.set_xticklabels(["0", "0.1", "1", "10", "100"])
    ax.legend(handles=[Line2D([], [], marker="s", ls="-", lw=0.8, color=ORANGE, label="RR-interval"),
                       Line2D([], [], marker="o", ls="-", lw=0.8, color=BLUE, label="ECGFounder")], loc="upper left", fontsize=5.8, markerscale=0.8)
    ax.set_title("Spread of one rule across sites", loc="left"); letter(ax, "c", dx=-0.09, dy=1.03)
    save(fig, "Fig5")


# ======================================================================= Fig 5
def fig5():
    S = NP / "icentia_scale/results"
    s = pd.read_csv(S / "calibration_size_summary.csv"); dr = pd.read_csv(S / "calibration_size_draws.csv")
    pv = pd.read_csv(S / "prevalence.csv"); sw = pd.read_csv(S / "alpha_sweep.csv"); px = pd.read_csv(S / "paroxysmal.csv")
    rc = s[s.rule.str.startswith("RC")]; cr = s[s.rule.str.startswith("CRC")]
    sizes = list(rc.n_cal_af); x = np.arange(len(sizes)); xl = [str(int(v)) for v in sizes]; xl[-1] = f"{xl[-1]}\n(all)"
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), gridspec_kw=dict(hspace=0.62, wspace=0.42))
    ax = axes[0, 0]
    ax.plot(x, 100 * rc.abstain_prob, "-o", color=BLUE, ms=3.5, lw=1.1, label="calibrated decoder")
    ax.plot(x, 100 * cr.abstain_prob, "-s", color=ORANGE, ms=3.5, lw=1.1, label="threshold only (60 s)")
    for i in (0, 3, 4):
        ax.annotate(f"{100 * rc.abstain_prob.iloc[i]:.0f}%", (x[i], 100 * rc.abstain_prob.iloc[i]), xytext=(4, 3), textcoords="offset points", fontsize=5.8)
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=6); ax.set_ylim(-4, 90); grid(ax)
    ax.set_xlabel("reported patients with AF"); ax.set_ylabel("services told 'no rule' (%)")
    ax.legend(loc="upper right", fontsize=5.8); ax.set_title("When the promise cannot be made", loc="left"); letter(ax, "a", dx=-0.27)
    ax = axes[0, 1]
    for rr, col, mk, nm in ((rc, BLUE, "o", "RC-TAD"), (cr, ORANGE, "s", "CRC")):
        ax.fill_between(x, rr.fa24_q10, rr.fa24_q90, color=col, alpha=0.15, lw=0)
        ax.plot(x, rr.median_fa24, "-" + mk, color=col, ms=3.5, lw=1.1)
    ax.axhline(10, color=MUTED, lw=0.5, ls=(0, (3, 2))); ax.text(0, 11.5, "10 per day", fontsize=5.8, color=INK2)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=6); grid(ax)
    ax.set_xlabel("reported patients with AF"); ax.set_ylabel("false alerts per patient per 24 h")
    ax.set_title("The alert load that comes with it", loc="left"); letter(ax, "b", dx=-0.27)
    ax = axes[0, 2]
    for k, (nm, col, mk) in enumerate((("RC-TAD (shape from selection set)", BLUE, "o"), ("CRC + 60 s", ORANGE, "s"))):
        for i, n in enumerate(sizes):
            v = dr[(dr.rule == nm) & (dr.n_cal_af == n) & (dr.status == "certified")].test_miss.to_numpy()
            if not len(v):
                continue
            xx = i + (k - 0.5) * 0.3
            if len(v) > 1:
                q = np.quantile(v, [0.1, 0.5, 0.9])
                ax.plot([xx, xx], [q[0], q[2]], color=col, lw=1.0); ax.scatter(xx, v.mean(), marker=mk, s=14, color=col, zorder=3, edgecolor="white", lw=0.4)
            else:
                ax.scatter(xx, v[0], marker=mk, s=14, color=col, zorder=3, edgecolor="white", lw=0.4)
    ax.axhline(0.10, color=INK, lw=0.6); ax.text(-0.45, 0.103, "α", fontsize=6.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=6); ax.set_ylim(0, 0.16); grid(ax)
    ax.set_xlabel("reported patients with AF"); ax.set_ylabel("held-out miss rate of issued rules")
    ax.set_title("Issued rules keep the target", loc="left"); letter(ax, "c", dx=-0.27)
    ax.text(1.0, -0.42, "dot, mean; line, 10th–90th percentile of 500 draws", transform=ax.transAxes, ha="right", fontsize=5.5, color=INK2)
    # d: alpha sweep
    ax = axes[1, 0]
    for nm, col, mk, lab in (("RC-TAD", BLUE, "o", "calibrated decoder"), ("CRC + 60 s", ORANGE, "s", "threshold only (60 s)")):
        q = sw[(sw.rule == nm) & (sw.status == "certified")]
        ax.plot(q.alpha, q.test_fa24, "-" + mk, color=col, ms=3.5, lw=1.1, label=lab)
    ax.set_yscale("log"); ax.set_xlabel("target α"); ax.set_ylabel("false alerts per patient per 24 h"); grid(ax, "both")
    ax.legend(loc="upper right", fontsize=5.8); ax.set_title("A stricter promise costs alerts", loc="left"); letter(ax, "d", dx=-0.27)
    # e: case mix
    ax = axes[1, 1]
    q = px[px.alpha == 0.10]
    labs = ["calibrated on\nall patients", "calibrated within\nparoxysmal pattern"]
    for i, r_ in enumerate(q.itertuples()):
        ax.bar(i - 0.17, r_.test_miss_paroxysmal, 0.32, color=ORANGE, label="paroxysmal pattern" if i == 0 else None)
        ax.bar(i + 0.17, r_.test_miss_other_af, 0.32, color=BLUE, label="other patients with AF" if i == 0 else None)
        ax.text(i, max(r_.test_miss_paroxysmal, r_.test_miss_other_af) + 0.012, f"{r_.fa24_all:.1f} false alerts/24 h", ha="center", fontsize=5.8)
    ax.axhline(0.10, color=INK, lw=0.6); ax.text(1.55, 0.103, "α", fontsize=6.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labs, fontsize=6); ax.set_ylim(0, 0.2); ax.set_xlim(-0.6, 1.7)
    ax.set_ylabel("held-out miss rate"); grid(ax); ax.legend(loc="center right", fontsize=5.6, bbox_to_anchor=(1.03, 0.4))
    ax.set_title("The guarantee is marginal", loc="left"); letter(ax, "e", dx=-0.27)
    # f: prevalence
    ax = axes[1, 2]
    pv = pv.sort_values("prevalence")
    ax.plot(100 * pv.prevalence, pv.alert_ppv, "-o", color=INK2, ms=3.5, lw=1.1)
    for r_ in pv.itertuples():
        if round(r_.prevalence, 3) in (0.02, 0.067, 0.2):
            ax.annotate(f"{r_.alert_ppv:.2f}", (100 * r_.prevalence, r_.alert_ppv), xytext=(4, -9), textcoords="offset points", fontsize=5.8)
    ax.set_xlabel("AF prevalence among monitored patients (%)"); ax.set_ylabel("share of alerts that are true AF")
    ax.set_ylim(0, 0.9); grid(ax, "both"); ax.set_title("What an alert means to a screener", loc="left"); letter(ax, "f", dx=-0.27)
    save(fig, "Fig6")


# ======================================================================= Fig 6
def fig6():
    pairs = [("shdb", "cpsc"), ("cpsc", "shdb"), ("afdb", "shdb")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.34))
    for ax, (c, dv) in zip(axes, pairs):
        notes = []
        for r in ["RC-TAD", "RC-TAD (local shape)", "CRC + 60 s", "HMM-Viterbi"]:
            col = RULE[r][0]
            for st in ["ecgfounder", "rr_hgb", "cnn"]:
                d = row(c, st, r, dev=dv, s="3clf")
                if d is None:
                    continue
                if int(d.folds_ok) == 0 or pd.isna(d["miss"]):
                    notes.append(f"{RULE[r][2].split(' (')[0]}, {CLF[st][2]}"); continue
                ax.scatter(d.fa24, d["miss"], marker=CLF[st][1], s=26, color=col, edgecolor="white", lw=0.5, zorder=3)
        ax.axhline(0.10, color=INK, lw=0.6)
        ax.set_xscale("log"); ax.set_xlim(0.6, 120); ax.set_ylim(-0.01, 0.30); grid(ax, "both")
        ax.set_xlabel("false alerts per patient per 24 h")
        ax.set_title(f"{NAME[c]} (shape from {NAME[dv]})", loc="left")
        if notes:
            ax.text(0.03, 0.03, "abstained in all folds:\n" + "\n".join(notes), transform=ax.transAxes, ha="left", va="bottom", fontsize=5.2,
                    color=INK2, bbox=dict(fc="white", ec="none", pad=1.0))
    axes[0].set_ylabel("held-out per-patient miss rate")
    for a, l in zip(axes, "abc"):
        letter(a, l, dx=-0.2)
    h = [Patch(color=RULE[r][0], label=RULE[r][2]) for r in RULE] + \
        [Line2D([], [], marker=CLF[s][1], ls="", color=INK2, label=CLF[s][2]) for s in CLF]
    fig.legend(handles=h, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.1), fontsize=5.8, handletextpad=0.3, columnspacing=0.9)
    save(fig, "Fig4")


def figS1():
    """Supplementary figure: each definition swept over its own threshold, miss against alert load."""
    d = pd.read_csv(NP / "results/matched_operating_point.csv")
    st = "ecgfounder"
    STY = {"ESC 30 s": (BLUE, "o", "-"), "60-s convention": (ORANGE, "s", "-"), "ICM 2 min": (GREEN, "^", "-"),
           "Device 6 min": (NEUT, "D", "-"), "Apple 5-of-6": ("#8b5cf6", "v", (0, (3, 2))),
           "Fitbit 11/11": ("#9a6b3f", "P", (0, (3, 2)))}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), gridspec_kw=dict(hspace=0.42, wspace=0.3))
    for ax, c in zip(axes.ravel(), ORDER):
        x = d[(d.dataset == c) & (d.stream == st)]
        for nm, (col, mk, ls) in STY.items():
            g = x[x.rule == nm].sort_values("lam")
            ax.plot(g.fa24.clip(0.02), g.all_miss, linestyle=ls, color=col, lw=1.0, marker=mk, markevery=[int(np.argmin(abs(g.lam.to_numpy() - 0.5)))],
                    ms=3.2, mfc="white", mew=0.8, label=nm)
        ax.axvline(1.0, color=MUTED, lw=0.5, ls=(0, (2, 2)))
        ax.set_xscale("log"); ax.set_xlim(0.02, 200); ax.set_ylim(0, 1.0); grid(ax, "both")
        ax.set_title(NAME[c], loc="left")
        ax.set_xlabel("false alerts per patient per 24 h"); ax.set_ylabel("miss rate (all episodes)")
    ax = axes[1, 2]
    for nm, (col, mk, ls) in STY.items():
        ax.plot([], [], linestyle=ls, color=col, lw=1.0, marker=mk, ms=3.2, mfc="white", mew=0.8, label=nm)
    ax.axis("off")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc="center left", fontsize=6, handlelength=2.4)
    ax.text(0.0, 0.92, "open marker: probability 0.5, the point at which\neach definition is applied in the main text",
            transform=ax.transAxes, fontsize=5.6, color=INK2, va="top")
    ax.text(0.0, 0.12, "dashed vertical: 1 false alert per patient per 24 h", transform=ax.transAxes, fontsize=5.6, color=INK2)
    for a, l in zip(axes.ravel()[:5], "abcde"):
        letter(a, l, dx=-0.24)
    save(fig, "FigS1")


if __name__ == "__main__":
    for w in sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]:
        globals()[f"fig{w}"]()
