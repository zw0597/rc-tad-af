#!/usr/bin/env python3
"""npj Digital Medicine figures, rebuilt from the npjDM work directories (vector PDF + PNG)."""
from __future__ import annotations

import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
                     "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "figure.dpi": 200})
NP = Path.home() / "af66_work/npjdm"; RUNS = Path.home() / "af66_work/runs"; FIG = NP / "figs"
COH = {"iridia": "IRIDIA-AF\n(BE)", "ltafdb": "LTAFDB\n(US)", "shdb": "SHDB-AF\n(JP)", "cpsc": "CPSC-2021\n(CN)",
       "afdb": "AFDB\n(US)"}
ORDER = ["iridia", "ltafdb", "shdb", "cpsc", "afdb"]
C = {"rc": "#0072B2", "local": "#009E73", "crc60": "#A6761D", "abstain": "#B0B0B0", "floor": "#555555"}


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    print("saved", name, flush=True)


# ---------------------------------------------------------------- figure: site
def fig_site():
    tt = pd.read_csv(NP / "results/transfer_summary.csv")
    aa = pd.read_csv(NP / "results/attainable_alpha.csv")
    tgt_dev = {"iridia": "ltafdb", "ltafdb": "iridia", "shdb": "iridia", "cpsc": "iridia", "afdb": "iridia"}
    floors = {"iridia": 1 / 153, "ltafdb": 1 / 83, "shdb": 1 / 72, "cpsc": 1 / 54, "afdb": 1 / 24}
    short = {"iridia": "IRIDIA", "ltafdb": "LTAFDB", "shdb": "SHDB", "cpsc": "CPSC", "afdb": "AFDB"}
    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.95, 1.05], wspace=0.52)

    # (a) certified folds
    ax = fig.add_subplot(gs[0])
    rules = [("RC-TAD", "transferred shape", C["rc"]), ("RC-TAD (local shape)", "shape chosen locally", C["local"]),
             ("CRC + 60 s", "threshold only", C["crc60"])]
    w = 0.26
    for k, (r, lab, col) in enumerate(rules):
        vals = []
        for c in ORDER:
            d = tt[(tt.target == c) & (tt.dev == tgt_dev[c]) & (tt.stream == "rr_hgb") & (tt.rule == r)]
            vals.append(float(d.folds_ok.iloc[0]) if len(d) else 0.0)
        ax.bar(np.arange(5) + (k - 1) * w, vals, width=w, color=col, label=lab, edgecolor="none")
    ax.axhline(5, color="k", lw=0.5, ls=(0, (3, 2)))
    ax.set_xticks(range(5)); ax.set_xticklabels([short[c] for c in ORDER], rotation=35, ha="right", fontsize=6.2)
    ax.set_ylabel("folds with a guarantee (of 5)"); ax.set_ylim(0, 5.6); ax.set_yticks([0, 2, 4, 5])
    ax.set_title(r"$\mathbf{a}$   " + "Can the site issue one?", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.30), ncol=3, handlelength=0.9,
              handletextpad=0.35, labelspacing=0.25, columnspacing=0.8, fontsize=5.6)

    # (b) smallest attainable alpha vs conformal floor
    ax = fig.add_subplot(gs[1])
    for i, c in enumerate(ORDER):
        d = aa[(aa.target == c) & (aa.dev == tgt_dev[c]) & (aa.stream == "rr_hgb")]
        a = d[d.rule == "RC-TAD"].smallest_alpha.dropna()
        v = float(a.iloc[0]) if len(a) else np.nan
        y = 4 - i
        if np.isfinite(v):
            ax.plot([floors[c], v], [y, y], color="#d5d5d5", lw=2.4, zorder=1, solid_capstyle="round")
            ax.scatter(v, y, s=30, color=C["rc"], zorder=4)
        else:
            ax.plot([floors[c], 0.30], [y, y], color="#eeeeee", lw=2.4, zorder=1, ls=(0, (2, 2)))
        ax.scatter(floors[c], y, marker="|", s=44, color=C["floor"], zorder=3)
        ax.text(0.318, y, short[c], fontsize=6.2, va="center")
    ax.set_xlim(0, 0.40); ax.set_ylim(-0.6, 4.6); ax.set_yticks([])
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("smallest α that can be guaranteed")
    ax.set_title(r"$\mathbf{b}$   " + "Best promise it can keep", loc="left")
    ax.scatter([], [], marker="|", s=44, color=C["floor"], label="floor 1/(n+1)")
    ax.scatter([], [], s=26, color=C["rc"], label="smallest certified α")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handletextpad=0.3,
              columnspacing=0.8, fontsize=5.6)

    # (c) operating points
    ax = fig.add_subplot(gs[2])
    ab = {"iridia": "I", "ltafdb": "L", "shdb": "S", "cpsc": "C", "afdb": "A"}
    for c in ORDER:
        d = tt[(tt.target == c) & (tt.dev == tgt_dev[c]) & (tt.stream == "rr_hgb") & (tt.set == "2clf")]
        for r, col, mk in [("RC-TAD", C["rc"], "o"), ("RC-TAD (local shape)", C["local"], "o"), ("CRC + 60 s", C["crc60"], "s")]:
            g = d[d.rule == r].dropna(subset=["miss"])
            if len(g):
                x, y = float(g.fa24.iloc[0]), float(g["miss"].iloc[0])
                ax.scatter(x, y, s=26, color=col, marker=mk, edgecolor="k", linewidth=0.3, zorder=3)
                ax.annotate(ab[c], (x, y), xytext=(4, 2), textcoords="offset points", fontsize=5.8, color="#333333")
    ax.axhline(0.10, color="k", lw=0.6, ls=(0, (3, 2))); ax.text(0.62, 0.1015, "target", fontsize=5.8)
    ax.set_xscale("log"); ax.set_xlabel("false alerts per 24 h"); ax.set_xlim(0.5, 80); ax.set_ylim(-0.006, 0.118)
    ax.set_ylabel("patient-level miss rate")
    ax.set_title(r"$\mathbf{c}$   " + "What it costs to keep it", loc="left")
    ax.scatter([], [], s=22, color=C["rc"], label="transferred")
    ax.scatter([], [], s=22, color=C["local"], label="local shape")
    ax.scatter([], [], s=20, marker="s", color=C["crc60"], label="threshold only")
    ax.legend(frameon=False, loc="lower left", handletextpad=0.3, labelspacing=0.2, fontsize=5.6)
    ax.text(1.0, -0.30, "I IRIDIA-AF, L LTAFDB, S SHDB-AF, C CPSC-2021, A AFDB", transform=ax.transAxes, ha="right",
            fontsize=5.4, color="#444444")
    save(fig, "fig_site")



# ---------------------------------------------------------------- figure: evaluation unit
def fig_unit():
    import json
    rows = json.load(open(NP / "g2/g2_afdb_cpsc_shdb.json"))
    d = pd.DataFrame(rows)
    short = {"shdb": "SHDB-AF", "cpsc": "CPSC-2021", "afdb": "AFDB"}
    d["lab"] = d.cohort.map(short)
    d = d[d.cohort.isin(["shdb", "cpsc", "afdb"])].sort_values("patients", ascending=False)
    col = {"SHDB-AF": "#0072B2", "CPSC-2021": "#009E73", "AFDB": "#CC79A7"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), layout="constrained", gridspec_kw=dict(wspace=0.1))

    ax = axes[0]
    x = np.arange(len(d))
    ax.bar(x - 0.19, d.f1_random, width=0.38, color=[col[l] for l in d.lab], alpha=0.42, edgecolor="none")
    ax.bar(x + 0.19, d.f1_grouped, width=0.38, color=[col[l] for l in d.lab], edgecolor="none")
    for i, r in enumerate(d.itertuples()):
        ax.text(i, min(r.f1_random, r.f1_grouped) - 0.03, f"Δ {r.f1_inflation:+.3f}", ha="center", fontsize=5.8)
    ax.set_xticks(x); ax.set_xticklabels(d.lab, rotation=20, ha="right", fontsize=6.5)
    ax.set_ylim(0.78, 1.0); ax.set_ylabel("window F1")
    ax.set_title(r"$\mathbf{a}$   " + "Same windows, two split policies", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#888888", alpha=0.42, label="window-random split"), Patch(color="#555555", label="patient-grouped split")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=5.6, handlelength=0.9,
              columnspacing=0.8)

    ax = axes[1]
    for i, r in enumerate(d.itertuples()):
        v = np.asarray(r.f1opt_thr_folds, float)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=18, color=col[r.lab], edgecolor="k",
                   linewidth=0.25, zorder=3)
        ax.plot([i - 0.22, i + 0.22], [v.min(), v.min()], color=col[r.lab], lw=0.6, ls=":")
        ax.plot([i - 0.22, i + 0.22], [v.max(), v.max()], color=col[r.lab], lw=0.6, ls=":")
    ax.set_xticks(range(len(d))); ax.set_xticklabels(d.lab, rotation=20, ha="right", fontsize=6.5)
    ax.set_ylabel("F1-optimal threshold per fold"); ax.set_ylim(0, 1)
    ax.set_title(r"$\mathbf{b}$   " + "Where the chosen threshold lands", loc="left")

    ax = axes[2]
    rule_map = [("rule::fixed 0.5", "threshold 0.5"), ("rule::fixed 0.5 + 60 s", "0.5 + 60 s"),
                ("rule::F1-optimal threshold", "F1-optimal threshold")]
    order = list(d.cohort)
    byc = {r["cohort"]: r for r in rows}
    cols = ["#8C8C8C", "#E69F00", "#56B4E9"]
    for j, (k, lab) in enumerate(rule_map):
        fa = [byc[c][k]["fa24"] for c in order]; mi = [byc[c][k]["miss"] for c in order]
        xs = np.arange(len(order)) + (j - 1) * 0.27
        ax.bar(xs, fa, width=0.25, color=cols[j], label=lab)
        for x, f_, m_ in zip(xs, fa, mi):
            ax.text(x, f_ + 1.2, f"{m_:.2f}", ha="center", fontsize=5.0, rotation=90, va="bottom")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(list(d.lab), rotation=20, ha="right", fontsize=6.5)
    ax.set_ylabel("false alerts per 24 h"); ax.set_ylim(0, 75)
    ax.set_title(r"$\mathbf{c}$   " + "One probability stream, three rules", loc="left")
    ax.text(0.99, 0.97, "numbers: patient-level miss rate", transform=ax.transAxes, ha="right", va="top", fontsize=5.4,
            color="#444444")
    ax.legend(frameon=False, ncol=2, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              handlelength=0.9, columnspacing=0.8)
    save(fig, "fig_unit")



# ---------------------------------------------------------------- figure: framework
def fig_framework():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
    bands = [
        ("1  Evaluation unit", "which patients enter training?", "window-random vs patient-grouped folds",
         "the same model scores window F1 0.90–0.97 or 0.83–0.94;\nsensitivity is overstated by up to 0.09", "#0072B2"),
        ("2  Site", "does the fitted rule travel?", "shape and threshold fitted elsewhere, applied here",
         "with a rule fitted on IRIDIA-AF, external sites can promise\nonly α 0.20–0.25 (0.05–0.10 where rules were fitted)", "#009E73"),
        ("3  Decision layer", "what does the rule promise?", "eight published definitions, one probability stream",
         "0.00–0.34 of qualifying episodes missed and 0–54 false\nalerts a day for the same classifier", "#A6761D"),
    ]
    for i, (title, q, what, cons, c) in enumerate(bands):
        y = 37.5 - i * 14.6
        ax.add_patch(FancyBboxPatch((1, y - 5.4), 98, 11.0, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    fc=c, alpha=0.06, ec=c, lw=0.9))
        ax.add_patch(FancyBboxPatch((2.4, y - 4.3), 20.0, 9.0, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=c, alpha=0.15, ec="none"))
        ax.text(12.4, y + 1.5, title, ha="center", va="center", fontsize=7.2, color=c, weight="bold")
        ax.text(12.4, y - 2.0, q, ha="center", va="center", fontsize=5.9, color="#333333", style="italic")
        ax.text(24.5, y, what, ha="left", va="center", fontsize=6.3, color="#222222")
        ax.add_patch(FancyArrowPatch((57.5, y), (61.0, y), arrowstyle="-|>", mutation_scale=8, color=c, lw=0.9))
        ax.text(62.0, y, cons, ha="left", va="center", fontsize=6.1, color="#111111", linespacing=1.35)
    ax.text(1, 47.5, "A monitoring study fixes two layers and varies the third; the layer it fixes decides what its numbers mean",
            fontsize=6.5, color="#333333")
    ax.text(50, 1.6, "Each row varies one layer with the other two held fixed.", ha="center", fontsize=6.0,
            color="#555555", style="italic")
    save(fig, "fig_framework")


# ---------------------------------------------------------------- figure: scale
def fig_scale():
    s = pd.read_csv(NP / "icentia_scale/results/calibration_size_summary.csv")
    p = pd.read_csv(NP / "icentia_scale/results/prevalence.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), layout="constrained", gridspec_kw=dict(wspace=0.08))
    rc = s[s.rule.str.startswith("RC-TAD")]; cr = s[s.rule.str.startswith("CRC")]
    ax = axes[0]
    x = np.arange(len(rc))
    ax.plot(x, 100 * rc.abstain_prob, "-o", color=C["rc"], ms=4, lw=1.3, label="RC-TAD")
    ax.plot(x, 100 * cr.abstain_prob, "-s", color=C["crc60"], ms=4, lw=1.3, label="threshold only (CRC + 60 s)")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(v)}" for v in rc.n_cal_af])
    ax.set_xlabel("patients with AF in the service's reported records")
    ax.set_ylabel("share of services that cannot set a threshold (%)")
    ax.set_title(r"$\mathbf{a}$   " + "When the promise cannot be made", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(-4, 90)

    ax = axes[1]
    ax.plot(x, rc.median_fa24, "-o", color=C["rc"], ms=4, lw=1.3)
    ax.fill_between(x, rc.fa24_q10, rc.fa24_q90, color=C["rc"], alpha=0.15, lw=0)
    ax.plot(x, cr.median_fa24, "-s", color=C["crc60"], ms=4, lw=1.3)
    ax.fill_between(x, cr.fa24_q10, cr.fa24_q90, color=C["crc60"], alpha=0.13, lw=0)
    ax.axhline(10, color="k", lw=0.6, ls=(0, (3, 2))); ax.text(0.02, 11.5, "10 per day", fontsize=5.8)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{int(v)}" for v in rc.n_cal_af])
    ax.set_xlabel("patients with AF in reported records")
    ax.set_ylabel("false alerts per 24 h at the calibrated rule")
    ax.set_title(r"$\mathbf{b}$   " + "The alert load that comes with it", loc="left")
    ax.annotate("RC-TAD", (x[-2], rc.median_fa24.iloc[-2]), xytext=(0, 6), textcoords="offset points", fontsize=6, color=C["rc"])
    ax.annotate("threshold only", (x[-2], cr.median_fa24.iloc[-2]), xytext=(0, 6), textcoords="offset points", fontsize=6, color=C["crc60"])

    ax = axes[2]
    ax.plot(100 * p.prevalence, p.alert_ppv, "-o", color="#CC79A7", ms=4, lw=1.3)
    ax.set_xlabel("AF prevalence in the monitored population (%)")
    ax.set_ylabel("share of alerts that are true AF")
    ax.set_title(r"$\mathbf{c}$   " + "What an alert means to a screener", loc="left")
    ax.set_ylim(0, 0.9)
    for i in (0, 2, 4):
        ax.annotate(f"{p.alert_ppv.iloc[i]:.2f}", (100 * p.prevalence.iloc[i], p.alert_ppv.iloc[i]),
                    xytext=(4, -8), textcoords="offset points", fontsize=5.8)
    save(fig, "fig_scale")


# ---------------------------------------------------------------- figure: audit
def fig_audit():
    dfs = [pd.read_csv(f) for f in glob.glob(str(NP / "audit/audit_*.csv")) if "patients" not in f]
    d = pd.concat(dfs)
    rules = ["ESC 30 s", "60-s convention", "ICM 2 min", "Device 6 min", "Apple 5-of-6", "Fitbit 11/11",
             "Window conformal", "Window-F1"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), layout="constrained", gridspec_kw=dict(wspace=0.06))
    for ax, (col, title, fmt, cmap) in zip(axes, [("qual_patient_miss_rate", r"$\mathbf{a}$   Missed episodes the definition was designed to catch", "{:.2f}", "Blues"),
                                                  ("fa24_mean", r"$\mathbf{b}$   False alerts per 24 h", "{:.1f}", "Oranges")]):
        m = np.full((len(rules), 5), np.nan)
        for i, r in enumerate(rules):
            for j, c in enumerate(ORDER):
                v = d[(d.stream == "rr_hgb") & (d.rule == r) & (d.dataset == c)][col]
                if len(v):
                    m[i, j] = float(v.iloc[0])
        im = ax.imshow(m, cmap=cmap, aspect="auto", vmin=np.nanmin(m), vmax=np.nanmax(m))
        for i in range(len(rules)):
            for j in range(5):
                if np.isfinite(m[i, j]):
                    ax.text(j, i, fmt.format(m[i, j]).replace("nan", ""), ha="center", va="center", fontsize=5.8,
                            color="white" if m[i, j] > np.nanmax(m) * 0.62 else "black")
        ax.set_xticks(range(5)); ax.set_xticklabels([c.upper().replace("IRIDIA", "IRIDIA").replace("LTAFDB", "LTAFDB")
                                                     for c in ORDER], rotation=30, ha="right", fontsize=6)
        ax.set_yticks(range(len(rules))); ax.set_yticklabels(rules if ax is axes[0] else [""] * len(rules), fontsize=6)
        ax.set_title(title, loc="left", fontsize=7.6)
        ax.set_xticks(np.arange(-.5, 5, 1), minor=True); ax.set_yticks(np.arange(-.5, len(rules), 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.8); ax.tick_params(which="minor", length=0)
    save(fig, "fig_audit")


if __name__ == "__main__":
    import sys
    for w in sys.argv[1:] or ["framework", "unit", "site", "scale", "audit"]:
        {"framework": fig_framework, "unit": fig_unit, "site": fig_site, "scale": fig_scale, "audit": fig_audit}[w]()
