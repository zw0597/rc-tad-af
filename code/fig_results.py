#!/usr/bin/env python3
"""Result figures for the RC-TAD manuscript (vector PDF + PNG previews)."""
from __future__ import annotations
import os

import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import load

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
ROOT = Path(os.environ.get("AF66_WORK", "."))
RUNS, FIGS = ROOT / "runs", ROOT / "figs"
COL = {"Fixed 0.5": "#8C8C8C", "Fixed 0.5 + 60 s": "#E69F00", "Window-F1 threshold": "#56B4E9",
       "Empirical constraint": "#CC79A7", "CRC threshold only": "#009E73", "RC-TAD": "#0072B2",
       "RC-TAD-HP": "#000000", "LTT full grid": "#5A5A5A", "HMM-Viterbi": "#7B3294", "CRC + 60 s": "#A6761D",
       "Empirical (dev shape)": "#E7298A"}
MARK = {"Fixed 0.5": "o", "Fixed 0.5 + 60 s": "s", "Window-F1 threshold": "^", "Empirical constraint": "D",
        "CRC threshold only": "v", "RC-TAD": "*", "RC-TAD-HP": "P", "LTT full grid": "X", "HMM-Viterbi": "h",
        "CRC + 60 s": "<", "Empirical (dev shape)": "d"}
DS = {"iridia": "IRIDIA-AF", "ltafdb": "LTAFDB"}
ST = {"ecgfounder": "ECGFounder", "rr_hgb": "RR/HRV-HGB"}
ALPHA = 0.10


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def abstained(ds, stream, rule):
    log = pd.read_csv(RUNS / f"decoder_{ds}" / "selection_log.csv")
    st = log[(log.stream == stream) & (log.rule == rule)]["status"]
    return int((st == "abstain").sum())


# ---------------------------------------------------------------- Fig 4 main
def fig_main():
    rules = ["Fixed 0.5", "Fixed 0.5 + 60 s", "Window-F1 threshold", "HMM-Viterbi", "Empirical constraint", "CRC + 60 s", "RC-TAD"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for r, ds in enumerate(["iridia", "ltafdb"]):
        summ = pd.read_csv(RUNS / f"decoder_{ds}" / "summary.csv")
        for c, stream in enumerate(["ecgfounder", "rr_hgb"]):
            ax = axes[r, c]
            s = summ[summ.stream == stream].set_index("rule")
            for rule in rules:
                x, y = s.loc[rule, "fa24_mean"], s.loc[rule, "patient_miss_rate"]
                xe = [[x - s.loc[rule, "fa24_mean_lo"]], [s.loc[rule, "fa24_mean_hi"] - x]]
                ye = [[y - s.loc[rule, "patient_miss_rate_lo"]], [s.loc[rule, "patient_miss_rate_hi"] - y]]
                ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=MARK[rule], color=COL[rule], ms=9 if rule == "RC-TAD" else 5.5,
                            elinewidth=0.8, capsize=1.5, label=rule, zorder=3 if rule == "RC-TAD" else 2)
            ax.axhline(ALPHA, ls="--", lw=0.9, color="#B22222")
            ax.text(0.98, ALPHA + 0.004, r"$\alpha=0.10$", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    color="#B22222", fontsize=7)
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlabel("Mean false alerts per 24 h (log scale)")
            ax.set_ylabel("Per-patient episode miss rate")
            ax.set_title(f"({'abcd'[2 * r + c]}) {DS[ds]}, {ST[stream]}", loc="left")
            ax.set_ylim(-0.005, 0.2)
            ax.grid(alpha=0.25, lw=0.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03), handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig4_main_tradeoff")


# ------------------------------------------------------------ Fig 5 validity
def fig_validity():
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.9))
    rules = ["Empirical constraint", "Empirical (dev shape)", "RC-TAD", "RC-TAD-HP", "LTT full grid"]
    short = {"Empirical constraint": "Emp.", "Empirical (dev shape)": "Emp.(s*)", "RC-TAD": "RC-TAD", "RC-TAD-HP": "HP",
             "LTT full grid": "LTT"}
    i = 0
    for ds in ["iridia", "ltafdb"]:
        for stream in ["ecgfounder", "rr_hgb"]:
            v = pd.read_csv(RUNS / f"decoder_{ds}" / f"validity_pop_{stream}.csv")
            nmax = int(v[v.rule == "LTT full grid"].n_cal.iloc[0])
            big = v[v.n_cal == nmax]
            ax = axes[0, i]
            data = [big[big.rule == k]["true_risk"].to_numpy() for k in rules]
            bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=0.8))
            for patch, k in zip(bp["boxes"], rules):
                patch.set_facecolor(COL[k]); patch.set_alpha(0.55)
            ax.scatter(range(1, len(rules) + 1), [d.mean() for d in data], marker="o", color="white", edgecolor="k", s=14, zorder=4)
            ax.axhline(ALPHA, ls="--", lw=0.9, color="#B22222")
            ax.set_xticks(range(1, len(rules) + 1)); ax.set_xticklabels([short[k] for k in rules], fontsize=5.8, rotation=40, ha="right")
            viol = [np.mean(d > ALPHA) for d in data]
            ab = [np.mean(big[big.rule == k]["status"] == "abstain") for k in rules]
            sub = "P(R>α): " + " / ".join(f"{x:.0%}" for x in viol)
            if max(ab) > 0.005:
                sub += "\nabstain: " + " / ".join(f"{x:.0%}" for x in ab)
            ax.set_title(f"({'abcd'[i]}) {DS[ds]}, {ST[stream]}\nn = {nmax}", loc="left", fontsize=7.5)
            ax.text(0.5, -0.30, sub, transform=ax.transAxes, ha="center", va="top", fontsize=5.8)
            if i == 0:
                ax.set_ylabel("True risk of selected rule")
            ax2 = axes[1, i]
            for k in ["Empirical constraint", "Empirical (dev shape)", "RC-TAD"]:
                g = v[v.rule == k].groupby("n_cal")
                mr = g["true_risk"].mean()
                ax2.plot(mr.index, mr.values, marker=MARK[k], color=COL[k], ms=4, lw=1.1, label=short[k] if k != "RC-TAD" else "RC-TAD")
                if k == "RC-TAD":
                    abst = g["status"].apply(lambda s: np.mean(s == "abstain"))
                    ax2.bar(abst.index, abst.values * 0.1, width=3.5, color=COL[k], alpha=0.2, label="RC-TAD abstention (×0.1)")
            ax2.axhline(ALPHA, ls="--", lw=0.9, color="#B22222")
            ax2.set_xlabel("Calibration patients n")
            ax2.set_ylim(0, 0.17)
            ax2.set_title(f"({'efgh'[i]}) mean true risk vs n", loc="left", fontsize=7.5)
            if i == 0:
                ax2.set_ylabel("Mean true risk")
            if i == 3:
                ax2.legend(loc="upper left", frameon=False, fontsize=5.4, ncol=2, columnspacing=0.8, handlelength=1.4)
            i += 1
    fig.tight_layout(h_pad=3.0)
    save(fig, "fig5_validity")


# ---------------------------------------------------------- Fig 6 frontier
def fig_frontier():
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.6))
    i = 0
    for ds in ["iridia", "ltafdb"]:
        for stream in ["ecgfounder", "rr_hgb"]:
            sw = pd.read_csv(RUNS / f"decoder_{ds}" / f"alpha_sweep_{stream}.csv")
            ax = axes[0, i]
            for k in ["Empirical constraint", "RC-TAD"]:
                d = sw[sw.rule == k].sort_values("alpha")
                ok = d[d.abstain_folds == 0]
                ax.plot(ok.alpha, ok.patient_miss_rate, marker=MARK[k], color=COL[k], ms=4, lw=1.1, label=k)
                for j, (_, b) in enumerate(d[d.abstain_folds > 0].iterrows()):
                    ax.text(0.04, 0.005 + 0.022 * j, f"α={b.alpha:g}: abstain {int(b.abstain_folds)}/5", fontsize=5.5,
                            ha="left", va="bottom", color=COL[k])
            ax.plot([0.04, 0.31], [0.04, 0.31], ls="--", color="#B22222", lw=0.8, label="miss rate = α")
            ax.set_xlabel("Target α"); ax.set_ylim(-0.01, 0.32)
            ax.set_title(f"({'abcd'[i]}) {DS[ds]}\n{ST[stream]}", loc="left", fontsize=7.5)
            ax.grid(alpha=0.25, lw=0.5)
            ax2 = axes[1, i]
            d = sw[(sw.rule == "RC-TAD") & (sw.abstain_folds == 0)].sort_values("alpha").drop_duplicates("patient_miss_rate")
            ax2.plot(d.patient_miss_rate, d.fa24_mean, marker="*", color=COL["RC-TAD"], ms=6, lw=1.1, label="mean FA/24 h")
            ax2.plot(d.patient_miss_rate, d.fa24_cvar90, marker="o", color=COL["RC-TAD"], ms=3, lw=0.9, ls=":", label="CVaR$_{0.9}$")
            for _, row in d.iterrows():
                if row.alpha not in (d.alpha.min(), 0.10):
                    continue
                ax2.annotate(f"α={row.alpha:g}", (row.patient_miss_rate, row.fa24_mean), fontsize=5.5, xytext=(2, -7),
                             textcoords="offset points")
            ax2.set_yscale("log"); ax2.set_xlabel("Held-out miss rate")
            ax2.set_title(f"({'efgh'[i]}) alert-load frontier", loc="left", fontsize=7.5)
            ax2.grid(alpha=0.25, lw=0.5)
            i += 1
    axes[0, 0].set_ylabel("Held-out miss rate")
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=5.8)
    axes[1, 0].set_ylabel("False alerts per 24 h")
    axes[1, 0].legend(frameon=False, fontsize=5.8, loc="center left")
    fig.tight_layout()
    save(fig, "fig6_alpha_sweep")


# ------------------------------------------------------- Fig 8 patient tail
def fig_tail():
    rules = ["Fixed 0.5", "Fixed 0.5 + 60 s", "HMM-Viterbi", "RC-TAD"]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=False)
    i = 0
    for ds in ["iridia", "ltafdb"]:
        for stream in ["ecgfounder", "rr_hgb"]:
            ax = axes[i]
            for k in rules:
                p = pd.read_csv(RUNS / f"decoder_{ds}" / f"patients_{stream}_{k.replace(' ', '_')}.csv")
                v = np.sort(p.fa24.to_numpy())[::-1]
                ax.step(np.arange(1, len(v) + 1) / len(v) * 100, v + 0.1, where="post", color=COL[k], lw=1.3 if k == "RC-TAD" else 1.0, label=k)
            ax.set_yscale("log")
            ax.axhline(10.1, ls=":", color="#B22222", lw=0.8)
            ax.set_xlim(0, 40)
            ax.set_xlabel("Most-alerted patients (%)")
            ax.set_title(f"({'abcd'[i]}) {DS[ds]}\n{ST[stream]}", loc="left")
            ax.grid(alpha=0.25, lw=0.5)
            i += 1
    axes[0].set_ylabel("False alerts per 24 h (+0.1)")
    axes[0].legend(frameon=False, fontsize=6, loc="upper right")
    fig.tight_layout()
    save(fig, "fig8_patient_tail")


# ------------------------------------------------------- Fig 2 timeline
def fig_timeline(ds="iridia", stream="ecgfounder"):
    frame, tl = load(ds)
    log = pd.read_csv(RUNS / f"decoder_{ds}" / "selection_log.csv")
    log = log[log.stream == stream]
    pf = pd.read_csv(RUNS / f"decoder_{ds}" / f"patients_{stream}_Fixed_0.5.csv", dtype={"patient": str})
    pr = pd.read_csv(RUNS / f"decoder_{ds}" / f"patients_{stream}_RC-TAD.csv", dtype={"patient": str})
    m = pf.merge(pr, on="patient", suffixes=("_f", "_r"))
    m = m[(m.n_ep_f >= 2) & (m.missed_r == m.missed_f) & (m.n_false_r <= 2) & (m.n_false_f.between(8, 40))
          & (m.obs_h_f <= 30)]
    patient = m.sort_values("n_false_f", ascending=False).patient.iloc[0]
    g = frame[frame.patient_id.astype(str) == patient]
    idx = g.index.to_numpy()
    k = int(g.fold.iloc[0])
    p = frame[f"{stream}__out"].to_numpy(float)
    rules = {}
    for rule in ["Fixed 0.5", "Fixed 0.5 + 60 s", "RC-TAD"]:
        row = log[(log.rule == rule) & (log.fold == k)].iloc[0]
        shp = ast.literal_eval(row["shape"])
        stream_p = p
        if shp[0] == "HMM":
            hm = pd.read_parquet(RUNS / f"streams_{ds}_hmm.parquet", columns=["window_id", f"{stream}__out"])
            stream_p = frame[["window_id"]].merge(hm, on="window_id", how="left")[f"{stream}__out"].to_numpy(float)
            shp = shp[1:]
        mask = al.decode(np.nan_to_num(stream_p), float(row["lambda"]), shp, tl)
        rules[f"{rule}  (λ={row['lambda']:.3g})"] = (mask[idx], rule)
    hours = np.r_[0, np.cumsum((g.end_sec - g.start_sec).to_numpy())[:-1]] / 3600
    fig, axes = plt.subplots(2 + len(rules), 1, figsize=(7.2, 3.6), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 0.5] + [0.5] * len(rules)})
    axes[0].plot(hours, p[idx], lw=0.5, color="#444444")
    axes[0].set_ylabel("p(AF)")
    axes[0].set_title(f"{DS[ds]} {patient} ({ST[stream]} stream, held-out fold {k})", loc="left")
    axes[0].set_ylim(-0.02, 1.02)
    ref = g.true_fraction.to_numpy() > 0
    axes[1].fill_between(hours, 0, ref, step="post", color="#B22222", alpha=0.8, lw=0)
    axes[1].set_yticks([]); axes[1].set_ylabel("Ref.", rotation=0, ha="right", va="center")
    for ax, (name, (mask, rule)) in zip(axes[2:], rules.items()):
        ax.fill_between(hours, 0, mask, step="post", color=COL[rule], alpha=0.85, lw=0)
        starts, ends = al.runs_with_breaks(mask, np.r_[True, np.zeros(len(mask) - 1, bool)])
        cs = np.r_[0, np.cumsum(ref)]
        nfa = int(np.sum((cs[ends] - cs[starts]) == 0))
        ax.set_yticks([])
        ax.text(1.005, 0.5, f"{len(starts)} alerts\n{nfa} false", transform=ax.transAxes, fontsize=6.3, va="center")
        ax.set_ylabel(name.split("  ")[0], rotation=0, ha="right", va="center", fontsize=6.8)
    axes[-1].set_xlabel("Time (h)")
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
    fig.tight_layout(h_pad=0.2)
    save(fig, "fig2_timeline_example")
    return patient


# --------------------------------------------------------- Fig 3 leakage
def fig_leakage():
    rows = [("IRIDIA-AF", "Linear", 0.9594, 0.9800, 0.0205, 0.0103, 0.0366, 0.0360, 0.0174, 0.0652),
            ("IRIDIA-AF", "MLP", 0.9728, 0.9888, 0.0160, 0.0084, 0.0266, 0.0238, 0.0095, 0.0416),
            ("Icentia11k", "Linear", 0.8126, 0.9587, 0.1461, 0.0746, 0.2394, 0.2180, 0.1016, 0.3308),
            ("Icentia11k", "MLP", 0.8755, 0.9825, 0.1070, 0.0496, 0.1891, 0.1527, 0.0479, 0.2728)]
    d = pd.DataFrame(rows, columns=["ds", "probe", "f1p", "f1w", "df1", "df1l", "df1h", "dsen", "dsenl", "dsenh"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    lab = [f"{a.replace('-AF', '').replace('11k', '')}\n{b}" for a, b in zip(d.ds, d.probe)]
    x = np.arange(4)
    for ax, (col, lo, hi, title) in zip(axes[:2], [("df1", "df1l", "df1h", "(a) ΔF1 (window-random − patient)"),
                                                   ("dsen", "dsenl", "dsenh", "(b) ΔSensitivity")]):
        ax.bar(x, d[col], color=["#56B4E9", "#0072B2", "#E69F00", "#D55E00"], width=0.6)
        ax.errorbar(x, d[col], yerr=[d[col] - d[lo], d[hi] - d[col]], fmt="none", color="k", lw=0.8, capsize=2)
        ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.3)
        ax.set_title(title, loc="left"); ax.axhline(0, color="k", lw=0.6)
    ax = axes[2]
    for i, row in d.iterrows():
        ax.plot([0, 1], [row.f1p, row.f1w], marker="o", color=["#56B4E9", "#0072B2", "#E69F00", "#D55E00"][i], lw=1.2,
                label=lab[i].replace("\n", " "))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["patient-grouped", "window-random"])
    ax.set_ylabel("F1"); ax.set_title("(c) Same windows, two split policies", loc="left")
    ax.legend(frameon=False, fontsize=5.8, loc="lower right")
    fig.tight_layout()
    save(fig, "fig3_leakage")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["main", "validity", "frontier", "tail", "timeline", "leakage"]
    if "leakage" in which: fig_leakage()
    if "main" in which: fig_main()
    if "frontier" in which: fig_frontier()
    if "tail" in which: fig_tail()
    if "validity" in which: fig_validity()
    if "timeline" in which: print("timeline patient", fig_timeline())
