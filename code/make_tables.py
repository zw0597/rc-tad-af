#!/usr/bin/env python3
"""LaTeX tables for the RC-TAD manuscript, generated from run outputs."""
from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path(os.environ.get("AF66_WORK", ".")) / "runs"
OUT = Path(os.environ.get("AF66_WORK", ".")) / "paper"
DS = {"iridia": "IRIDIA-AF", "ltafdb": "LTAFDB"}
ST = {"ecgfounder": "ECGFounder", "rr_hgb": "RR/HRV-HGB"}
MAIN = ["Fixed 0.5", "Fixed 0.5 + 60 s", "Window-F1 threshold", "HMM-Viterbi", "Empirical constraint",
        "CRC + 60 s", "RC-TAD"]


def ci(row, k, f="{:.3f}", scale=1.0):
    return f"{f.format(row[k] * scale)} [{f.format(row[k + '_lo'] * scale)}, {f.format(row[k + '_hi'] * scale)}]"


def main_table():
    lines = [r"\begin{sidewaystable}", r"\centering\linespread{1}\selectfont",
             r"\caption{Held-out patient-level alert endpoints under nested patient-disjoint evaluation "
             r"($\alpha=0.10$). Miss rate is the per-patient episode miss rate (the controlled risk); FA/24\,h "
             r"is false alerts per 24\,h; CVaR$_{0.9}$ is the mean FA/24\,h of the most-alerted 10\% of "
             r"patients; $>$10 is the percentage of patients with more than 10 FA/24\,h; FA time is the false-alarm time, i.e., non-AF time "
             r"inside alerts (min/24\,h); MAE is the absolute error of patient AF burden. Brackets are 95\% "
             r"patient-cluster bootstrap intervals. Rules that violate the target ($\text{miss rate}>\alpha$) "
             r"are marked $^{\dagger}$; the lowest alert load among rules meeting the target is in bold.}",
             r"\label{tab:main}", r"\scriptsize", r"\setlength{\tabcolsep}{3.6pt}", r"\renewcommand{\arraystretch}{1.07}",
             r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
             r"Cohort / stream & Rule & Miss rate & Ep. Sen & Ep. PPV & FA/24\,h & CVaR$_{0.9}$ & $>$10 (\%) & FA time / MAE \\",
             r"\midrule"]
    for ds in ["iridia", "ltafdb"]:
        summ = pd.read_csv(RUNS / f"decoder_{ds}" / "summary.csv")
        for stream in ["ecgfounder", "rr_hgb"]:
            s = summ[summ.stream == stream].set_index("rule")
            ok = [r for r in MAIN if s.loc[r, "patient_miss_rate"] <= 0.10]
            best_fa = min(s.loc[r, "fa24_mean"] for r in ok)
            best_cv = min(s.loc[r, "fa24_cvar90"] for r in ok)
            for i, rule in enumerate(MAIN):
                r = s.loc[rule]
                lab = f"{DS[ds]} / {ST[stream]}" if i == 0 else ""
                dag = r"$^{\dagger}$" if r["patient_miss_rate"] > 0.10 else ""
                fa = f"{r['fa24_mean']:.2f} [{r['fa24_mean_lo']:.2f}, {r['fa24_mean_hi']:.2f}]"
                if abs(r["fa24_mean"] - best_fa) < 1e-12 and not dag:
                    fa = r"\textbf{" + fa + "}"
                cv = f"{r['fa24_cvar90']:.1f}"
                if abs(r["fa24_cvar90"] - best_cv) < 1e-12 and not dag:
                    cv = r"\textbf{" + cv + "}"
                name = rule.replace("RC-TAD (mean objective)", "RC-TAD ($w=0$)")
                if rule == "RC-TAD":
                    name = r"\textbf{RC-TAD}"
                lines.append(f"{lab} & {name}{dag} & {r['patient_miss_rate']:.4f} [{r['patient_miss_rate_lo']:.3f}, {r['patient_miss_rate_hi']:.3f}] & {r['episode_sensitivity']:.3f} & "
                             f"{r['episode_ppv']:.3f} & {fa} & {cv} & {100 * r['frac_fa24_gt10']:.1f} & "
                             f"{r['fp_min24']:.1f} / {r['burden_mae']:.3f} \\\\")
            lines.append(r"\midrule" if not (ds == "ltafdb" and stream == "rr_hgb") else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{sidewaystable}"]
    (OUT / "tab_main.tex").write_text("\n".join(lines) + "\n")


def paired_table():
    lines = [r"\begin{table}[!htbp]", r"\centering\linespread{1}\selectfont",
             r"\caption{Paired differences (RC-TAD minus comparator) on the same held-out patients, with 95\% "
             r"patient-cluster bootstrap intervals. Negative FA and CVaR differences favour RC-TAD.}",
             r"\label{tab:paired}", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
             r"Cohort / stream & Comparator & $\Delta$ miss rate & $\Delta$ FA/24\,h & $\Delta$ CVaR$_{0.9}$ \\", r"\midrule"]
    for ds in ["iridia", "ltafdb"]:
        d = pd.read_csv(RUNS / f"decoder_{ds}" / "paired_vs_rctad.csv")
        for stream in ["ecgfounder", "rr_hgb"]:
            dd = d[d.stream == stream].set_index("rule")
            for i, comp in enumerate(["Fixed 0.5", "Fixed 0.5 + 60 s", "HMM-Viterbi", "CRC + 60 s"]):
                r = dd.loc[comp]
                lab = f"{DS[ds]} / {ST[stream]}" if i == 0 else ""

                def f(k, fmt="{:+.3f}"):
                    return f"{fmt.format(r['d_' + k])} [{fmt.format(r['d_' + k + '_lo'])}, {fmt.format(r['d_' + k + '_hi'])}]"
                lines.append(f"{lab} & {comp} & {f('patient_miss_rate')} & {f('fa24_mean', '{:+.2f}')} & {f('fa24_cvar90', '{:+.1f}')} \\\\")
            lines.append(r"\midrule" if not (ds == "ltafdb" and stream == "rr_hgb") else r"\bottomrule")
    lines += [r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_paired.tex").write_text("\n".join(lines) + "\n")


def strict_table():
    rules = ["CRC threshold only", "RC-TAD (no smoothing)", "RC-TAD (mean objective)", "RC-TAD (split)",
             "RC-TAD-HP", "LTT full grid", "RC-TAD"]
    names = {"RC-TAD (mean objective)": "RC-TAD ($w=0$)", "RC-TAD": r"\textbf{RC-TAD}"}
    lines = [r"\begin{table}[!htbp]", r"\centering\linespread{1}\selectfont",
             r"\caption{Ablations and guarantee variants ($\alpha=\delta=0.10$, nested held-out patients). "
             r"Adm.\ is the number of outer folds in which an informative rule ($\hat\lambda>0$) was "
             r"admissible; in the other folds the procedure abstains (always-on fallback) and endpoints are "
             r"reported over the folds with an admissible rule only. Rules with $\hat\lambda=0.002$ (smallest grid value) count as "
             r"admissible but are close to always-on for unsmoothed streams; FA time (false-alarm time: non-AF minutes inside alerts "
             r"per 24\,h) identifies them. Shape: $(h,\Delta,g,d)$ selected in most folds.}",
             r"\label{tab:strict}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             r"Cohort / stream & Variant & Adm. & Miss rate & FA/24\,h & CVaR$_{0.9}$ & FA time & Shape \\", r"\midrule"]
    for ds in ["iridia", "ltafdb"]:
        log = pd.read_csv(RUNS / f"decoder_{ds}" / "selection_log.csv")
        for stream in ["ecgfounder", "rr_hgb"]:
            for i, rule in enumerate(rules):
                lg = log[(log.stream == stream) & (log.rule == rule)]
                cert_folds = lg[lg.status != "abstain"].fold.tolist()
                p = pd.read_csv(RUNS / f"decoder_{ds}" / f"patients_{stream}_{rule.replace(' ', '_')}.csv")
                p = p[p.fold.isin(cert_folds)]
                lab = f"{DS[ds]} / {ST[stream]}" if i == 0 else ""
                shp = lg[lg.status != "abstain"]["shape"]
                shp = shp.mode().iloc[0] if len(shp) else "--"
                shp = shp.replace("'HMM', ", "HMM, ").replace("(", "").replace(")", "")
                if not shp.startswith("HMM") and shp != "--":
                    shp = "none, " + shp
                if len(p):
                    fa = p.fa24.to_numpy(); k = max(1, int(np.ceil(0.1 * len(fa))))
                    vals = (f"{np.nanmean(p.miss_rate):.3f} & {fa.mean():.2f} & {np.mean(np.sort(fa)[-k:]):.1f} & "
                            f"{p.fp_min24.mean():.1f}")
                else:
                    vals = "-- & -- & -- & --"
                lines.append(f"{lab} & {names.get(rule, rule)} & {len(cert_folds)}/5 & {vals} & {shp} \\\\")
            lines.append(r"\midrule" if not (ds == "ltafdb" and stream == "rr_hgb") else r"\bottomrule")
    lines += [r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_strict.tex").write_text("\n".join(lines) + "\n")


def window_table():
    rep = {ds: json.loads((RUNS / f"decoder_{ds}" / "report.json").read_text()) for ds in ["iridia", "ltafdb"]}
    rows = []
    for ds in ["iridia", "ltafdb"]:
        for stream in ["ecgfounder", "rr_hgb"]:
            w = rep[ds]["streams"][stream]["window"]
            rows.append((DS[ds], ST[stream] + r"$^{\ast}$", f"{w['auroc']:.4f} [{w['auroc_lo']:.4f}, {w['auroc_hi']:.4f}]",
                         f"{w['auprc']:.4f}", f"{w['brier']:.4f}", f"{w['sen@0.5']:.4f}", f"{w['spe@0.5']:.4f}"))
    (OUT / "window_rows.json").write_text(json.dumps(rows, indent=1))
    return rows


PUB = [("RC-TAD", r"\textbf{RC-TAD} (this work)"),
       ("Window conformal (local)", r"Local window-level conformal \citep{Abbasi2026Conformal}"),
       ("Fitbit IHRD (30 min)", r"Fitbit IHRD, 11 tachograms \citep{Lubitz2022Fitbit}"),
       ("Apple 5-of-6", r"Apple 5-of-6 confirmation \citep{Perez2019}"),
       ("ILR 2-min rule", r"Implantable-monitor 2-min rule \citep{Sarkar2008ILR}"),
       ("Fitbit IHRD (30 min) + CRC", r"\quad Fitbit rule, CRC-calibrated"),
       ("Apple 5-of-6 + CRC", r"\quad Apple rule, CRC-calibrated"),
       ("ILR 2-min rule + CRC", r"\quad Implantable-monitor rule, CRC-calibrated")]


def published_table():
    lines = [r"\begin{table}[!htbp]", r"\centering\linespread{1}\selectfont",
             r"\caption{Comparison with alerting rules from other groups' studies, applied to the same nested held-out "
             r"probability streams ($\alpha=0.10$). Wearable and implantable-monitor rules are adapted from "
             r"photoplethysmography tachograms or RR evaluation periods to 30-s ECG windows (Section~\ref{sec:rules}); "
             r"the local conformal rule calibrates a window-level AF sensitivity of at least $1-\alpha$ on the same "
             r"tuning patients as RC-TAD; CRC-calibrated versions use the same local procedure as RC-TAD. "
             r"$^{\ddagger}$Endpoints include the folds in which no informative threshold was admissible and the "
             r"procedure fell back to always-on alerting. Miss rate: per-patient episode miss rate with 95\% patient-cluster "
             r"bootstrap interval; FA time: non-AF minutes inside alerts per 24\,h. $^{\dagger}$Miss rate $>\alpha$.}",
             r"\label{tab:published}", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             r"Cohort / stream & Alerting rule & Miss rate & Ep. Sen & Ep. PPV & FA/24\,h & CVaR$_{0.9}$ & FA time \\",
             r"\midrule"]
    for ds in ["iridia", "ltafdb"]:
        summ = pd.read_csv(RUNS / f"decoder_{ds}" / "published_rules.csv")
        plog = pd.read_csv(RUNS / f"decoder_{ds}" / "published_rules_log.csv")
        for stream in ["ecgfounder", "rr_hgb"]:
            s = summ[summ.stream == stream].set_index("rule")
            for i, (rule, name) in enumerate(PUB):
                r = s.loc[rule]
                if rule.endswith("+ CRC"):
                    ab = int(((plog.stream == stream) & (plog.rule == rule) & (plog.status == "abstain")).sum())
                    if ab == 5:
                        lab = f"{DS[ds]} / {ST[stream]}" if i == 0 else ""
                        lines.append(f"{lab} & {name} & \\multicolumn{{6}}{{l}}{{abstained in 5/5 folds: no threshold admissible}} \\\\")
                        continue
                    if ab:
                        name = name + f" (abstained {ab}/5)" + r"$^{\ddagger}$"
                lab = f"{DS[ds]} / {ST[stream]}" if i == 0 else ""
                dag = r"$^{\dagger}$" if r["patient_miss_rate"] > 0.10 else ""
                lines.append(f"{lab} & {name}{dag} & {r['patient_miss_rate']:.3f} [{r['patient_miss_rate_lo']:.3f}, "
                             f"{r['patient_miss_rate_hi']:.3f}] & {r['episode_sensitivity']:.3f} & {r['episode_ppv']:.3f} & "
                             f"{r['fa24_mean']:.2f} & {r['fa24_cvar90']:.1f} & {r['fp_min24']:.1f} \\\\")
            lines.append(r"\midrule" if not (ds == "ltafdb" and stream == "rr_hgb") else r"\bottomrule")
    lines += [r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_published.tex").write_text("\n".join(lines) + "\n")


def icentia_table():
    s = pd.read_csv(RUNS / "decoder_icentia" / "summary.csv").set_index("rule")
    na = pd.read_csv(RUNS / "decoder_icentia" / "nonaf_summary.csv").set_index("rule")
    rep = json.loads((RUNS / "decoder_icentia" / "report.json").read_text())
    order = [("Fixed 0.5", "Fixed 0.5"), ("Fixed 0.5 + 60 s", "Fixed 0.5 + 60 s"),
             ("Window-F1 threshold", "Window-F1 threshold"), ("HMM-Viterbi", "HMM-Viterbi"),
             ("Empirical constraint", "Empirical constraint"), ("CRC + 60 s", "CRC + 60 s"),
             ("Window conformal (local)", r"Local window-level conformal"),
             ("Fitbit IHRD (30 min)", "Fitbit rule"), ("Apple 5-of-6", "Apple rule"),
             ("ILR 2-min rule", "Implantable-monitor rule"),
             ("Fitbit IHRD (30 min) + CRC", r"Fitbit rule, CRC"), ("Apple 5-of-6 + CRC", r"Apple rule, CRC"),
             ("ILR 2-min rule + CRC", r"Implantable-monitor rule, CRC"),
             ("RC-TAD (causal, 2-min lag)", r"RC-TAD, causal (2-min lag)"), ("RC-TAD", r"\textbf{RC-TAD}")]
    lines = [r"\begin{table}[!htbp]", r"\centering\linespread{1}\selectfont",
             r"\caption{Locked evaluation on Icentia11k (" + f"{rep['patients']} patients, {rep['af_patients']} with AF, "
             + f"{rep['episodes']} episodes, {rep['hours']:,.0f}\\,h" + r"; protocol fixed before the analysis). "
             r"The decoder shape was transferred from IRIDIA-AF and the threshold calibrated by CRC on the "
             r"tuning patients of the other folds ($\alpha=0.10$). Miss rate over patients with AF; false-alert "
             r"endpoints over all patients and over the patients without AF. Brackets: 95\% patient-cluster "
             r"bootstrap intervals. $^{\dagger}$Miss rate $>\alpha$.}",
             r"\label{tab:icentia}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{All patients} & \multicolumn{3}{c}{Patients without AF (n=" + f"{int(na.iloc[0]['patients'])}" + r")} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
             r"Rule & Miss rate & Ep. PPV & FA/24\,h & FA time & FA/24\,h & CVaR$_{0.9}$ & 0 FA (\%) \\", r"\midrule"]
    slog = pd.read_csv(RUNS / "decoder_icentia" / "selection_log.csv")
    for key, name in order:
        r, n = s.loc[key], na.loc[key]
        st = slog[slog.rule == key]["status"] if "status" in slog else pd.Series(dtype=str)
        ab = int((st == "abstain").sum())
        if ab == 5:
            lines.append(f"{name} & \\multicolumn{{7}}{{l}}{{abstained in 5/5 folds: no threshold admissible, no alert rule issued}} \\\\")
            continue
        dag = r"$^{\dagger}$" if r["patient_miss_rate"] > 0.10 else ""
        lines.append(f"{name}{dag} & {r['patient_miss_rate']:.3f} [{r['patient_miss_rate_lo']:.3f}, {r['patient_miss_rate_hi']:.3f}] & "
                     f"{r['episode_ppv']:.3f} & {r['fa24_mean']:.2f} & {r['fp_min24']:.1f} & "
                     f"{n['fa24_mean']:.2f} [{n['fa24_lo']:.2f}, {n['fa24_hi']:.2f}] & {n['fa24_cvar90']:.1f} & {n['pct_zero_fa']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_icentia.tex").write_text("\n".join(lines) + "\n")


def robustness_table():
    """Causal smoothing (forward filter, 2-min fixed lag) and automatic-QRS RR stream."""
    lat = pd.read_csv(RUNS / "latency_summary.csv")
    lines = [r"\begin{table}[!htbp]", r"\centering\linespread{1}\selectfont",
             r"\caption{Online operation and automatic beat detection ($\alpha=0.10$, nested held-out patients). "
             r"Offline: forward--backward smoothing over the whole record (main analysis); filter: forward-only "
             r"HMM filter; 2-min lag: fixed-lag smoother using the next four windows. For each variant the "
             r"decoder shape was re-selected on the development cohort and the threshold re-calibrated by CRC. "
             r"Latency: time from episode onset to the alert being raised, median [IQR] over alerts newly raised "
             r"for a detected episode (30-s resolution), "
             r"including the smoother's look-ahead. Auto-QRS: RR/HRV stream computed from beats detected "
             r"automatically on the raw ECG. $^{\dagger}$Miss rate $>\alpha$.}",
             r"\label{tab:robust}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
             r"Cohort / stream & Variant & Miss rate & FA/24\,h & CVaR$_{0.9}$ & FA time & Latency (min) \\", r"\midrule"]
    for ds in ["iridia", "ltafdb"]:
        for stream in ["ecgfounder", "rr_hgb", "rr_auto"]:
            variants = ([("", "Offline"), ("_filt", "Causal: filter"), ("_lag4", "Causal: 2-min lag")]
                        if stream != "rr_auto" else [("_rrauto", "Auto-QRS, offline")])
            first = True
            for suf, name in variants:
                f = RUNS / f"decoder_{ds}{suf}" / "summary.csv"
                if not f.exists():
                    continue
                s = pd.read_csv(f)
                s = s[(s.stream == stream) & (s.rule == "RC-TAD")]
                if not len(s):
                    continue
                r = s.iloc[0]
                lg = pd.read_csv(RUNS / f"decoder_{ds}{suf}" / "selection_log.csv")
                ab = int(((lg.stream == stream) & (lg.rule == "RC-TAD") & (lg.status == "abstain")).sum())
                if ab == 5:
                    lab = f"{DS[ds]} / {ST.get(stream, 'RR/HRV (auto-QRS)')}" if first else ""
                    first = False
                    lines.append(f"{lab} & {name} & \\multicolumn{{5}}{{l}}{{abstained in 5/5 folds: no threshold admissible}} \\\\")
                    continue
                l = lat[(lat.dataset == ds) & (lat["mode"] == (suf[1:] if suf in ("_filt", "_lag4") else "fb")) & (lat.stream == stream)]
                if suf in ("_filt", "_lag4") and len(l):
                    l = l.iloc[0]
                    lt = f"{l['latency_median_min']:.1f} [{l['latency_q25_min']:.1f}, {l['latency_q75_min']:.1f}]"
                else:
                    lt = "offline"
                lab = f"{DS[ds]} / {ST.get(stream, 'RR/HRV (auto-QRS)')}" if first else ""
                first = False
                dag = r"$^{\dagger}$" if r["patient_miss_rate"] > 0.10 else ""
                lines.append(f"{lab} & {name}{dag} & {r['patient_miss_rate']:.3f} [{r['patient_miss_rate_lo']:.3f}, {r['patient_miss_rate_hi']:.3f}] & "
                             f"{r['fa24_mean']:.2f} [{r['fa24_mean_lo']:.2f}, {r['fa24_mean_hi']:.2f}] & {r['fa24_cvar90']:.1f} & {r['fp_min24']:.1f} & {lt} \\\\")
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_robust.tex").write_text("\n".join(lines) + "\n")


def clinical_table():
    c = pd.read_csv(RUNS / "clinical_assessment.csv")
    order = ["Fixed 0.5", "Fixed 0.5 + 60 s", "HMM-Viterbi", "CRC + 60 s", "RC-TAD"]
    n = c.drop_duplicates("dataset").set_index("dataset")
    lines = [r"\begin{table}[!htbp]", r"\centering\linespread{1}\selectfont",
             r"\caption{Clinical assessment of the held-out alert rules ($\alpha=0.10$). Yield: share of patients "
             r"with at least one reference episode in whom at least one episode was detected (patients with no "
             r"detected episode in parentheses). AF time: share of reference AF time lying in detected episodes. "
             r"Episode sensitivity is stratified by episode duration; 6\,min is the threshold for device-detected "
             r"subclinical AF used in the ASSERT trial \citep{Healey2012ASSERT}. Flagged: minutes of ECG inside alerts "
             r"per 24\,h, i.e., the review workload. IRIDIA-AF has " + f"{int(n.loc['iridia','n_30s-6min'])}, "
             f"{int(n.loc['iridia','n_6min-1h'])}, and {int(n.loc['iridia','n_>=1h'])}" + r" episodes in the three "
             r"duration strata and LTAFDB " + f"{int(n.loc['ltafdb','n_30s-6min']):,}, {int(n.loc['ltafdb','n_6min-1h'])}, "
             f"and {int(n.loc['ltafdb','n_>=1h'])}" + r".}",
             r"\label{tab:clinical}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
             r" & & & & \multicolumn{3}{c}{Episode sensitivity by duration} & & & \\",
             r"\cmidrule(lr){5-7}",
             r"Cohort / stream & Rule & Yield & AF time & 30\,s--6\,min & 6\,min--1\,h & $\geq$1\,h & Flagged & FA/24\,h & Burden cat. \\",
             r"\midrule"]
    for ds in ["iridia", "ltafdb"]:
        for stream in ["ecgfounder", "rr_hgb"]:
            sub = c[(c.dataset == ds) & (c.stream == stream)].set_index("rule")
            for i, rule in enumerate(order):
                r = sub.loc[rule]
                lab = f"{DS[ds]} / {ST[stream]}" if i == 0 else ""
                name = r"\textbf{RC-TAD}" if rule == "RC-TAD" else rule
                lines.append(f"{lab} & {name} & {r['diagnostic_yield']:.3f} ({int(r['patients_missed_entirely'])}) & "
                             f"{r['af_time_sensitivity']:.3f} & {r['sens_30s-6min']:.3f} & {r['sens_6min-1h']:.3f} & "
                             f"{r['sens_>=1h']:.3f} & {r['flagged_min24']:.0f} & {r['fa24']:.2f} & "
                             f"{100 * r['burden_category_agreement']:.0f}\\% \\\\")
            lines.append(r"\midrule" if not (ds == "ltafdb" and stream == "rr_hgb") else r"\bottomrule")
    lines += [r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_clinical.tex").write_text("\n".join(lines) + "\n")


def subgroup_table():
    s = pd.read_csv(RUNS / "subgroup_iridia.csv")
    groups = ["female", "male", "age <65", "age 65-74", "age >=75"]
    gl = {"female": "Female", "male": "Male", "age <65": "Age $<$65\\,y", "age 65-74": "Age 65--74\\,y",
          "age >=75": "Age $\\geq$75\\,y"}
    rules = ["RC-TAD", "RC-TAD (sex-conditional)", "RC-TAD (age-conditional)", "HMM-Viterbi", "CRC + 60 s"]
    rl = {"RC-TAD": r"\textbf{RC-TAD}", "RC-TAD (sex-conditional)": "RC-TAD, sex-conditional",
          "RC-TAD (age-conditional)": "RC-TAD, age-conditional", "HMM-Viterbi": "HMM-Viterbi",
          "CRC + 60 s": "CRC + 60\\,s"}
    npat = s[(s.rule == "RC-TAD") & (s.stream == "ecgfounder")].set_index("group")["patients"]
    lines = [r"\begin{table}[!htbp]", r"\centering\linespread{1}\selectfont",
             r"\caption{Sex- and age-stratified held-out results on IRIDIA-AF ($\alpha=0.10$): per-patient miss rate "
             r"with patient-cluster bootstrap 95\% interval, and false alerts per 24\,h (FA). Sex is the binary sex "
             r"recorded in the database metadata. The group-conditional RC-TAD variants calibrate the threshold "
             r"separately within each sex, or within the age groups $<$75 and $\geq$75 years (Corollary~2). "
             r"$^{\dagger}$Miss rate $>\alpha$.}",
             r"\label{tab:subgroup}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{ECGFounder} & \multicolumn{2}{c}{RR/HRV-HGB} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Group & Rule & Miss rate [95\% CI] & FA & Miss rate [95\% CI] & FA \\", r"\midrule"]
    for gi, g in enumerate(groups):
        for i, rule in enumerate(rules):
            cells = []
            for stream in ["ecgfounder", "rr_hgb"]:
                r = s[(s.stream == stream) & (s.rule == rule) & (s.group == g)].iloc[0]
                dag = r"$^{\dagger}$" if r["miss_rate"] > 0.10 else ""
                cells.append(f"{r['miss_rate']:.3f}{dag} [{r['miss_lo']:.3f}, {r['miss_hi']:.3f}] & {r['fa24']:.2f}")
            lab = f"{gl[g]} (n={int(npat[g])})" if i == 0 else ""
            lines.append(f"{lab} & {rl[rule]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if gi < len(groups) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_subgroup.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main_table(); paired_table(); strict_table(); published_table(); print(window_table())
    for fn in (icentia_table, robustness_table, clinical_table, subgroup_table):
        try:
            fn()
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)
