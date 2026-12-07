#!/usr/bin/env python3
"""Assemble main.tex (preamble + body + abstract + tables from result CSVs) and compile in a clean directory."""
import re, shutil, subprocess, sys
from pathlib import Path
import pandas as pd

L = Path(__file__).parent; NP = L.parent
ABSTRACT = (L / "abstract.txt").read_text().strip().replace("%", "\\%")
CODE = (L / "code_availability.txt").read_text().strip()


def esc(x):
    return str(x).replace("%", "\\%").replace("&", "\\&").replace("–", "--")


def table1():
    d = pd.read_csv(NP / "paper/table1_cohorts.csv")
    d.loc[d.cohort == "IRIDIA-AF", "licence"] = "CC BY 4.0"
    rows = []
    for r in d.itertuples():
        rows.append(f"{r.cohort} & {r.country} & {r.patients:,} & {r.af_patients:,} & {r.hours:,} & {r.hours_per_patient:.1f} & {100*r.af_time_share:.1f} \\\\")
    tot_p = d.patients.sum(); tot_h = d.hours.sum()
    rows.append("\\midrule")
    rows.append(f"Total & & {tot_p:,} & {d.af_patients.sum():,} & {tot_h:,} & & \\\\")
    return r"""\begin{table}[!t]
\caption{\textbf{Cohorts.} Hours, recorded time in 30-s windows; hours per patient, mean (median for Icentia11k, in which recording length varies most); AF time, share of recorded time in reference AF. The convolutional network was trained on SHDB-AF, CPSC-2021 and AFDB; the foundation-model and RR-interval classifiers on all cohorts except Icentia11k (RR-interval classifier only). Icentia11k was used for the service emulation (Fig.~6). Licences: CC BY 4.0 (IRIDIA-AF, CPSC-2021), ODC-By 1.0 (LTAFDB, SHDB-AF, AFDB) and CC BY-NC-SA 4.0 (Icentia11k).}\label{tab1}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Cohort & Country & Patients & With AF & Hours & Hours per patient & AF time (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\end{table}
"""


def table2():
    d = pd.read_csv(NP / "paper/table2_main.csv")
    rows, last = [], None
    for r in d.itertuples():
        coh = r.cohort if r.cohort != last else ""
        if r.cohort != last and last is not None:
            rows.append("\\midrule")
        last = r.cohort
        rows.append(f"{coh} & {r.classifier} & {esc(r.rule)} & {r.folds} & {esc(r.miss)} & {esc(r.fa24)} \\\\")
    return r"""\begin{sidewaystable}[p]
\caption{\textbf{Guarantees issued at each site and what they cost.} Target per-patient miss rate $\alpha = 0.10$; nested patient-grouped cross-fitting with five outer folds. Folds, outer folds in which a rule was issued (conformal risk control abstains when no threshold meets the target on the calibration patients). Miss rate, mean per-patient share of missed episodes in held-out patients with AF; false alerts, mean per patient per 24 h; both averaged over the folds that issued a rule, with 95\% patient-level bootstrap confidence intervals (1,000 resamples). Transferred shape: decoder shape chosen on LTAFDB (for IRIDIA-AF) or IRIDIA-AF (all others). Local shape: shape chosen on half of the local tuning patients. Threshold only: fixed 60-s minimum duration. HMM-Viterbi: uncalibrated hidden-Markov decoding, always issued.}\label{tab2}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lllccc@{}}
\toprule
Cohort & Classifier & Rule & Folds & Miss rate (95\% CI) & False alerts per 24 h (95\% CI) \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\end{sidewaystable}
"""


def table3():
    d = pd.read_csv(NP / "icentia_scale/results/paroxysmal.csv")
    d = d[d.alpha == 0.10]
    rows = []
    for r in d.itertuples():
        lab = "All patients" if r.calibration.startswith("calibrated") else "Paroxysmal pattern$^{a}$"
        rows.append(f"{lab} & {int(r.n_cal_af)} & {r.test_miss_all:.3f} & {r.test_miss_paroxysmal:.3f} & {r.test_miss_other_af:.3f} & {r.fa24_all:.1f} \\\\")
    return r"""\begin{table}[!t]
\caption{\textbf{The guarantee is marginal: case mix in Icentia11k.} Target $\alpha = 0.10$. Calibration population: patients whose data were used to select the decoder shape (fold 0) and calibrate the threshold (folds 1--3). Paroxysmal pattern: AF onsets within a recording segment and AF in less than 95\% of windows (279 of 737 patients with AF; 51 in the test fold). Miss rates and false alerts per patient per 24 h on the test fold (2,199 patients). Selected shapes ($\Delta$, $g$, $d$): smoothed (0, 2, 2) for all patients and unsmoothed (0.2, 2, 2) for the paroxysmal pattern. $^{a}$Patients with the paroxysmal pattern and patients without AF.}\label{tab4}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lrcccc@{}}
\toprule
Calibration & AF patients & \multicolumn{3}{c}{Held-out miss rate} & False alerts \\
 population & (calibration) & All AF & Paroxysmal & Other AF & per 24 h \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\end{table}
"""


def table_defs():
    rows = [
        ("30 s (clinical AF)", "ESC guideline\\cite{vangelder2024}", "AF on an ECG strip lasting at least 30 s", "run of $\\ge$1 window with $p \\ge 0.5$", "30 s"),
        ("60 s (convention)", "common in detection studies", "AF sustained for 1 min", "run of $\\ge$2 windows", "60 s"),
        ("2 min (insertable monitor)", "Sarkar 2008; P\\\"urerfellner 2014\\cite{sarkar2008, purerfellner2014}", "RR irregularity evaluated over 2-min periods", "run of $\\ge$4 windows", "2 min"),
        ("6 min (device-detected AF)", "ASSERT; NOAH-AFNET 8; ARTESIA\\cite{healey2012, kirchhof2023, healey2024}", "atrial high-rate episodes of at least 6 min", "run of $\\ge$12 windows", "6 min"),
        ("Apple 5-of-6", "Apple white paper; Apple Heart Study\\cite{apple2020, perez2019}", "five of six irregular 1-min tachograms", "Box 2", "60 min"),
        ("Fitbit 11/11", "Fitbit Heart Study\\cite{lubitz2022}", "11 consecutive irregular 5-min tachograms ($\\ge$30 min)", "10-window tachograms, 50\\% overlap, $\\ge$11 irregular in a row", "30 min"),
        ("Window conformal", "split conformal prediction\\cite{vovk2005}", "10\\% of AF windows missed", "equation (11); single windows", "30 s"),
        ("Window F1", "common in detection studies", "threshold maximising window F1", "threshold from calibration folds; single windows", "30 s"),
    ]
    body = "\n".join(f"{a} & {b} & {c} & {d} & {e} \\\\" for a, b, c, d, e in rows)
    return r"""\begin{table}[!t]
\caption{\textbf{Published AF alert definitions audited.} Implementation on 30-s windows with classifier probability $p$. Shortest: the shortest episode each definition can detect; misses in Fig.~5a are counted among episodes at least this long. For the Apple scheme, five tachograms at least 15 min apart require at least 60 min of AF.}\label{tab3}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}p{1.9cm}p{2.4cm}p{2.7cm}p{2.6cm}p{1.25cm}@{}}
\toprule
Definition & Source & Published rule & Implementation & Shortest \\
\midrule
""" + body + r"""
\botrule
\end{tabular}
\end{table}
"""


def table_prior():
    rows = [
        ("Biton et al.\\cite{biton2023}", "RR intervals; recurrent network (ArNet2)", "UVAF (USA) $\\to$ CPSC-2021, Saitama and Rambam Holter sets", "60-beat windows; AF burden; patients (burden $\\ge$4\\%)", "window F1 0.95 (CPSC-2021), 0.92 (Saitama); 10\\% of patients with AF missed (Rambam)"),
        ("Ben-Moshe et al.\\cite{benmoshe2024}", "raw single-lead ECG; deep network (RawECGNet)", "UVAF (USA) $\\to$ Saitama and Rambam Holter sets", "30-s windows", "window F1 0.93 (Saitama), 0.91--0.94 (Rambam)"),
        ("Rahman et al.\\cite{rahman2025}", "2-lead ECG; residual-attention CNN", "private Holter $\\to$ IRIDIA-AF", "10-s windows", "Se 0.942, Sp 0.932, AUC 0.965"),
        ("Rahman et al.\\cite{rahman2026}", "2-lead ECG; CNN with uncertainty estimation", "LTAFDB, IRIDIA-AF; patient-wise 8:1:1", "10-s windows", "LTAFDB Se 0.996, Sp 0.994; IRIDIA-AF Se 0.937, Sp 0.942"),
        ("Karimizadeh et al.\\cite{karimizadeh2026}", "RR features; random forest", "LTAFDB, subject-wise 46/12/26", "60-beat segments; AF burden", "Se 0.958, Sp 0.968"),
        ("This study", "three classifiers + calibrated decoder", "six cohorts; nested patient-grouped; transfer between cohorts", "patients' episodes; alerts per 24 h", "per-patient miss rate, false alerts per 24 h, guarantee or abstention"),
    ]
    body = "\n".join(f"{a} & {b} & {c} & {d} & {e} \\\\" + ("\n\\midrule" if a.startswith("Karimizadeh") else "") for a, b, c, d, e in rows)
    return r"""\begin{table}[!t]
\caption{\textbf{Recent AF detection studies evaluated on the cohorts used here.} Results are those reported by the original studies under their own protocols; they are not comparable with one another and are listed to show the evaluation unit and what is reported. None reported false alerts per unit time; one reported the share of patients whose AF was missed altogether, none the share of each patient's episodes. UVAF, University of Virginia AF data set; Saitama and Rambam, Holter sets of Saitama Medical University (Japan) and Rambam Health Care Campus (Israel). Se, sensitivity; Sp, specificity; TPR/TNR, true positive/negative rate.}\label{tab7}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.9cm}>{\raggedright\arraybackslash}p{2.25cm}>{\raggedright\arraybackslash}p{2.4cm}>{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}p{2.45cm}@{}}
\toprule
Study & Input; model & Data and split & Unit of evaluation & Reported result \\
\midrule
""" + body + r"""
\botrule
\end{tabular}
\end{table}
"""


def table_service():
    d = pd.read_csv(NP / "results/service_impact.csv")
    lab = {"ESC 30 s (p>=0.5)": "ESC 30 s", "60-s convention (p>=0.5)": "60-s convention",
           "ICM 2 min (p>=0.5)": "ICM 2 min", "Device 6 min (p>=0.5)": "Device 6 min",
           "Threshold only, calibrated (60 s)": "Threshold only, calibrated", "Calibrated decoder": "Calibrated decoder"}
    rows = []
    for r in d.itertuples():
        rows.append(f"{lab[r.rule]} & {r.any_missed_per_1000:.1f} ({r.any_missed_lo:.1f}--{r.any_missed_hi:.1f}) & "
                    f"{r.undiagnosed_per_1000:.1f} ({r.undiagnosed_lo:.1f}--{r.undiagnosed_hi:.1f}) & "
                    f"{r.false_alerts_per_1000_days:,.0f} ({r.fa_lo:,.0f}--{r.fa_hi:,.0f}) \\\\" + ("\n\\midrule" if r.rule.startswith("Device") else ""))
    x = d.iloc[0]
    return r"""\begin{table}[!t]
\caption{\textbf{What a monitoring service receives per 1,000 monitored patients.} Icentia11k test fold (""" + f"{int(x.patients):,} patients, {int(x.af_patients)} with AF, {x.patient_days:,.0f} patient-days" + r"""), RR-interval classifier, out-of-fold probabilities. Upper block, published definitions applied as published (probability at least 0.5 for the stated duration); lower block, rules issued (threshold only: fixed 60-s minimum duration) by conformal risk control ($\alpha = 0.10$) on calibration folds 1--3 with the shape selected on fold 0 (Supplementary Table~5). Missed episode, patients with at least one reference AF episode that no alert covered; AF never alerted, patients with AF none of whose episodes was covered. Counts are scaled to 1,000 monitored patients of the service's own case mix; false alerts per 1,000 patient-days. 95\% patient-level bootstrap confidence intervals (1,000 resamples).}\label{tab5}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccc@{}}
\toprule
Rule & \makecell{Patients with a\\missed episode} & \makecell{Patients with AF\\never alerted} & \makecell{False alerts per\\1,000 patient-days} \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\end{table}
"""


def table_quasi():
    d = pd.read_csv(NP / "results/quasi_prospective.csv")
    head = {"iridia": "IRIDIA-AF, ordered by recording date", "ltafdb": "LTAFDB, ordered by record identifier"}
    rule = {"transferred shape": "FM, transferred", "transferred shape (RR)": "RR, transferred",
            "threshold only (60 s)": "RR, threshold only"}
    rows = []
    for c in ["iridia", "ltafdb"]:
        rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{head[c]}}}}} \\\\")
        for r_ in ["transferred shape", "transferred shape (RR)", "threshold only (60 s)"]:
            for r in d[(d.cohort == c) & (d.rule == r_)].sort_values("cut").itertuples():
                h = f"{rule[r_] if r.cut == 0.5 else ''} & {r.cut:.1f} & {r.n_af_cal} & {r.test_patients}"
                if r.status != "issued":
                    rows.append(h + " & \\multicolumn{3}{l}{abstained (no rule issued)} \\\\")
                else:
                    rows.append(h + f" & {r.lam:.3f} & {r.miss:.3f} ({r.miss_lo:.3f}--{r.miss_hi:.3f}) & {r.fa24:.2f} ({r.fa24_lo:.2f}--{r.fa24_hi:.2f}) \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    return r"""\begin{table}[!t]
\caption{\textbf{Quasi-prospective validation: calibration on earlier patients, deployment on later ones.} Target $\alpha = 0.10$. Patients were ordered in time (IRIDIA-AF recordings 2002--2018); cut, share of patients, earliest first, used for calibration; the rule issued on them was applied unchanged to the remaining later patients. The classifiers are fixed and cross-fitted, so only the calibration population moves in time. FM, foundation-model classifier; RR, RR-interval classifier; transferred, decoder shape transferred as in Table~2; threshold only, fixed 60-s minimum duration. Cal. AF, calibration patients with AF; later, test patients. Miss rate, mean per-patient share of missed episodes among later patients with AF; false alerts, mean per patient per 24 h; 95\% patient-level bootstrap confidence intervals (1,000 resamples).}\label{tab6}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lcrrcll@{}}
\toprule
Rule & Cut & Cal. AF & Later & $\hat\lambda$ & Miss rate (CI) & False alerts/24 h (CI) \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular}
\end{table}
"""

def main():
    pre = (L / "preamble.tex").read_text()
    body = (L / "body.tex").read_text().replace("@@ABSTRACT@@", ABSTRACT).replace("@@CODE@@", CODE)
    body = body.replace("@@TABLES@@", "\\clearpage\\unsetvruler\n" + table1() + "\n\\clearpage\\unsetvruler\n" + table2() + "\n\\clearpage\\unsetvruler\n" + table_defs() + "\n" + table3() + "\n\\clearpage\\unsetvruler\n" + table_service() + "\n" + table_quasi() + "\n" + table_prior())
    (L / "main.tex").write_text(pre + "\n" + body)
    out = L / "_build"; shutil.rmtree(out, ignore_errors=True); out.mkdir()
    for f in ["main.tex", "refs.bib", "sn-jnl.cls", "sn-nature.bst"]:
        shutil.copy(L / f, out / f)
    shutil.copytree(L / "figures", out / "figures")
    log = []
    for cmd in (["pdflatex", "-interaction=nonstopmode", "main"], ["bibtex", "main"], ["pdflatex", "-interaction=nonstopmode", "main"],
                ["pdflatex", "-interaction=nonstopmode", "main"]):
        r = subprocess.run(cmd, cwd=out, capture_output=True, text=True); log.append(r.stdout[-3000:])
    shutil.copy(out / "main.pdf", L / "main.pdf"); shutil.copy(out / "main.bbl", L / "main.bbl")
    lg = (out / "main.log").read_text(errors="ignore")
    warns = [l for l in lg.splitlines() if re.search(r"Warning|Overfull|Undefined|undefined", l)]
    blg = (out / "main.blg").read_text(errors="ignore")
    print("LaTeX warnings:", len(warns)); print("\n".join(warns[:30]))
    print("BibTeX:", [l for l in blg.splitlines() if "Warning" in l or "error" in l.lower()][:10])


if __name__ == "__main__":
    main()
