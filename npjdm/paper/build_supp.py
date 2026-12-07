#!/usr/bin/env python3
"""Supplementary Information (standalone article) generated from the result CSVs; compiled in a clean directory."""
import glob, re, shutil, subprocess
from pathlib import Path
import pandas as pd

L = Path(__file__).parent; NP = L.parent
NAME = {"iridia": "IRIDIA-AF", "ltafdb": "LTAFDB", "shdb": "SHDB-AF", "cpsc": "CPSC-2021", "afdb": "AFDB"}
ST = {"ecgfounder": "ECGFounder", "rr_hgb": "RR/HRV-HGB", "cnn": "1-D CNN"}
ORDER = ["iridia", "ltafdb", "shdb", "cpsc", "afdb"]


def e(x):
    return str(x).replace("%", "\\%").replace("&", "\\&").replace("–", "--").replace("_", "\\_")


def longtable(cols, align, rows, caption, label):
    head = " & ".join(cols) + r" \\"
    return (f"\\begin{{longtable}}{{{align}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n{head}\n\\midrule\n\\endfirsthead\n"
            f"\\toprule\n{head}\n\\midrule\n\\endhead\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")


def s1():
    d = pd.read_csv(NP / "paper/supp_table_3clf.csv")
    rows = [f"{r.cohort} & {r.shape_source} & {r.classifier} & {e(r.rule)} & {r.folds} & {e(r.miss)} & {e(r.fa24)} \\\\" for r in d.itertuples()]
    return longtable(["Cohort", "Shape from", "Classifier", "Rule", "Folds", "Miss rate (95\\% CI)", "False alerts/24 h (95\\% CI)"],
                     "@{}llllcll@{}", rows,
                     "Three classifiers with decoder shapes transferred from a cohort with similar recordings ($\\alpha = 0.10$). Columns as in Table~2 of the main text; values averaged over the outer folds that issued a rule.", "s1")


def s2():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(NP / "audit/audit_*.csv")) if "patients" not in f])
    rules = ["ESC 30 s", "60-s convention", "ICM 2 min", "Device 6 min", "Apple 5-of-6", "Fitbit 11/11", "Window conformal", "Window-F1"]
    rows = []
    for st in ["rr_hgb", "ecgfounder"]:
        for c in ORDER:
            for r in rules:
                x = d[(d.stream == st) & (d.dataset == c) & (d.rule == r)]
                if not len(x):
                    continue
                x = x.iloc[0]
                rows.append(f"{ST[st]} & {NAME[c]} & {r} & {x.qual_patient_miss_rate:.3f} & {x.patient_miss_rate:.3f} & {x.fa24_mean:.2f} & {x.frac_fa24_gt10:.2f} \\\\")
            rows.append("\\addlinespace")
    return longtable(["Classifier", "Cohort", "Definition", "Miss (qualifying)", "Miss (all episodes)", "False alerts/24 h", "Share $>$10/day"],
                     "@{}lllcccc@{}", rows,
                     "Deployment audit of eight published AF definitions on the same out-of-fold probabilities. Miss (qualifying), mean per-patient share of missed episodes among episodes at least as long as the shortest episode each definition can detect; miss (all episodes), against all reference episodes; share $>$10/day, share of patients with more than ten false alerts per day.", "s2")


def s3():
    a = pd.read_csv(NP / "icentia_scale/results/alpha_sweep.csv")
    rows = []
    for r in a.itertuples():
        if r.status != "certified":
            rows.append(f"{r.alpha:.3f} & {r.rule} & {e(r.shape) if isinstance(r.shape, str) else '--'} & {r.status} & & & & \\\\"); continue
        rows.append(f"{r.alpha:.3f} & {r.rule} & {e(r.shape)} & issued & {r.lam:.3f} & {r.test_miss:.3f} & {r.test_fa24:.2f} & {r.test_frac_gt10:.3f} \\\\")
    c = pd.read_csv(NP / "icentia_scale/results/calibration_size_summary.csv")
    rows2 = [f"{'RC-TAD' if r.rule.startswith('RC') else 'Threshold only (60 s)'} & {int(r.n_cal_af)} & {int(r.draws)} & {r.abstain_prob:.3f} & {r.mean_test_miss_certified:.3f} & {r.p_test_miss_gt_alpha:.3f} & {r.median_fa24:.2f} ({r.fa24_q10:.2f}--{r.fa24_q90:.2f}) \\\\" for r in c.itertuples()]
    return (longtable(["Rule", "AF patients", "Draws", "P(abstain)", "Mean test miss", "P(test miss $>\\alpha$ $|$ issued)", "False alerts/24 h, median (10th--90th)"],
                        "@{}lrrcccl@{}", rows2,
                        "Icentia11k: calibration size, $\\alpha = 0.10$. For each number of calibration patients with AF, 500 random calibration sets (one for the full pool).", "s4")
            + longtable(["$\\alpha$", "Rule", "Shape ($\\Delta$, $g$, $d$)", "Status", "$\\hat\\lambda$", "Test miss", "False alerts/24 h", "Share $>$10/day"],
                      "@{}clllcccc@{}", rows,
                      "Icentia11k: targets from 0.02 to 0.20 with the full calibration pool (442 patients with AF), shape re-selected on the selection fold at each target; evaluation on the test fold (2,199 patients, 147 with AF).", "s3"))


def s5():
    a = pd.read_csv(NP / "results/attainable_alpha.csv")
    a = a[a.rule == "RC-TAD"].copy()
    rows = []
    for r in a.sort_values(["set", "target", "dev", "stream"]).itertuples():
        sa = "none in 0.05--0.30" if pd.isna(r.smallest_alpha) else f"{r.smallest_alpha:.3f}"
        rows.append(f"{NAME[r.target]} & {NAME[r.dev]} & {ST[r.stream]} & {sa} & {'' if pd.isna(r.miss_at) else f'{r.miss_at:.3f}'} & {'' if pd.isna(r.fa24_at) else f'{r.fa24_at:.2f}'} \\\\")
    return longtable(["Target cohort", "Shape from", "Classifier", "Smallest $\\alpha$", "Test miss", "False alerts/24 h"], "@{}lllccc@{}", rows,
                     "Smallest target for which the transferred decoder shape issued a rule in all five outer folds and met the target on held-out patients (grid 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30).", "s5")


def s6():
    d = pd.read_csv(NP / "results/small_n_validity.csv")
    rows = []
    for r in d.itertuples():
        iss = int(r.n_issued)
        tail = (f"{r.mean_test_miss:.3f} & {r.p_test_miss_le_alpha:.2f} & {r.mean_fa24:.2f}" if iss else "-- & -- & --")
        rows.append(f"{r.alpha:.2f} & {int(r.n_cal_af)} & {r.abstain_rate:.3f} & {iss} & {tail} \\\\")
        if r.n_cal_af == 442:
            rows.append("\\addlinespace")
    return longtable(["$\\alpha$", "AF patients (calibration)", "P(abstain)", "Rules issued (of 300)", "Mean held-out miss", "P(held-out miss $\\le \\alpha$ $|$ issued)", "False alerts/24 h"],
                     "@{}crcrccc@{}", rows[:-1],
                     "Icentia11k: operating characteristics of conformal risk control at small calibration sizes. For each target and number of calibration patients with AF (patients without AF added in the cohort's proportion), 300 random calibration sets were drawn from folds 1--3 (all 300 identical for the full pool of 442); the threshold was calibrated for the smoothed shape (0, 2, 2) selected on fold 0 and the issued rule applied to the test fold (2,199 patients, 147 with AF). At $\\alpha = 0.05$ the target lies below the decoder's miss floor (about 0.07), so abstention is the expected outcome.", "s6")


def s7():
    d = pd.read_csv(NP / "results/joint_selection.csv")
    rows = []
    for c in ORDER:
        for st in ["ecgfounder", "rr_hgb"]:
            x = d[(d.cohort == c) & (d.stream == st)]
            ok = x[x.status == "certified"]
            if len(ok):
                shapes = ", ".join(sorted(set(ok["shape"])))
                rows.append(f"{NAME[c]} & {ST[st]} & {len(ok)}/{len(x)} & {e(shapes)} & {ok.miss.mean():.3f} ({ok.miss.min():.3f}--{ok.miss.max():.3f}) & {ok.fa24.mean():.2f} ({ok.fa24.min():.2f}--{ok.fa24.max():.2f}) \\\\")
            else:
                rows.append(f"{NAME[c]} & {ST[st]} & 0/{len(x)} & \\multicolumn{{3}}{{l}}{{no rule issued in any fold}} \\\\")
    return longtable(["Cohort", "Classifier", "Folds", "Selected shapes ($\\Delta$, $g$, $d$)", "Miss rate, mean (range over folds)", "False alerts/24 h, mean (range)"],
                     "@{}llcp{4.2cm}ll@{}", rows,
                     "Joint local selection of decoder shape and threshold with a high-probability guarantee (Learn-then-Test over the 36 shapes, fixed-sequence Hoeffding--Bentkus tests at $\\delta/36$, $\\delta = 0.10$, target $\\alpha = 0.10$). Same tuning folds, inner cross-fitted probabilities and outer test folds as Table~2 of the main text; values over the outer folds that issued a rule.", "s7")


def s8():
    d = pd.read_csv(NP / "results/classifier_performance.csv")
    rows = [f"{NAME[r.dataset]} & {r.classifier} & {r.windows:,} & {r.af_share:.3f} & {r.auroc:.3f} ({r.auroc_lo:.3f}--{r.auroc_hi:.3f}) & {r.auprc:.3f} \\\\"
            for r in d.sort_values(["dataset", "stream"]).itertuples()]
    return longtable(["Cohort", "Classifier", "Windows", "AF windows (share)", "AUROC (95\\% CI)", "AUPRC"],
                     "@{}llrccr@{}", rows,
                     "Discrimination of the classifiers on out-of-fold 30-s windows. AUROC and AUPRC were computed on the out-of-fold probabilities of the nested patient-grouped cross-fitting, so no patient appears in both training and evaluation; 95\\% intervals resample patients (40 draws). These are window-level metrics, the unit in which the field usually reports performance; the main text shows that they do not determine the patient-level miss rate.", "s8")


def s9():
    d = pd.read_csv(NP / "results/matched_operating_point.csv")
    rows = []
    for st in ["ecgfounder", "rr_hgb"]:
        for c in ORDER:
            x = d[(d.dataset == c) & (d.stream == st)]
            for nm in ["ESC 30 s", "60-s convention", "ICM 2 min", "Device 6 min", "Apple 5-of-6", "Fitbit 11/11"]:
                g = x[x.rule == nm].sort_values("lam")
                at = g.iloc[(g.lam - 0.5).abs().argmin()]
                def md(load):
                    i = (g.fa24 - load).abs().idxmin(); r = g.loc[i]
                    return f"{r.all_miss:.3f}" if abs(r.fa24 - load) <= 0.35 * load else "--"
                rows.append(f"{ST[st]} & {NAME[c]} & {nm} & {at.fa24:.1f} & {at.all_miss:.3f} & "
                            f"{g.fa24.min():.2f}--{g.fa24.max():.1f} & {md(1.0)} & {md(3.0)} \\\\")
            rows.append("\\addlinespace")
    return longtable(["Classifier", "Cohort", "Definition", "Load at $p=0.5$", "Miss at $p=0.5$", "Range of loads", "Miss at 1/day", "Miss at 3/day"],
                     "@{}lllrcccc@{}", rows[:-1],
                     "Each published definition swept over its own probability threshold (0.05--0.98, step 0.025). Load, mean false alerts per patient per 24 h; miss, mean per-patient share of missed episodes counted against all reference episodes, a common denominator. Miss at 1/day and 3/day, value at the threshold whose load lies within 35\\% of the target; --, the definition cannot reach that load at any threshold. At very low thresholds the alerts of the long-duration rules merge into one long alert, so the load stops rising; comparisons are made above 0.5 per day.", "s9")


NOTE = r"""
\section*{Supplementary Note 1. Implementation details}
\addcontentsline{toc}{section}{Supplementary Note 1. Implementation details}
\begin{enumerate}
\item \textbf{Annotation formats.} SHDB-AF stores rhythm annotations in the \texttt{.atr} files (rhythm marker \texttt{"}) and beat annotations in separate \texttt{.qrs} files; AFDB beat annotations were taken from the \texttt{.qrs} files; in CPSC-2021, LTAFDB, IRIDIA-AF and Icentia11k rhythm and beat annotations share one file. Atrial flutter was counted as non-AF.
\item \textbf{Abstention and reporting.} When conformal risk control abstains, the formal fallback is an always-on alert, which would appear as zero missed episodes and one alert per sequence. All results in the main text and in Supplementary Tables 1--9 exclude abstaining folds and report the number of folds that issued a rule.
\item \textbf{Leakage experiment.} The window-random and patient-grouped experiments used the same windows, features and model; only the assignment of windows to five folds differed.
\item \textbf{Icentia11k.} Only the annotation files were downloaded (anonymous access to the PhysioNet open-data bucket). Each segment of about 70 min was treated as a separate sequence. Training sets were capped at 750,000 windows per class because the cohort contains about 75 million windows; this changes computational cost, not the model family.
\item \textbf{Apple and Fitbit schemes.} The baseline 2-h tachogram schedule of the Apple scheme was anchored at the start of each sequence, so sequences shorter than 2 h receive one baseline tachogram; this affects CPSC-2021 and Icentia11k segments most. Neither scheme's motion gating or signal-quality checks were modelled.
\item \textbf{Software.} Python 3.12; scikit-learn histogram gradient boosting; PyTorch for ECGFounder embeddings and the convolutional network; wfdb for reading annotations. Random seeds are fixed in the code.
\end{enumerate}
"""


def main():
    PRE = r"""\documentclass[10pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{booktabs,longtable,array,amsmath,amssymb}
\usepackage{graphicx}
\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage[hidelinks]{hyperref}
\renewcommand{\thetable}{\arabic{table}}\renewcommand{\tablename}{Supplementary Table}
\title{Supplementary Information\\[4pt]\large Alert rules and deployment sites determine what AI atrial fibrillation monitoring delivers to patients}
\author{Wei Zeng, Qinghui Wang, Yang Chen and Jinkai Lan}
\date{}
\begin{document}
\maketitle
\tableofcontents
\clearpage
"""
    FIG = r"""\section*{Supplementary Figure 1}
\addcontentsline{toc}{section}{Supplementary Figure 1}
\begin{figure}[h!]
\centering
\includegraphics[width=\textwidth]{FigS1.pdf}
\caption{Each published definition swept over its own probability threshold (ECGFounder classifier). Open marker: probability 0.5, the operating point at which every definition is applied in the main text. Dashed vertical line: one false alert per patient per 24 h. At very low thresholds the alerts of the long-duration rules merge into a single long alert, so the number of false alerts stops rising; Supplementary Table 9 therefore compares definitions above 0.5 false alerts per day. The Apple and Fitbit schemes are adaptations to ECG-derived probabilities without motion gating and are shown for illustration.}
\end{figure}
"""
    TAB = "\n\\section*{Supplementary Tables}\n\\addcontentsline{toc}{section}{Supplementary Tables 1--9}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
    body = (PRE + NOTE + "\n" + FIG + TAB + s5() + s1() + s2() + s3() + s6() + s7() + s8() + s9() + "\n\\end{document}\n")
    (L / "supplementary.tex").write_text(body)
    out = L / "_build_supp"; shutil.rmtree(out, ignore_errors=True); out.mkdir()
    shutil.copy(L / "supplementary.tex", out)
    shutil.copy(L.parent / "figs_v2/FigS1.pdf", out / "FigS1.pdf")
    for _ in range(3):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "supplementary"], cwd=out, capture_output=True)
    shutil.copy(out / "supplementary.pdf", L / "supplementary.pdf")
    lg = (out / "supplementary.log").read_text(errors="ignore")
    w = [l for l in lg.splitlines() if re.search(r"Warning|Overfull|Undefined|^!", l)]
    print("warnings", len(w)); print("\n".join(w[:20]))


if __name__ == "__main__":
    main()
