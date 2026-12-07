import os
#!/usr/bin/env python3
"""Supplementary Files S2 (IJMEDI checklist, Cabitza & Campagner 2021) and S3 (TRIPOD+AI, Collins et al. 2024)
for the IJMI submission. Item wording is paraphrased; answers point to sections, tables, and figures of the
manuscript. Output: submission_ijmi/supp/S2_IJMEDI_checklist.pdf, S3_TRIPOD-AI_checklist.pdf."""
import subprocess
from pathlib import Path

OUT = Path(os.environ.get("AF66_WORK", ".")) / "submission_ijmi/supp"
OUT.mkdir(parents=True, exist_ok=True)
TITLE = ("Calibrating atrial fibrillation alerts to a pre-specified per-patient miss rate in long-term "
         "electrocardiogram monitoring: a retrospective multi-cohort evaluation")

IJMEDI = [
 ("Problem understanding", None, None, None),
 ("1", "Study population and inclusion/exclusion criteria", "Yes", "Sec. 2.1; Table 1; App. B.1 (transition windows excluded from probe training only)"),
 ("2", "Study design", "Yes", "Sec. 2.1: retrospective multi-cohort evaluation with a locked external cohort"),
 ("3", "Study setting", "Yes", "Sec. 2.1, Table 1: ambulatory Holter and patch monitoring (public databases)"),
 ("4", "Source of data", "Yes", "Sec. 2.1; Data availability (IRIDIA-AF, Long-Term AF Database, Icentia11k, PhysioNet/CinC 2017)"),
 ("5", "Medical task", "Yes", "Sec. 1, 2.2: monitoring; episode-level AF alerting from window probabilities"),
 ("6", "Data collection process and data quality", "Yes", "Table 1 (device, leads, sampling rate); App. B.1 (segmentation, episode definition); App. B.4 (resampling, normalisation)"),
 ("Data understanding", None, None, None),
 ("7", "Subject demographics", "Partly", "Table 1: age mean (SD), range and sex for IRIDIA-AF; comorbidities, ethnicity and socioeconomic status are not distributed with the databases (stated as n/a; Sec. 4.5)"),
 ("8", "Gold standard and ground-truthing process", "Partly", "Sec. 2.1, Table 1, App. B.1: expert rhythm annotations provided by the data custodians; the number of annotators and inter-rater agreement were not re-assessed in this study"),
 ("9", "Description of tabular features", "Partly", "Table B.1: number and source of RR/HRV statistics; full definitions in the code repository"),
 ("Data preparation", None, None, None),
 ("10", "Outlier detection and analysis", "No", "Not applied: every analysed window was retained; windows straddling rhythm transitions were excluded from probe training (App. B.1)"),
 ("11", "Missing-value management", "Yes", "No missing values: every analysed window had a probability from both streams; no imputation"),
 ("12", "Feature pre-processing", "Yes", "App. B.4: polyphase resampling, per-window normalisation, standardisation fitted on training patients only"),
 ("13", "Data imbalance analysis and adjustment", "Yes", "Table 1, Table C.1 (AF prevalence); App. B.4 (class-balanced weights); App. C.2 (cohort with few AF patients)"),
 ("Modelling", None, None, None),
 ("14", "Model task", "Yes", "Sec. 2.2: binary window classification followed by episode decoding"),
 ("15", "Model output", "Yes", "Sec. 2.2: window AF probability; list of alert intervals per patient"),
 ("16", "Model architecture or type", "Yes", "Fig. 1; App. B.4: frozen ECGFounder with logistic probe; histogram gradient boosting; hidden-Markov decoder"),
 ("Validation", None, None, None),
 ("17", "Data splitting and prevention of leakage", "Yes", "Sec. 2.2; App. B.2: nested patient-disjoint five-fold cross-fitting; splitting before standardisation and fitting; App. C.2 leakage counterfactual"),
 ("18", "Model training and selection, hyperparameters", "Yes", "Table B.1 (all settings); App. A.4 (shape grid and objective); App. B.5 (comparators)"),
 ("19", "Model calibration (Brier score, calibration plot)", "Yes", "Table C.1 (Brier); Fig. C.1 (reliability, expected calibration error); App. C.1"),
 ("20", "Internal validation and sample-size adequacy", "Yes", "Sec. 2.6; App. B.6; Fig. 4 (population bootstrap of calibration size, 10--122 patients)"),
 ("21", "External validation and heterogeneity", "Yes", "Sec. 3.5, Table 4: temporal validation, cross-site transfer, locked Icentia11k cohort; device differences in Table 1 and Sec. 4.3"),
 ("22", "Error-based metrics with confidence intervals and statistical comparison", "Yes", "Table C.1 (AUROC, AUPRC, Brier, sensitivity, specificity); Table 2, Table C.2 (episode metrics, paired bootstrap)"),
 ("23", "Description of relevant errors", "Yes", "Table 3 (missed episodes by duration, patients without detection); Fig. 3 (false-alert tail); App. C.7"),
 ("Deployment", None, None, None),
 ("24", "Target user", "Yes", "Sec. 2.2: technicians and clinicians reviewing alerts in ambulatory ECG services"),
 ("25", "Utility: baseline models, threshold selection, benefits and harms", "Yes", "Sec. 2.4, 3.2 (baseline and published rules); trade-off of missed episodes against false alerts (Fig. 2, Fig. C.3); net benefit not computed"),
 ("26", "Interpretability and explainability", "Partly", "Decision layer composed of four transparent operations with one threshold (Sec. 2.2); no explainability claim for the classifier, no user study"),
 ("27", "Fairness, ethical concerns, risk of bias, stratified performance", "Yes", "Sec. 2.6, 3.4, 4.3; Table C.4 (sex and age); group-conditional calibration (App. A.3)"),
 ("28", "Environmental sustainability / carbon footprint", "Partly", "Computational cost reported (App. C.14); carbon-dioxide equivalent not estimated"),
 ("29", "Code and data sharing", "Yes", "Data availability: public databases; code, fold assignments and per-patient results at github.com/zw0597/rc-tad-af (MIT), Zenodo archive on acceptance"),
 ("30", "Adoption in daily practice", "No", "Retrospective evaluation; Clinical Translation Roadmap (Sec. 4.2, Table 5)"),
]

TRIPOD = [
 ("Title", None, None, None),
 ("1", "Identify the study as developing or evaluating a model, with target population and outcome", "Yes", "Title"),
 ("Abstract", None, None, None),
 ("2", "Follow TRIPOD+AI for Abstracts", "Yes", "Structured abstract (objective, methods, results, conclusions)"),
 ("Introduction", None, None, None),
 ("3a", "Healthcare context, rationale, existing models", "Yes", "Sec. 1; App. D.1"),
 ("3b", "Target population, intended purpose in the care pathway, intended users", "Yes", "Sec. 1, 2.2 (intended use and users)"),
 ("3c", "Known health inequalities between groups", "Partly", "Sec. 2.6, 3.4, 4.3 (sex and age); other sociodemographic variables unavailable"),
 ("4", "Objectives (development and/or evaluation)", "Yes", "Sec. 1, last paragraph"),
 ("Methods", None, None, None),
 ("5a", "Data sources and representativeness", "Yes", "Sec. 2.1; Table 1"),
 ("5b", "Dates of data collection", "Yes", "Table 1 (IRIDIA-AF 2002--2018; not distributed for the other databases)"),
 ("6a", "Setting, number and location of centres", "Partly", "Sec. 2.1, Table 1 (device and setting); centre details as given in the database descriptors"),
 ("6b", "Eligibility criteria", "Yes", "Sec. 2.1; App. B.1"),
 ("6c", "Treatments received", "NA", "Not recorded in the databases"),
 ("7", "Data preparation and quality checks", "Yes", "App. B.1, B.4"),
 ("8a", "Outcome definition and assessment", "Yes", "Sec. 2.1 (reference episodes), 2.5 (outcomes)"),
 ("8b", "Qualifications of outcome assessors", "Partly", "Expert annotations by the data custodians (Sec. 2.1, App. B.1); assessor details not distributed"),
 ("8c", "Blinding of outcome assessment", "Yes", "Reference annotations were made before and independently of this study"),
 ("9a", "Choice of predictors", "Yes", "Sec. 2.2; App. B.4"),
 ("9b", "Definition and measurement of predictors", "Yes", "App. B.4; Table B.1; code repository"),
 ("9c", "Qualifications for subjective predictors", "NA", "Predictors computed automatically from the ECG"),
 ("10", "Study size", "Yes", "Fixed by the databases; calibration sample size analysed in Fig. 4 and App. A.3 (Corollary 1, Proposition 2)"),
 ("11", "Missing data", "Yes", "No missing window probabilities; no imputation"),
 ("12a", "Data partitioning for development and evaluation", "Yes", "Sec. 2.2; App. B.2 (nested patient-disjoint cross-fitting)"),
 ("12b", "Handling of predictors", "Yes", "App. B.4"),
 ("12c", "Model type, building steps, tuning, internal validation", "Yes", "App. A.2--A.4, B.4, B.5; Table B.1"),
 ("12d", "Heterogeneity across clusters", "Yes", "Patient-cluster bootstrap (Sec. 2.6); cross-site analyses (Table 4)"),
 ("12e", "Performance measures and comparisons", "Yes", "Sec. 2.5, 2.6; App. B.6"),
 ("12f", "Model updating", "Yes", "Local threshold calibration is the updating step (Sec. 2.3); group-conditional variant (App. A.3)"),
 ("12g", "How predictions were calculated for evaluation", "Yes", "App. A, B; code repository"),
 ("13", "Class imbalance methods", "Yes", "App. B.4 (class-balanced weights)"),
 ("14", "Fairness approaches", "Yes", "Sec. 2.6; group-conditional calibration (App. A.3)"),
 ("15", "Model output and threshold selection", "Yes", "Sec. 2.2, 2.3 (threshold calibrated by conformal risk control)"),
 ("16", "Differences between development and evaluation data", "Yes", "Table 1; Sec. 4.3"),
 ("17", "Ethical approval and consent", "Yes", "Ethics statement (secondary analysis of de-identified public data; no additional approval required)"),
 ("Open science", None, None, None),
 ("18a", "Funding", "Yes", "Funding"),
 ("18b", "Conflicts of interest", "Yes", "Declaration of competing interest"),
 ("18c", "Protocol", "Partly", "Locked Icentia11k protocol (Supplementary File S1); no protocol for the development analyses"),
 ("18d", "Registration", "No", "Not registered (retrospective analysis of public data)"),
 ("18e", "Data sharing", "Yes", "Data availability"),
 ("18f", "Code sharing", "Yes", "Data availability (github.com/zw0597/rc-tad-af)"),
 ("19", "Patient and public involvement", "Yes", "Patient and public involvement statement (none)"),
 ("Results", None, None, None),
 ("20a", "Participant flow", "Yes", "Sec. 3.1; Table 1"),
 ("20b", "Participant characteristics", "Yes", "Table 1"),
 ("20c", "Comparison of development and evaluation data", "Yes", "Table 1; Table C.1"),
 ("21", "Number of participants and events per analysis", "Yes", "Table 1; Tables 2--4; App. C"),
 ("22", "Full model specification", "Yes", "App. A, B; Table B.1; code repository"),
 ("23a", "Performance with confidence intervals, including subgroups", "Yes", "Tables 2--4; Table C.4"),
 ("23b", "Heterogeneity across clusters", "Yes", "Table 4 (cross-site, temporal)"),
 ("24", "Model updating results", "Yes", "Sec. 3.2, 3.4 (locally and group-conditionally calibrated thresholds)"),
 ("Discussion", None, None, None),
 ("25", "Overall interpretation, including fairness", "Yes", "Sec. 4.1, 4.3, 4.4"),
 ("26", "Limitations", "Yes", "Sec. 4.5"),
 ("27a", "Handling of poor-quality or unavailable input", "Partly", "Abstention when evidence is insufficient (Sec. 2.3, 4.3); automatic beat detection (Sec. 3.5); signal-quality handling is that of the upstream classifier"),
 ("27b", "User interaction and required expertise", "Yes", "Sec. 2.2 (users review alerts); Sec. 4.3 (clinical lead sets the target)"),
 ("27c", "Next steps, applicability, generalisability", "Yes", "Sec. 4.2 and Table 5 (roadmap); Sec. 4.5"),
]


def tex(rows, name, title, source):
    body = []
    for no, item, ans, loc in rows:
        if item is None:
            body.append(r"\midrule\multicolumn{4}{@{}l}{\textbf{" + no + r"}} \\")
        else:
            body.append(f"{no} & {item} & {ans} & {loc} \\\\")
    doc = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=18mm,landscape]{geometry}
\usepackage{longtable,booktabs,array}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\renewcommand{\arraystretch}{1.2}
\begin{document}
\noindent\textbf{""" + title + r"""}\\[2pt]
\noindent Manuscript: \emph{""" + TITLE + r"""}\\[2pt]
\noindent """ + source + r"""\\[6pt]
\small
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.05\linewidth}>{\raggedright\arraybackslash}p{0.33\linewidth}>{\raggedright\arraybackslash}p{0.07\linewidth}>{\raggedright\arraybackslash}p{0.51\linewidth}@{}}
\toprule
Item & Requirement (paraphrased) & Reported & Location in the manuscript / comment \\
\endhead
""" + "\n".join(body) + r"""
\bottomrule
\end{longtable}
\noindent Sec.: section of the main text; App.: appendix; Table B.1 etc.: appendix tables and figures.
\end{document}
"""
    (OUT / f"{name}.tex").write_text(doc)
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=OUT, capture_output=True)
    print(name, (OUT / f"{name}.pdf").exists())


tex(IJMEDI, "S2_IJMEDI_checklist", "Supplementary File S2. IJMEDI checklist for the assessment of medical AI studies",
    "Checklist: Cabitza F, Campagner A. Int J Med Inform 2021;153:104510 (https://doi.org/10.5281/zenodo.4835800).")
tex(TRIPOD, "S3_TRIPOD-AI_checklist", "Supplementary File S3. TRIPOD+AI checklist",
    "Checklist: Collins GS, et al. BMJ 2024;385:e078378. The study evaluates an alert decision layer applied to "
    "window-level prediction models; items are answered for that setting.")
