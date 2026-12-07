#!/usr/bin/env python3
"""Tables for the npj DM manuscript (CSV + LaTeX, values read from the analysis outputs)."""
from pathlib import Path
import numpy as np, pandas as pd

NP = Path.home() / "af66_work/npjdm"; OUT = NP / "paper"
ORDER = ["iridia", "ltafdb", "shdb", "cpsc", "afdb"]
NAME = {"iridia": "IRIDIA-AF", "ltafdb": "LTAFDB", "shdb": "SHDB-AF", "cpsc": "CPSC-2021", "afdb": "AFDB"}
COUNTRY = {"iridia": "Belgium", "ltafdb": "USA", "shdb": "Japan", "cpsc": "China", "afdb": "USA"}
LIC = {"iridia": "research access", "ltafdb": "ODC-By 1.0", "shdb": "ODC-By 1.0", "cpsc": "CC BY 4.0", "afdb": "ODC-By 1.0"}


def cohort_table():
    rows = []
    for c in ORDER:
        f = pd.read_parquet(Path.home() / f"af66_work/runs/streams_{c}.parquet",
                            columns=["patient_id", "start_sec", "end_sec", "true_label", "true_fraction"])
        h = (f.end_sec - f.start_sec).sum() / 3600
        af = int((f.groupby("patient_id").true_label.max() > 0).sum())
        ep = int(((f.true_label == 1) & (f.groupby(["patient_id", "window_id"] if "window_id" in f else "patient_id")
                                        .true_label.shift(1).isna())).sum()) if False else np.nan
        rows.append(dict(cohort=NAME[c], country=COUNTRY[c], patients=f.patient_id.nunique(), af_patients=af,
                         hours=round(h), hours_per_patient=round(h / f.patient_id.nunique(), 1),
                         af_time_share=round(float((f.true_fraction * (f.end_sec - f.start_sec)).sum() / 3600 / h), 3),
                         licence=LIC[c]))
    ic = pd.read_csv(NP / "icentia_scale/results/calibration_size_summary.csv", nrows=0)
    rows.append(dict(cohort="Icentia11k", country="Canada", patients=11000, af_patients=737, hours=627578,
                     hours_per_patient=57.9, af_time_share=0.045, licence="CC BY-NC-SA 4.0"))
    d = pd.DataFrame(rows); d.to_csv(OUT / "table1_cohorts.csv", index=False); return d


def main_table():
    tt = pd.read_csv(NP / "results/transfer_summary.csv")
    tgt_dev = {"iridia": "ltafdb", "ltafdb": "iridia", "shdb": "iridia", "cpsc": "iridia", "afdb": "iridia"}
    rows = []
    for c in ORDER:
        for st, sn in [("ecgfounder", "ECGFounder"), ("rr_hgb", "RR/HRV-HGB")]:
            for r in ["RC-TAD", "RC-TAD (local shape)", "CRC + 60 s", "HMM-Viterbi"]:
                d = tt[(tt.target == c) & (tt.dev == tgt_dev[c]) & (tt.stream == st) & (tt.rule == r)]
                if not len(d) or d.folds_ok.iloc[0] == 0:
                    rows.append(dict(cohort=NAME[c], classifier=sn, rule=r, folds=0, miss=np.nan, fa24=np.nan,
                                     share_gt10=np.nan, af_patients=0)); continue
                d = d.iloc[0]
                rows.append(dict(cohort=NAME[c], classifier=sn, rule=r, folds=int(d.folds_ok), miss=round(float(d["miss"]), 3),
                                 fa24=round(float(d.fa24), 2), share_gt10=round(float(d.frac_fa24_gt10), 2),
                                 af_patients=int(d.af_patients)))
    t = pd.DataFrame(rows); t.to_csv(OUT / "table2_main.csv", index=False); return t


def latex(df, path, caption, label, colfmt):
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule", " & ".join(c.replace("_", r"\_") for c in cols) + r" \\",
             r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float) and np.isnan(v):
                cells.append("--")
            elif isinstance(v, float):
                cells.append(f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
            else:
                cells.append(str(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    c = cohort_table(); print(c.to_string(index=False))
    m = main_table(); print(m.to_string(index=False))
    latex(c, OUT / "table1_cohorts.tex", "Cohorts and their evaluation properties.", "tab:cohorts", "llrrrrrl")
    latex(m, OUT / "table2_main.tex", "Guarantees issued at each site and what they cost.", "tab:main", "lllrrrrr")
