# RC-TAD: patient-level conformal risk control of missed atrial fibrillation episodes

Code, patient-level results and the calibration tool for the manuscript
*What an atrial fibrillation alert promises depends on how and where its rule was set*
(npj Digital Medicine submission; folders `npjdm/` and `rctad/`), and for the earlier single-cohort analyses (folders `code/`, `results/`).

## npj Digital Medicine analysis (`npjdm/`)
| Path | Content |
|---|---|
| `npjdm/code/build_rr_cohort.py` | 30-s window tables and 18 RR-interval features from the reference annotations (SHDB-AF, CPSC-2021, AFDB, Icentia11k) |
| `npjdm/code/streams_rr_npjdm.py`, `streams_ecgf_npjdm.py`, `embed_ecgfounder_npjdm.py`, `cache_waveforms.py`, `cnn_streams.py`, `merge_cnn_stream.py` | RR-interval, ECGFounder and from-scratch CNN probability streams under nested patient-grouped cross-fitting |
| `npjdm/code/g2_analysis.py` | evaluation-unit experiment (window-random vs patient-grouped folds), threshold drift, conventional rules (Fig. 2) |
| `code/run_decoders.py` (`AF66_DEV=target:dev`) | transferred shape, local shape, threshold-only and HMM-Viterbi rules at each site (Fig. 3, Table 2) |
| `npjdm/code/summarize_transfer.py` | certified-only summaries with patient bootstrap CIs; smallest attainable target |
| `npjdm/audit/deployment_audit.py` | eight published AF definitions on the same probabilities (Fig. 4) |
| `npjdm/icentia_scale/` | Icentia11k service emulation: window tables, RR stream, decoder counts, calibration-size study, case-mix analysis (Fig. 5, Table 3) |
| `npjdm/decoder_outputs/` | selection logs, per-patient outcome files and summaries for every site analysis |
| `npjdm/figures/`, `npjdm/paper/` | figure and table generators, reference builder (every DOI resolved via Crossref/DataCite) |

Abstaining folds are never reported as results: when conformal risk control abstains, the formal always-on fallback would look like zero missed episodes, so every summary filters on the selection-log status.

## Calibration tool (`rctad/`)
`pip install ./rctad`, then `rctad calibrate reported.csv --alpha 0.10` and `rctad apply new.csv --report report.json`.
The tool reports the threshold or the reason for abstention, the calibrated bound, the expected false alerts per 24 h and the smallest attainable target; `rctad/tests` checks exact equivalence with `code/alertlib.py` and `code/smooth_streams.py` (19 tests).

## Single-cohort analyses (`code/`, `results/`)
RC-TAD turns window-level AF probabilities into episode alerts with a temporal decoder
(HMM smoothing, hysteresis, gap merging, minimum duration) that is monotone in one threshold,
and calibrates that threshold on local patients by conformal risk control, so that the expected
per-patient episode miss rate of new patients is bounded by a pre-specified level.

## Contents
| Path | Content |
|---|---|
| `code/alertlib.py` | decoder family, episode/alert matching, CRC / LTT selection, abstention |
| `code/embeddings/` | frozen ECGFounder embedding extraction (central 10 s, 500 Hz) for IRIDIA-AF, LTAFDB and Icentia11k |
| `code/make_streams.py` | frozen ECGFounder and RR/HRV probability streams under nested patient-disjoint cross-fitting |
| `code/smooth_streams.py` | cross-fitted two-state HMM smoothing (forward-backward, forward filter, fixed lag) |
| `code/run_decoders.py` | nested evaluation of RC-TAD and all comparators |
| `code/validity.py` | finite-sample validity study (resampled calibration sets) |
| `code/compare_published.py` | Fitbit, Apple, implantable-monitor and window-conformal rules |
| `code/clinical_assessment.py` | diagnostic yield, duration-stratified sensitivity, burden, sex/age subgroups, Mondrian CRC |
| `code/robustness_extra.py` | ordered calibration, cross-site transfer, joint (two-budget) risk control |
| `code/temporal_iridia.py` | temporal validation on IRIDIA-AF (calibrate on earlier recordings, apply to later ones; `results/temporal_iridia.csv`) |
| `code/fig_calibration.py` | reliability of the held-out window probabilities (`results/probe_calibration.csv`) |
| `code/icentia_eval.py` | locked Icentia11k protocol (`results/icentia_protocol.json`) |
| `code/latency.py`, `code/qrs_auto.py` | online latency, automatic QRS detection |
| `code/make_tables.py`, `code/make_tables_ijmi.py`, `code/fig_*.py` | tables and figures of the manuscript |
| `code/make_checklists_ijmi.py` | IJMEDI and TRIPOD+AI reporting checklists |
| `folds/` | patient-to-outer-fold assignment for each cohort |
| `results/` | per-patient endpoint files, selection logs, summaries for every table and figure |

## Data
All databases are public: IRIDIA-AF (Zenodo, doi:10.5281/zenodo.8405941), the Long-Term AF Database
and Icentia11k (PhysioNet), and the PhysioNet/CinC 2017 Challenge. ECGFounder weights are released by
their developers. Raw ECG is not redistributed here.

## Reproduction
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export AF66_DATA_ROOT=/path/to/raw_data   # contains data/raw/iridia-af, ltafdb, icentia11k
export AF66_WORK=$PWD
python code/embeddings/run_iridia_allwindow_foundation_probe.py --help   # embeddings (ECGFounder checkpoint)
python code/make_streams.py               # probability streams from the embeddings
python code/smooth_streams.py
python code/run_decoders.py iridia && python code/run_decoders.py ltafdb
python code/validity.py; python code/compare_published.py
python code/clinical_assessment.py; python code/robustness_extra.py
python code/make_tables.py
```
Every number in the manuscript can be checked against the CSV files in `results/` without
re-running the pipeline.

## License
MIT (code). Result files are released under CC BY 4.0.

## Data location

Scripts read the raw databases from `$AF_DATA_ROOT/data/raw/<database>` (default `~/af_data`); set `IRIDIA_METADATA` to the `metadata.csv` of the IRIDIA-AF release for the quasi-prospective analysis.
