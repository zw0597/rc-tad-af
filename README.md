# RC-TAD: patient-level conformal risk control of missed atrial fibrillation episodes

Code and per-patient results for the manuscript
*Bounding missed atrial fibrillation episodes per patient: conformal risk control for long-term electrocardiogram monitoring*
(submitted to *Artificial Intelligence in Medicine*).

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
| `code/icentia_eval.py` | locked Icentia11k protocol (`results/icentia_protocol.json`) |
| `code/latency.py`, `code/qrs_auto.py` | online latency, automatic QRS detection |
| `code/make_tables.py`, `code/fig_*.py` | tables and figures of the manuscript |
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
