# rctad — calibrated atrial fibrillation alerts

`rctad` sits after any atrial fibrillation (AF) classifier that outputs a probability for consecutive ECG
windows (for example 30 s). It turns those probabilities into episode alerts and lets a monitoring service
**fix in advance the expected share of each patient's AF episodes that may be missed** (the miss-rate
target α). The threshold is calibrated on the service's own previously reported recordings. If the local data
cannot support the target, `rctad` **abstains** and says why, instead of issuing a rule.

## What you need

| Input | Columns | Used for |
|---|---|---|
| Calibration windows (previously reported recordings) | `patient_id, record_id, start_sec, end_sec, prob, af_fraction` | Calibrating the threshold. `af_fraction` is the share of the window inside reference AF (0–1), taken from the final reports. |
| New windows | `patient_id, record_id, start_sec, end_sec, prob` | Running the calibrated rule. |

Windows of one record must be consecutive. A new record starts a new sequence.

## Command line

```bash
pip install .
rctad calibrate reported.csv --alpha 0.10 --out report.json      # exit code 2 = abstained
rctad calibrate reported.csv --alpha 0.10 --group sex             # calibrate within each group
rctad apply new.csv --report report.json --out alerts.csv
```

## Python

```python
import pandas as pd, rctad
cal = pd.read_csv("reported.csv")
rule = rctad.Rule(delta=0.2, gap=2, dur=2, hmm=True, stay1=0.995, stay0=0.999)   # shape from development data
rep = rctad.calibrate(cal, alpha=0.10, rule=rule)
print(rep.status, rep.threshold, rep.expected_false_alerts_per_24h, rep.reason)
alerts = rctad.apply(pd.read_csv("new.csv"), rep)
```

The report records:
- the status (`ready` or `abstain`) and the threshold;
- the calibration miss rate and its calibrated bound `(n·miss + 1)/(n + 1)`;
- the expected false alerts per 24 h, with their 90th percentile and the share of patients above 10 per day;
- the minimum number of patients with AF that any admissible rule needs, `ceil(1/α − 1)`;
- the smallest attainable α with the current data.

## Guarantee and its conditions

For a future patient drawn from the same population as the calibration patients, the expected per-patient
episode miss rate of the selected rule is at most α (conformal risk control with the patient as the unit).
This rests on three conditions:

1. The decoder shape and the HMM transitions must be fixed **before** calibration: take them from development
   data or the classifier's training patients. If you let `rctad` estimate the transitions on the calibration
   patients, the report marks the guarantee as approximate.
2. Recalibrate after any change of device, classifier, firmware or referral population.
3. The guarantee is on the expected miss rate. A single calibration set can still produce a rule whose
   realised miss rate is above α. Audit a random sample of reports periodically.

## Decoder

The probability stream is optionally smoothed with a two-state hidden Markov model (offline, forward filter or
fixed lag). An alert opens when the stream exceeds the threshold λ and reaches λ + Δ, alerts separated by at
most `gap` windows are merged, and alerts shorter than `dur` windows are dropped. Raising λ can only remove
alerts, which is what makes the calibration valid.

## Reproducibility

`tests/test_equivalence.py` checks that the decoder, the endpoint accounting and the smoothers reproduce the
study's analysis code exactly on real recordings.

Licence: MIT.
