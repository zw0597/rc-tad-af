#!/usr/bin/env python3
"""Deployment audit: published AF alert definitions applied unchanged to the same probability streams.

Definitions (window = 30 s; 'irregular' = classifier probability >= threshold):
  ESC 30 s        clinical AF >= 30 s on ECG                 -> run of >= 1 window at p>=0.5
  60-s convention                                            -> run of >= 2 windows
  ICM 2 min       insertable monitor, 2-min decisions         -> run of >= 4 windows
                  (Sarkar 2008 IEEE TBME; Purerfellner 2014 Heart Rhythm)
  Device 6 min    ASSERT/NOAH-AFNET 8/ARTESIA SCAF >= 6 min    -> run of >= 12 windows
  Apple 5-of-6    1-min tachograms every 2 h; after an irregular one every 15 min; notify when 5 of 6
                  sequential tachograms irregular; reset after 2 non-irregular (Apple white paper 2020;
                  Perez NEJM 2019). Tachogram = 2 windows, irregular if mean p>=0.5. Alert state spans the
                  first to the last irregular tachogram of a notifying cycle and persists while tachograms
                  stay irregular. Assumes the signal is always measurable (no motion gating).
  Fitbit 11/11    5-min tachograms overlapping 50%; notify after 11 consecutive irregular (>=30 min)
                  (Lubitz Circulation 2022). Tachogram = 10 windows, step 5 windows, irregular if mean p>=0.5.
                  Alert state spans the irregular run.
  Window conformal  per-window split conformal: lambda = alpha-quantile of AF-window scores on the
                  calibration folds (window-level miss <= alpha), alert at every window >= lambda
  Window-F1       threshold maximising window F1 on the calibration folds, alert at every window >= lambda
Calibrated thresholds use the nested in{k} predictions of the other folds (same design as run_decoders.py).
Accounting identical to the main analysis (alertlib.patient_counts).
Usage: deployment_audit.py <dataset> <stream>[,stream...] [tag]
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts"))
import alertlib as al  # noqa: E402

OUT = Path.home() / "af66_work/npjdm/audit"
ALPHA = 0.10
# minimum episode length each definition is designed to detect (s); Apple: 5 tachograms >= 15 min apart -> >= 60 min
QUAL = {"ESC 30 s": 30, "60-s convention": 60, "ICM 2 min": 120, "Device 6 min": 360, "Apple 5-of-6": 3600,
        "Fitbit 11/11": 1800, "Window conformal": 30, "Window-F1": 30}


def runs(mask, seq_start):
    return al.runs_with_breaks(mask, seq_start)


def to_mask(n, starts, ends):
    out = np.zeros(n + 1, np.int32); np.add.at(out, starts, 1); np.add.at(out, ends, -1)
    return np.cumsum(out[:-1]) > 0


def seq_bounds(tl):
    s = np.flatnonzero(tl.seq_start); return s, np.r_[s[1:], len(tl.seq_start)]


def apple(p, tl, thr=0.5):
    mask = np.zeros(len(p), bool)
    for a, b in zip(*seq_bounds(tl)):
        t = a; cyc = []  # list of (start, irregular)
        nonirr = 0; notified = False; state_start = None
        while t + 2 <= b:
            irr = p[t:t + 2].mean() >= thr
            if not cyc and not irr:
                t += 240; continue                       # baseline: every 2 h
            cyc.append((t, irr)); nonirr = nonirr + (not irr)
            if notified:
                if irr:
                    mask[state_start:t + 2] = True
                else:
                    notified = False; cyc = []; nonirr = 0; t += 240; continue
            elif sum(i for _, i in cyc[-6:]) >= 5:
                irr_t = [s for s, i in cyc if i]
                state_start = irr_t[0]; mask[state_start:t + 2] = True; notified = True
            elif nonirr >= 2:
                cyc = []; nonirr = 0; t += 240; continue
            t += 30                                      # cascade: every 15 min
    return mask


def fitbit(p, tl, thr=0.5, need=11):
    mask = np.zeros(len(p), bool)
    for a, b in zip(*seq_bounds(tl)):
        starts = np.arange(a, b - 9, 5)
        if len(starts) == 0:
            continue
        cs = np.r_[0, np.cumsum(p[a:b])]
        irr = (cs[starts - a + 10] - cs[starts - a]) / 10 >= thr
        i = 0
        while i < len(irr):
            if not irr[i]:
                i += 1; continue
            j = i
            while j < len(irr) and irr[j]:
                j += 1
            if j - i >= need:
                mask[starts[i]:starts[j - 1] + 10] = True
            i = j
    return mask


def f1_threshold(score, y):
    grid = np.arange(0.05, 0.96, 0.025)
    best, bt = -1, 0.5
    for g in grid:
        pr = score >= g; tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = ((~pr) & (y == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best:
            best, bt = f1, g
    return bt


def conformal_threshold(score, y, alpha=ALPHA):
    s = np.sort(score[y == 1]); n = len(s)
    k = int(np.floor(alpha * (n + 1)))
    return float(s[k - 1]) if k >= 1 else 0.0


def main(dataset, streams, tag=""):
    os.environ["AF66_TAG"] = tag
    import run_decoders as rd  # noqa: E402  (reads AF66_TAG at import)
    frame, tl = rd.load(dataset)
    fold = frame["fold"].to_numpy(int); folds = sorted(np.unique(fold))
    y = frame["true_label"].to_numpy(int)
    rows, per = [], []
    for st in streams:
        p = np.nan_to_num(frame[f"{st}__out"].to_numpy(float))
        rules = {"ESC 30 s": al.decode(p, 0.5, (0.0, 0, 1), tl), "60-s convention": al.decode(p, 0.5, (0.0, 0, 2), tl),
                 "ICM 2 min": al.decode(p, 0.5, (0.0, 0, 4), tl), "Device 6 min": al.decode(p, 0.5, (0.0, 0, 12), tl),
                 "Apple 5-of-6": apple(p, tl), "Fitbit 11/11": fitbit(p, tl)}
        for name, fn in (("Window conformal", conformal_threshold), ("Window-F1", f1_threshold)):
            m = np.zeros(len(p), bool); lams = []
            for k in folds:
                cal = fold != k
                lam = fn(np.nan_to_num(frame.loc[cal, f"{st}__in{k}"].to_numpy(float)), y[cal]); lams.append(lam)
                mk = al.decode(p, lam, (0.0, 0, 1), tl) if lam > 0 else np.ones(len(p), bool)
                m[fold == k] = mk[fold == k]
            rules[name] = m
            print(dataset, st, name, "thresholds", np.round(lams, 3), flush=True)
        ep_sec = np.diff(tl.ep_cover.indptr) * 30.0          # episode length (windows x 30 s)
        for name, mask in rules.items():
            det = (tl.ep_cover @ mask.astype(float)) >= al.COVERAGE - 1e-9
            q = ep_sec >= QUAL[name]
            npat = len(tl.patients)
            nq = np.bincount(tl.ep_patient[q], minlength=npat); mq = np.bincount(tl.ep_patient[q], weights=~det[q], minlength=npat)
            qmiss = mq[nq > 0] / nq[nq > 0]
            c = al.patient_counts(mask, tl)
            d = al.patient_table(c, tl, np.arange(len(tl.patients)))
            d.insert(0, "rule", name); d.insert(0, "stream", st); d.insert(0, "dataset", dataset)
            per.append(d)
            af = d[d.n_ep > 0]
            rows.append(dict(dataset=dataset, stream=st, rule=name, patients=len(d), af_patients=len(af),
                             patient_miss_rate=af.miss_rate.mean(), share_patients_miss_gt_alpha=(af.miss_rate > ALPHA).mean(),
                             episode_sensitivity=1 - af.missed.sum() / af.n_ep.sum(),
                             fa24_mean=d.fa24.mean(), fa24_p90=d.fa24.quantile(0.9), frac_fa24_gt10=(d.fa24 > 10).mean(),
                             fp_min24=d.fp_min24.mean(), qual_min_sec=QUAL[name], qual_af_patients=int((nq > 0).sum()),
                             qual_patient_miss_rate=float(qmiss.mean()) if len(qmiss) else np.nan,
                             qual_share_miss_gt_alpha=float((qmiss > ALPHA).mean()) if len(qmiss) else np.nan,
                             qual_episode_sensitivity=float(1 - mq.sum() / max(nq.sum(), 1))))
    sm = pd.DataFrame(rows); suf = f"_{tag}" if tag else ""
    sm.to_csv(OUT / f"audit_{dataset}{suf}.csv", index=False)
    pd.concat(per).to_csv(OUT / f"audit_patients_{dataset}{suf}.csv", index=False)
    print(sm.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3] if len(sys.argv) > 3 else "")
