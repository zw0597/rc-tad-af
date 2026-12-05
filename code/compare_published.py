#!/usr/bin/env python3
"""Published alerting rules from recent studies, applied to the same nested probability streams.

* Fitbit Heart Study IHRD (Lubitz et al., 2022): 5-min tachograms every 2.5 min; an irregular-rhythm
  detection requires 11 consecutive irregular tachograms (>= 30 min). Adapted to ECG: a tachogram
  spans ten 30-s windows (step five) and is irregular when its mean AF probability is >= 0.5.
* Apple Heart Study confirmation (Perez et al., 2019): notification when 5 of 6 sequential tachograms
  are irregular. Adapted: alert while at least 5 of 6 consecutive 30-s windows have p >= 0.5.
* Implantable loop recorder (Sarkar et al., 2008): AF declared over 2-min evaluation periods;
  adapted as p >= 0.5 sustained for >= 2 min.
* Local window-level conformal recalibration (Abbasi et al., 2026): threshold chosen on the local
  tuning patients' AF windows by split conformal so that the window-level AF miss rate is <= alpha
  (window = exchangeable unit), then plain thresholding.
All rules are evaluated on outer-test probabilities p_out of each fold; tuning uses p_in{k} only.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import ROOT, bootstrap, load

ALPHA = 0.10
WIN_PER_TACHO, TACHO_STEP, N_TACHO = 10, 5, 11     # 5-min tachogram, 2.5-min step, 11 consecutive
APPLE_K, APPLE_N = 5, 6
ILR_WINDOWS = 4                                      # 2 min of 30-s windows


def seq_bounds(tl):
    st = np.flatnonzero(tl.seq_start)
    return list(zip(st, list(st[1:]) + [len(tl.seq_start)]))


def fitbit_mask(p, tl, lam=0.5):
    """Tachograms of 10 windows every 5 windows; irregular if mean probability >= lam; alert over runs of
    >= 11 consecutive irregular tachograms. Monotone: the alert set shrinks as lam grows."""
    out = np.zeros(len(p), bool)
    for a, b in seq_bounds(tl):
        n = b - a
        if n < WIN_PER_TACHO:
            continue
        starts = np.arange(0, n - WIN_PER_TACHO + 1, TACHO_STEP)
        cs = np.r_[0, np.cumsum(p[a:b])]
        irr = (cs[starts + WIN_PER_TACHO] - cs[starts]) / WIN_PER_TACHO >= lam
        s_, e_ = al.runs_with_breaks(irr, np.r_[True, np.zeros(len(irr) - 1, bool)])
        for s, e in zip(s_, e_):
            if e - s >= N_TACHO:
                out[a + starts[s]: a + starts[e - 1] + WIN_PER_TACHO] = True
    return out


def apple_mask(p, tl, lam=0.5):
    """Alert on every block of 6 consecutive windows (within a sequence) with >= 5 windows p >= lam."""
    pos = (p >= lam).astype(np.int32)
    seqc = tl.seq_code
    cs = np.r_[0, np.cumsum(pos)]
    e = np.arange(APPLE_N, len(p) + 1)                 # block = [e-6, e)
    same = seqc[e - APPLE_N] == seqc[e - 1]
    ok = e[same & ((cs[e] - cs[e - APPLE_N]) >= APPLE_K)]
    d = np.zeros(len(p) + 1, np.int32)
    np.add.at(d, ok - APPLE_N, 1); np.add.at(d, ok, -1)
    return np.cumsum(d[:-1]) > 0


def ilr_mask(p, tl, lam=0.5):
    return al.decode(p, lam, (0.0, 0, ILR_WINDOWS), tl)


RULE_FN = {"Fitbit IHRD (30 min)": fitbit_mask, "Apple 5-of-6": apple_mask, "ILR 2-min rule": ilr_mask}


def conformal_threshold(scores, alpha):
    s = np.sort(scores[np.isfinite(scores)])
    k = int(np.floor(alpha * (len(s) + 1)))
    return float(s[k - 1]) if k >= 1 else 0.0


def main(dataset):
    frame, tl = load(dataset)
    out_dir = ROOT / f"decoder_{dataset}"
    pat_fold = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
    rows, deltas, logs = [], [], []
    for stream in ("ecgfounder", "rr_hgb"):
        p_out = np.nan_to_num(frame[f"{stream}__out"].to_numpy(float), nan=0.0)
        masks = {r: fn(p_out, tl) for r, fn in RULE_FN.items()}
        tables = {r: al.patient_table(al.patient_counts(m, tl), tl, np.arange(len(tl.patients)))
                  for r, m in masks.items()}
        conf = []
        for k in sorted(np.unique(pat_fold)):
            test = np.flatnonzero(pat_fold == k)
            m = ((frame["fold"] != k) & (frame["include"] == 1) & (frame["true_label"] == 1)).to_numpy()
            thr = conformal_threshold(frame.loc[m, f"{stream}__in{k}"].to_numpy(float), ALPHA)
            logs.append({"dataset": dataset, "stream": stream, "fold": int(k), "rule": "Window conformal",
                         "threshold": thr, "n_af_windows": int(m.sum())})
            d = al.patient_table(al.patient_counts(al.decode(p_out, thr, (0.0, 0, 1), tl), tl), tl, test)
            d["fold"] = k
            conf.append(d)
        tables["Window conformal (local)"] = pd.concat(conf, ignore_index=True)
        # CRC-calibrated versions: same local procedure as RC-TAD (tuning patients, CRC admissible set, J)
        folds = sorted(np.unique(pat_fold))
        for r, fn in RULE_FN.items():
            def grid(p):
                p = np.nan_to_num(p.astype(float), nan=0.0)
                return np.stack([al.patient_counts(np.ones(len(p), bool) if lam <= 0 else fn(p, tl, float(lam)), tl)
                                 for lam in al.LAMBDAS])[None]
            c_out = grid(frame[f"{stream}__out"].to_numpy())
            parts = []
            for k in folds:
                tune, test = np.flatnonzero(pat_fold != k), np.flatnonzero(pat_fold == k)
                info = al.select(grid(frame[f"{stream}__in{k}"].to_numpy()), tl, tune, rule="crc", alpha=ALPHA,
                                 tail_weight=0.5, shapes=[0])
                d = al.patient_table(c_out[0, info["l"]], tl, test)
                d["fold"] = k
                parts.append(d)
                logs.append({"dataset": dataset, "stream": stream, "fold": int(k), "rule": r + " + CRC",
                             "threshold": info["lambda"], "status": info["status"], "n_cal": info["n_cal"]})
            tables[r + " + CRC"] = pd.concat(parts, ignore_index=True)
            print(dataset, stream, r, "+ CRC done", flush=True)
        ref = pd.read_csv(out_dir / f"patients_{stream}_RC-TAD.csv", dtype={"patient": str}).sort_values("patient").reset_index(drop=True)
        tables = {r: t.sort_values("patient").reset_index(drop=True) for r, t in tables.items()}
        assert all((t["patient"].astype(str).to_numpy() == ref["patient"].astype(str).to_numpy()).all()
                   for t in tables.values())
        tables = {"RC-TAD": ref, **tables}
        for r, t in tables.items():
            if r != "RC-TAD":
                t.to_csv(out_dir / f"patients_{stream}_{r.replace(' ', '_').replace('/', '')}.csv", index=False)
        summ, dl = bootstrap(tables, "RC-TAD", 1000, 20261128)
        summ.insert(0, "stream", stream); dl.insert(0, "stream", stream)
        rows.append(summ); deltas.append(dl)
        print(dataset, stream)
        print(summ[["rule", "patient_miss_rate", "episode_sensitivity", "episode_ppv", "fa24_mean",
                    "fa24_cvar90", "fp_min24"]].round(4).to_string(index=False), flush=True)
    pd.concat(rows).to_csv(out_dir / "published_rules.csv", index=False)
    pd.concat(deltas).to_csv(out_dir / "published_rules_paired.csv", index=False)
    pd.DataFrame(logs).to_csv(out_dir / "published_rules_log.csv", index=False)


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["iridia", "ltafdb"]:
        main(ds)
