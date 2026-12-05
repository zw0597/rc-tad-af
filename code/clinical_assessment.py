#!/usr/bin/env python3
"""Clinical assessment and sex/age-based analyses of the held-out alert rules (AIIM revision).

1. Clinical endpoints per cohort, stream and rule, on the nested held-out decisions:
   - diagnostic yield: share of patients with >=1 reference episode in whom >=1 episode is detected;
   - episode sensitivity by duration (30 s-6 min, 6 min-1 h, >=1 h; 6 min is the device-detected
     subclinical AF threshold used in the ASSERT trial);
   - AF-time-weighted sensitivity: share of total AF time lying in detected episodes;
   - review workload: minutes of ECG flagged per 24 h and false alerts per 24 h;
   - AF-burden category agreement (<1 %, 1-10 %, >10 %).
2. Sex- and age-stratified held-out miss rate and false alerts (IRIDIA-AF only; LTAFDB and the cached
   Icentia11k subset carry no demographics), and a group-conditional (Mondrian) RC-TAD that calibrates
   the threshold separately within each sex, which bounds the miss rate within each group.
Outputs: runs/clinical_assessment.csv, runs/clinical_episode_strata.csv, runs/subgroup_iridia.csv
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import ROOT, R, counts_for, hmm_transitions, load, viterbi_mask

ALPHA = 0.10
RULES = ["Fixed 0.5", "Fixed 0.5 + 60 s", "HMM-Viterbi", "CRC + 60 s", "RC-TAD"]
STREAMS = ["ecgfounder", "rr_hgb"]
rng = np.random.default_rng(20261128)


def parse_shape(sh: str):
    t = ast.literal_eval(sh)
    return (True, tuple(t[1:])) if t[0] == "HMM" else (False, tuple(t))


def episode_durations(ds, frame, tl):
    if ds != "ltafdb":
        nnz = np.diff(tl.ep_cover.tocsr().indptr)
        return nnz * 30.0
    nat = pd.read_csv(R / "qa/ltafdb_annotation_manifest_v2_continuous/native_af_episodes.csv",
                      dtype={"subject_id": str, "source_record_id": str})
    nat = nat[nat["duration_sec"].astype(float) >= 30.0]
    recs = set(frame["source_record_id"].astype(str))
    d = [float(e.end_sec - e.start_sec) for e in nat.itertuples(index=False) if str(e.source_record_id) in recs]
    assert len(d) == tl.ep_cover.shape[0], (len(d), tl.ep_cover.shape)
    return np.asarray(d)


def heldout_masks(ds, stream, frame, tl):
    hm = pd.read_parquet(ROOT / f"streams_{ds}_hmm.parquet")
    q_hmm = np.nan_to_num(frame[["window_id"]].merge(hm, on="window_id", how="left")[f"{stream}__out"].to_numpy(float))
    p_raw = np.nan_to_num(frame[f"{stream}__out"].to_numpy(float))
    log = pd.read_csv(ROOT / f"decoder_{ds}" / "selection_log.csv")
    log = log[log.stream == stream]
    fold = frame["fold"].to_numpy(int)
    masks = {r: np.zeros(len(frame), bool) for r in RULES}
    for k in sorted(np.unique(fold)):
        rows = fold == k
        masks["Fixed 0.5"][rows] = al.decode(p_raw, 0.5, (0.0, 0, 1), tl)[rows]
        masks["Fixed 0.5 + 60 s"][rows] = al.decode(p_raw, 0.5, (0.0, 0, 2), tl)[rows]
        st1, st0 = hmm_transitions(frame, (frame["fold"] != k).to_numpy(), tl.seq_start)
        masks["HMM-Viterbi"][rows] = viterbi_mask(p_raw, tl.seq_start, np.flatnonzero(rows), st1, st0)[rows]
        for r in ("CRC + 60 s", "RC-TAD"):
            e = log[(log.rule == r) & (log.fold == k)].iloc[0]
            smoothed, shape = parse_shape(e["shape"])
            masks[r][rows] = al.decode(q_hmm if smoothed else p_raw, float(e["lambda"]), shape, tl)[rows]
    return masks


def boot_ci(values, stat=np.mean, reps=1000):
    v = np.asarray(values, float)
    b = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(reps)]
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def burden_cat(x):
    return np.digitize(np.asarray(x, float), [0.01, 0.10])


def clinical(ds):
    frame, tl = load(ds)
    dur = episode_durations(ds, frame, tl)
    cover = tl.ep_cover.tocsr()
    hours = tl.obs_sec / 3600.0
    rows, strata = [], []
    for stream in STREAMS:
        masks = heldout_masks(ds, stream, frame, tl)
        for r, m in masks.items():
            det = (cover @ m.astype(float)) >= al.COVERAGE - 1e-9
            pc = al.patient_counts(m, tl)
            n_ep, missed = pc[:, 0], pc[:, 1]
            af_pat = n_ep > 0
            yield_pat = (n_ep - missed)[af_pat] > 0
            flagged_min24 = 24 * 60 * (pc[:, 4] / 60.0) / 60.0 / hours  # pred_af_sec -> min per 24 h
            fa24 = 24 * pc[:, 3] / hours
            true_b = tl.true_af_sec / tl.obs_sec
            pred_b = pc[:, 4] / tl.obs_sec
            agree = burden_cat(true_b) == burden_cat(pred_b)
            # patient-cluster bootstrap for AF-time-weighted sensitivity
            ep_pat = tl.ep_patient
            af_time_det = np.bincount(ep_pat, weights=dur * det, minlength=len(tl.patients))
            af_time_all = np.bincount(ep_pat, weights=dur, minlength=len(tl.patients))
            idx = np.flatnonzero(af_pat)
            bs = []
            for _ in range(1000):
                ii = idx[rng.integers(0, len(idx), len(idx))]
                bs.append(af_time_det[ii].sum() / af_time_all[ii].sum())
            row = {"dataset": ds, "stream": stream, "rule": r,
                   "diagnostic_yield": float(yield_pat.mean()),
                   "diagnostic_yield_lo": boot_ci(yield_pat)[0], "diagnostic_yield_hi": boot_ci(yield_pat)[1],
                   "patients_missed_entirely": int((~yield_pat).sum()), "af_patients": int(af_pat.sum()),
                   "af_time_sensitivity": float(af_time_det.sum() / af_time_all.sum()),
                   "af_time_sensitivity_lo": float(np.quantile(bs, 0.025)),
                   "af_time_sensitivity_hi": float(np.quantile(bs, 0.975)),
                   "flagged_min24": float(flagged_min24.mean()), "fa24": float(fa24.mean()),
                   "burden_category_agreement": float(agree.mean())}
            for lo, hi, name in [(30, 360, "30s-6min"), (360, 3600, "6min-1h"), (3600, np.inf, ">=1h")]:
                sel = (dur >= lo) & (dur < hi)
                row[f"sens_{name}"] = float(det[sel].mean()) if sel.any() else np.nan
                row[f"n_{name}"] = int(sel.sum())
                strata.append({"dataset": ds, "stream": stream, "rule": r, "stratum": name,
                               "episodes": int(sel.sum()), "detected": int(det[sel].sum())})
            rows.append(row)
            print(ds, stream, r, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                                  if k not in ("dataset", "stream", "rule")}, flush=True)
    return rows, strata


def subgroups():
    frame, tl = load("iridia")
    meta = pd.read_csv(R / "data/raw/iridia-af/iridia-af-main/data/metadata.csv")
    meta = meta.groupby("patient_id").first()[["patient_sex", "patient_age"]]
    sex = meta.reindex(tl.patients)["patient_sex"].to_numpy()
    age = meta.reindex(tl.patients)["patient_age"].to_numpy(float)
    pat_fold = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
    out = []
    for stream in STREAMS:
        tabs = {r: pd.read_csv(ROOT / "decoder_iridia" / f"patients_{stream}_{r.replace(' ', '_')}.csv")
                .set_index("patient").reindex(tl.patients) for r in ["RC-TAD", "HMM-Viterbi", "CRC + 60 s"]}
        # group-conditional (Mondrian) RC-TAD: CRC within each sex on the tuning patients of that sex
        counts = counts_for("iridia", stream, frame, tl)
        log = pd.read_csv(ROOT / "decoder_iridia" / "selection_log.csv")
        log = log[(log.stream == stream) & (log.rule == "RC-TAD")]
        age_grp = np.where(age >= 75, ">=75", "<75")
        for vname, gvar in (("RC-TAD (sex-conditional)", sex), ("RC-TAD (age-conditional)", age_grp)):
            mond = pd.DataFrame(index=tl.patients, columns=["miss_rate", "fa24", "status"], dtype=object)
            for k in sorted(np.unique(pat_fold)):
                smoothed, shape = parse_shape(log[log.fold == k]["shape"].iloc[0])
                s_idx = (al.NS if smoothed else 0) + al.SHAPES.index(shape)
                for g in np.unique(gvar):
                    tune = np.flatnonzero((pat_fold != k) & (gvar == g))
                    test = np.flatnonzero((pat_fold == k) & (gvar == g))
                    info = al.select(counts[f"in{k}"], tl, tune, rule="crc", alpha=ALPHA, tail_weight=0.5,
                                     shapes=[s_idx])
                    d = al.patient_table(counts["out"][info["s"], info["l"]], tl, test).set_index("patient")
                    mond.loc[d.index, "miss_rate"] = d["miss_rate"].to_numpy()
                    mond.loc[d.index, "fa24"] = d["fa24"].to_numpy()
                    mond.loc[d.index, "status"] = info["status"]
            tabs[vname] = mond
        groups = {"female": sex == "female", "male": sex == "male",
                  "age <65": age < 65, "age 65-74": (age >= 65) & (age < 75), "age >=75": age >= 75,
                  "all": np.ones(len(sex), bool)}
        for r, t in tabs.items():
            for gname, gm in groups.items():
                mr = t["miss_rate"].to_numpy(float)[gm]
                fa = t["fa24"].to_numpy(float)[gm]
                mr = mr[~np.isnan(mr)]
                lo, hi = boot_ci(mr)
                flo, fhi = boot_ci(fa)
                out.append({"stream": stream, "rule": r, "group": gname, "patients": int(gm.sum()),
                            "miss_rate": float(mr.mean()), "miss_lo": lo, "miss_hi": hi,
                            "fa24": float(fa.mean()), "fa_lo": flo, "fa_hi": fhi,
                            "abstain_folds": int((t["status"] == "abstain").sum()) if "status" in t else 0})
                print(stream, r, gname, out[-1]["patients"], round(out[-1]["miss_rate"], 3),
                      f"[{lo:.3f},{hi:.3f}]", round(out[-1]["fa24"], 2), flush=True)
    return pd.DataFrame(out)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["subgroups"]:
        subgroups().to_csv(ROOT / "subgroup_iridia.csv", index=False)
        raise SystemExit
    rows, strata = [], []
    for ds in ["iridia", "ltafdb"]:
        r_, s_ = clinical(ds)
        rows += r_; strata += s_
    pd.DataFrame(rows).to_csv(ROOT / "clinical_assessment.csv", index=False)
    pd.DataFrame(strata).to_csv(ROOT / "clinical_episode_strata.csv", index=False)
    subgroups().to_csv(ROOT / "subgroup_iridia.csv", index=False)
