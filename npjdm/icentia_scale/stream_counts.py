#!/usr/bin/env python3
"""Icentia11k scale study, step 2: RR-HGB stream + HMM smoothing + per-patient decoder counts.

Classifier: identical RR-HGB to the other cohorts (same features and hyperparameters), 5 AF-stratified patient
folds; out-of-fold probability for every window. Training sets are capped at TRAIN_CAP windows per class
(seeded) because the cohort has ~10^8 windows; this changes cost, not the model family.
Smoother: two-state HMM, stay probabilities from the training folds' reference labels (cross-fitted).
Counts: alertlib.grid_counts for every shape x lambda, raw and HMM-smoothed, per 250-patient block.
Outputs in icentia_scale/: pred/block_*.parquet, counts/block_*.npz, folds.csv, transitions.json
Usage: stream_counts.py train | counts
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, str(Path.home() / "af66_work/scripts"))
import alertlib as al  # noqa: E402
import smooth_streams as ss  # noqa: E402

D = Path.home() / "af66_work/npjdm/icentia_scale"
FEAT = ["n_rr", "mean_rr", "std_rr", "cv_rr", "median_rr", "iqr_rr", "min_rr", "max_rr", "range_rr", "rmssd",
        "rmssd_norm", "pnn50", "pnn100", "mad_rr", "diff_std", "diff_median_abs", "short_rr_fraction",
        "long_rr_fraction"]
SEED, TRAIN_CAP = 20261128, 750_000


def blocks():
    return sorted((D / "blocks").glob("block_*.parquet"))


def train():
    cols = ["patient_id", "record_id", "start_sec", "true_label"] + FEAT
    df = pd.concat([pd.read_parquet(b, columns=cols) for b in blocks()], ignore_index=True)
    af = df.groupby("patient_id").true_label.max()
    rng = np.random.default_rng(SEED); fold = {}
    for grp in (af[af > 0].index.to_numpy(), af[af == 0].index.to_numpy()):
        g = np.sort(grp); rng.shuffle(g)
        for i, p in enumerate(g):
            fold[p] = i % 5
    pd.Series(fold, name="fold").rename_axis("patient_id").to_csv(D / "folds.csv")
    f = df.patient_id.map(fold).to_numpy(int); y = df.true_label.to_numpy(int)
    (D / "models").mkdir(exist_ok=True); trans = {}
    for j in range(5):
        tr = np.flatnonzero(f != j); idx = []
        for c in (0, 1):
            ic = tr[y[tr] == c]; idx.append(rng.choice(ic, min(len(ic), TRAIN_CAP), replace=False))
        idx = np.sort(np.concatenate(idx)); t = time.time()
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, l2_regularization=0.02, max_leaf_nodes=31,
                                           class_weight="balanced", random_state=SEED)
        m.fit(df[FEAT].to_numpy(np.float32)[idx], y[idx]); joblib.dump(m, D / "models" / f"hgb_fold{j}.joblib")
        # HMM transitions from the reference labels of the training folds (all their windows)
        sub = df.loc[f != j, ["patient_id", "record_id", "start_sec", "true_label"]].sort_values(["patient_id", "record_id", "start_sec"])
        sub["seq_code"] = pd.factorize(sub.patient_id + "|" + sub.record_id)[0]
        trans[j] = ss.transitions(sub)
        print(f"fold {j}: train windows {len(idx):,} {time.time() - t:.0f}s transitions {trans[j]}", flush=True)
    (D / "transitions.json").write_text(json.dumps(trans))


def block_counts(b):
    dst = D / "counts" / (b.stem + ".npz")
    if dst.exists():
        return b.stem, "skip"
    fold = pd.read_csv(D / "folds.csv", index_col=0).fold.to_dict()
    trans = {int(k): v for k, v in json.loads((D / "transitions.json").read_text()).items()}
    df = pd.read_parquet(b)
    df = df.rename(columns={"af_fraction": "true_fraction"}).assign(seq_id=lambda x: x.record_id)
    df["fold"] = df.patient_id.map(fold).astype(int)
    tl = al.build_timeline(df[["patient_id", "seq_id", "start_sec", "end_sec", "true_label", "true_fraction", "fold"] + FEAT])
    f = tl.frame; p = np.full(len(f), np.nan)
    for j in range(5):
        r = (f.fold == j).to_numpy()
        if r.any():
            p[r] = joblib.load(D / "models" / f"hgb_fold{j}.joblib").predict_proba(f.loc[r, FEAT].to_numpy(np.float32))[:, 1]
    ph = np.full(len(f), np.nan)
    for j in range(5):
        r = (f.fold == j).to_numpy()
        if r.any():
            ph[r] = ss.forward_backward(p, tl.seq_code, *trans[j])[r]
    (D / "pred").mkdir(exist_ok=True)
    pd.DataFrame({"patient_id": f.patient_id, "seq_id": f.seq_id, "start_sec": f.start_sec, "true_label": f.true_label,
                  "true_fraction": f.true_fraction, "fold": f.fold, "p": p.astype(np.float32), "p_hmm": ph.astype(np.float32)}
                 ).to_parquet(D / "pred" / f"{b.stem}.parquet", index=False)
    raw = al.grid_counts(p, tl).astype(np.float32); hmm = al.grid_counts(ph, tl).astype(np.float32)
    (D / "counts").mkdir(exist_ok=True)
    np.savez_compressed(dst, raw=raw, hmm=hmm, patients=tl.patients, obs_sec=tl.obs_sec, true_af_sec=tl.true_af_sec,
                        fold=f.groupby(tl.patient_code).fold.first().to_numpy())
    return b.stem, f"windows {len(f):,} episodes {tl.ep_cover.shape[0]}"


def counts():
    with Pool(8) as pool:
        for name, msg in pool.imap_unordered(block_counts, blocks()):
            print(name, msg, flush=True)


if __name__ == "__main__":
    {"train": train, "counts": counts}[sys.argv[1]]()
