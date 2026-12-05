#!/usr/bin/env python3
"""Build fully nested, patient-disjoint AF probability streams.

For every window in outer fold j we produce
  p_out      : probability from a probe trained on all folds != j
  p_in{k}    : probability from a probe trained on folds not in {j, k}
               (k != j).  When fold k is the outer test fold, these are the
               inner out-of-fold probabilities of the tuning patients, so the
               decoder for fold k never sees a probability produced by a model
               that was trained on fold-k patients.
Streams: ECGFounder frozen embedding + logistic probe, RR/HRV + HGB.
"""
from __future__ import annotations
import os

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

R = Path(os.environ.get("AF66_DATA_ROOT", "./data_root"))
SEED = 20261128


def load_iridia() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    man = pd.read_csv(
        R / "qa/iridia_rr_ml_patient_cv_full/manifests/dataset_manifest.csv",
        usecols=["patient_id", "source_record_id", "source_file", "window_id", "start_sec", "end_sec", "rhythm_label"],
    )
    man["true_label"] = man["rhythm_label"].str.upper().isin(["AF", "AFIB", "AFL"]).astype(int)
    man["seq_id"] = man["source_file"].map(lambda s: Path(s).stem)
    man["true_fraction"] = man["true_label"].astype(float)
    man["include"] = 1
    folds = pd.read_csv(
        R / "qa/iridia_rr_ml_patient_cv_full/manifests/fold_assignments.csv",
        usecols=["fold", "partition", "patient_id"],
    )
    folds = folds[folds["partition"] == "test"].drop_duplicates("patient_id")[["patient_id", "fold"]]
    man = man.merge(folds, on="patient_id", how="left", validate="many_to_one")
    assert man["fold"].notna().all()
    rec = pd.read_csv(R / "qa/iridia_allwindow_ecgfounder_uniqueonce_full/embedding_records.csv",
                      usecols=["embedding_index", "window_id", "true_label"])
    man = man.merge(rec.rename(columns={"true_label": "emb_label"}), on="window_id", how="left", validate="one_to_one")
    assert man["embedding_index"].notna().all() and (man["emb_label"] == man["true_label"]).all()
    emb = np.load(R / "qa/iridia_allwindow_ecgfounder_uniqueonce_full/embeddings.npy", mmap_mode="r")
    rr = pd.read_csv(R / "qa/iridia_rr_ml_patient_cv_full/features/iridia_rr_window_features.csv")
    assert len(rr) == len(man) and (rr["true_label"].to_numpy() == man["true_label"].to_numpy()).all()
    rr_x = rr.drop(columns=["row_index", "true_label"]).to_numpy(dtype=np.float32)
    feats = {"ecgfounder": ("emb", emb, man["embedding_index"].to_numpy(int)), "rr_hgb": ("rr", rr_x, np.arange(len(man)))}
    man["dataset"] = "IRIDIA-AF"
    return man, feats


def load_ltafdb() -> tuple[pd.DataFrame, dict]:
    man = pd.read_csv(
        R / "qa/ltafdb_annotation_manifest_v2_continuous/window_manifest.csv",
        dtype={"patient_id": str, "subject_id": str, "source_record_id": str, "window_id": str},
    )
    man["include"] = man["include_for_window_metrics"].astype(int)
    man["true_fraction"] = man["af_fraction"].astype(float)
    man["seq_id"] = man["source_record_id"]
    rec = pd.read_csv(R / "qa/ltafdb_allwindow_ecgfounder_frozen_probe_v1/embedding_records.csv",
                      dtype={"window_id": str}, usecols=["embedding_index", "window_id", "true_label"])
    man = man.merge(rec.rename(columns={"true_label": "emb_label"}), on="window_id", how="left", validate="one_to_one")
    assert man["embedding_index"].notna().all()
    emb = np.load(R / "qa/ltafdb_allwindow_ecgfounder_frozen_probe_v1/embeddings.npy", mmap_mode="r")
    rr = pd.read_csv(R / "qa/ltafdb_rr_oof_baselines_v2_continuous/rr_features.csv", dtype={"window_id": str})
    rr = man[["window_id"]].merge(rr, on="window_id", how="left", validate="one_to_one")
    rr_x = rr.drop(columns=["window_id"]).to_numpy(dtype=np.float32)
    feats = {"ecgfounder": ("emb", emb, man["embedding_index"].to_numpy(int)), "rr_hgb": ("rr", rr_x, np.arange(len(man)))}
    man["dataset"] = "LTAFDB"
    return man, feats


def load_icentia() -> tuple[pd.DataFrame, dict]:
    """Icentia11k: 267 patients (20 with AF), contiguous 30-s windows within each source segment;
    ECGFounder embeddings only (beat-level RR features are not part of the cached release)."""
    q = R / "qa/icentia11k_allwindow_ecgfounder_uniqueonce_full"
    man = pd.read_csv(q / "embedding_records.csv", dtype={"patient_id": str, "source_record_id": str, "window_id": str})
    parts = man["window_id"].str.rsplit("_", n=2, expand=True)
    man["start_sec"] = parts[1].astype(float) / 250.0
    man["end_sec"] = parts[2].astype(float) / 250.0
    man["true_label"] = man["true_label"].astype(int)
    man["true_fraction"] = man["true_label"].astype(float)
    man["include"] = 1
    man["seq_id"] = man["source_record_id"]
    folds = pd.read_csv(R / "qa/icentia11k_allwindow_source_url_manifest_v2_valid/fold_assignments.csv",
                        usecols=["fold", "partition", "patient_id"], dtype={"patient_id": str})
    folds = folds[folds["partition"] == "test"].drop_duplicates("patient_id")[["patient_id", "fold"]]
    man = man.merge(folds, on="patient_id", how="left", validate="many_to_one")
    assert man["fold"].notna().all()
    emb = np.load(q / "embeddings.npy", mmap_mode="r")
    feats = {"ecgfounder": ("emb", emb, man["embedding_index"].to_numpy(int))}
    man["dataset"] = "Icentia11k"
    return man, feats


def fit_predict(kind: str, x_train: np.ndarray, y_train: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    if kind == "emb":
        scaler = StandardScaler().fit(x_train)
        model = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")
        model.fit(scaler.transform(x_train), y_train)
        return model.predict_proba(scaler.transform(x_pred))[:, 1]
    model = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.06, l2_regularization=0.02, max_leaf_nodes=31,
        class_weight="balanced", random_state=SEED,
    )
    model.fit(x_train, y_train)
    return model.predict_proba(x_pred)[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["iridia", "ltafdb", "icentia"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rr-auto", action="store_true", help="RR/HRV stream from automatic QRS detection only")
    args = ap.parse_args()
    man, feats = {"iridia": load_iridia, "ltafdb": load_ltafdb, "icentia": load_icentia}[args.dataset]()
    if args.rr_auto:
        # RR/HRV from automatic QRS detection (qrs_auto.py): same 18 features for both cohorts, HGB probe
        auto = pd.read_parquet(Path(args.out).parent / f"rr_auto_{args.dataset}.parquet")
        auto["window_id"] = auto["window_id"].astype(str)
        x = man[["window_id"]].astype({"window_id": str}).merge(auto, on="window_id", how="left", validate="one_to_one")
        assert x["n_rr"].notna().mean() > 0.95, x["n_rr"].notna().mean()
        feats = {"rr_auto": ("rr", x.drop(columns=["window_id"]).to_numpy(np.float32), np.arange(len(man)))}
    man["fold"] = man["fold"].astype(int)
    folds = sorted(man["fold"].unique())
    y = man["true_label"].to_numpy(int)
    fold = man["fold"].to_numpy(int)
    trainable = man["include"].to_numpy(int) == 1
    out = man[["dataset", "patient_id", "source_record_id", "seq_id", "window_id", "start_sec", "end_sec",
               "true_label", "true_fraction", "include", "fold"]].copy()
    for name, (kind, matrix, index) in feats.items():
        p_out = np.full(len(man), np.nan)
        p_in = {k: np.full(len(man), np.nan) for k in folds}

        def rows(mask: np.ndarray) -> np.ndarray:
            return np.asarray(matrix[np.sort(index[mask])] if kind == "emb" else matrix[index[mask]], dtype=np.float32)

        # emb rows must be gathered in mask order; build a mapping that preserves order
        def gather(mask: np.ndarray) -> np.ndarray:
            sel = index[mask]
            if kind == "emb":
                order = np.argsort(sel)
                block = np.asarray(matrix[sel[order]], dtype=np.float32)
                inv = np.empty_like(order)
                inv[order] = np.arange(len(order))
                return block[inv]
            return np.asarray(matrix[sel], dtype=np.float32)

        for j in folds:
            tr = trainable & (fold != j)
            te = fold == j
            p_out[te] = fit_predict(kind, gather(tr), y[tr], gather(te))
            print(f"{args.dataset} {name} outer fold {j} done", flush=True)
        for j, k in itertools.combinations(folds, 2):
            tr = trainable & (fold != j) & (fold != k)
            pred_mask = (fold == j) | (fold == k)
            prob = fit_predict(kind, gather(tr), y[tr], gather(pred_mask))
            pm_idx = np.flatnonzero(pred_mask)
            fj = fold[pm_idx]
            # window in fold j gets p_in[k]; window in fold k gets p_in[j]
            p_in[k][pm_idx[fj == j]] = prob[fj == j]
            p_in[j][pm_idx[fj == k]] = prob[fj == k]
            print(f"{args.dataset} {name} pair ({j},{k}) done", flush=True)
        out[f"{name}__out"] = p_out.astype(np.float32)
        for k in folds:
            out[f"{name}__in{k}"] = p_in[k].astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print("wrote", args.out, out.shape)


if __name__ == "__main__":
    main()
