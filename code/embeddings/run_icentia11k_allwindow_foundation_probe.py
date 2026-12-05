#!/usr/bin/env python3
"""Run an all-window Icentia11k frozen-probe evaluation with one embedding pass.

The sampled Icentia runners extract train/valid/test windows independently for
each fold. For the all-window scaffold this would repeat the same raw waveform
windows five times. This runner extracts embeddings for each unique window once,
then evaluates the fold assignment table from those cached embeddings.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch


PREDICTION_FIELDNAMES = [
    "dataset",
    "protocol",
    "repeat_seed",
    "fold",
    "partition",
    "patient_id",
    "source_record_id",
    "window_id",
    "true_label",
    "method",
    "predicted_probability",
    "threshold",
    "predicted_label",
]

REQUIRED_MANIFEST = {
    "dataset",
    "patient_id",
    "source_record_id",
    "window_id",
    "source_file",
    "source_sampling_hz",
    "start_sec",
    "end_sec",
    "include",
}

REQUIRED_FOLDS = {
    "dataset",
    "protocol",
    "repeat_seed",
    "fold",
    "partition",
    "patient_id",
    "source_record_id",
    "window_id",
}


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_required(path: Path, required: set[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{path} missing required columns: {sorted(missing)}")
    return df


def label_to_int(value: object) -> int:
    return 1 if str(value).strip().upper() in {"AF", "AFIB", "AFL", "1"} else 0


def choose_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        pred = prob >= thr
        tp = float(np.sum((pred == 1) & (y_true == 1)))
        fp = float(np.sum((pred == 1) & (y_true == 0)))
        fn = float(np.sum((pred == 0) & (y_true == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def metric_dict(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, float]:
    pred = prob >= threshold
    tp = float(np.sum((pred == 1) & (y_true == 1)))
    tn = float(np.sum((pred == 0) & (y_true == 0)))
    fp = float(np.sum((pred == 1) & (y_true == 0)))
    fn = float(np.sum((pred == 0) & (y_true == 1)))
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "sensitivity": recall,
        "specificity": specificity,
        "ppv": precision,
        "npv": npv,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mcc": (tp * tn - fp * fn) / den if den else 0.0,
        "auroc": float(roc_auc_score(y_true, prob)) if len(set(y_true.tolist())) == 2 else float("nan"),
        "auprc": float(average_precision_score(y_true, prob)) if len(set(y_true.tolist())) == 2 else float("nan"),
        "brier": float(np.mean((prob - y_true) ** 2)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        raise SystemExit(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def backend_for_model(model_name: str):
    script_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))
    if model_name == "ecgfounder":
        return importlib.import_module("run_ecgfounder_frozen_probe_icentia11k")
    if model_name == "ecgfm":
        return importlib.import_module("run_ecgfm_frozen_probe_icentia11k")
    raise ValueError(f"Unsupported model: {model_name}")


def load_model(args: argparse.Namespace, backend, device: torch.device):
    if args.model == "ecgfounder":
        if not args.ecgfounder_code_root:
            raise SystemExit("--ecgfounder-code-root is required for --model ecgfounder")
        return backend.load_ecgfounder_1lead(args.ecgfounder_code_root, args.checkpoint, device)
    if args.model == "ecgfm":
        if not args.fairseq_signals_root:
            raise SystemExit("--fairseq-signals-root is required for --model ecgfm")
        return backend.load_ecgfm_model(args.fairseq_signals_root, args.checkpoint, device)
    raise ValueError(args.model)


def forward_features(args: argparse.Namespace, model, source: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        if args.model == "ecgfounder":
            _, features = model(source)
        else:
            out = model.extract_features(source, padding_mask=None, mask=False)
            features = out["x"].mean(dim=1)
    return features.detach().cpu().numpy().astype(np.float32, copy=False)


def extract_unique_embeddings(
    args: argparse.Namespace,
    backend,
    model,
    device: torch.device,
    manifest: pd.DataFrame,
) -> tuple[np.ndarray, int]:
    embeddings_path = args.out_dir / "embeddings.npy"
    metadata_path = args.out_dir / "embedding_records.csv"
    metadata_fields = [
        "embedding_index",
        "dataset",
        "patient_id",
        "source_record_id",
        "window_id",
        "true_label",
        "source_sampling_hz",
        "raw_start_sec",
        "raw_end_sec",
        "raw_samples",
        "target_samples",
    ]
    signal_cache = backend.SignalCache(max_records=args.signal_cache_records)
    embedding_mmap: np.ndarray | None = None
    started = time.time()
    n_rows = len(manifest)
    resume_rows = 0
    if args.resume:
        if not embeddings_path.exists() or not metadata_path.exists():
            raise SystemExit("--resume requires both embeddings.npy and embedding_records.csv")
        completed = pd.read_csv(metadata_path)
        if list(completed.columns) != metadata_fields:
            raise SystemExit("Resume embedding ledger has unexpected columns.")
        resume_rows = int(len(completed))
        expected = manifest.iloc[:resume_rows]
        if resume_rows <= 0 or resume_rows > n_rows:
            raise SystemExit(f"Invalid resume row count: {resume_rows}")
        if not np.array_equal(
            completed["embedding_index"].to_numpy(dtype=np.int64),
            np.arange(resume_rows, dtype=np.int64),
        ):
            raise SystemExit("Resume embedding indexes are not contiguous from zero.")
        for column in ("dataset", "patient_id", "source_record_id", "window_id"):
            if not np.array_equal(
                completed[column].astype(str).to_numpy(),
                expected[column].astype(str).to_numpy(),
            ):
                raise SystemExit(f"Resume ledger does not match manifest column: {column}")
        embedding_mmap = np.load(embeddings_path, mmap_mode="r+")
        if embedding_mmap.shape[0] != n_rows:
            raise SystemExit("Resume embedding capacity does not match the manifest.")
        print(
            f"resume validated: completed_embeddings={resume_rows}/{n_rows} "
            f"feature_dim={embedding_mmap.shape[1]}",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    with metadata_path.open(mode, encoding="utf-8", newline="") as metadata_handle:
        metadata_writer = csv.DictWriter(metadata_handle, fieldnames=metadata_fields)
        if not args.resume:
            metadata_writer.writeheader()
        for start in range(resume_rows, n_rows, args.batch_size):
            batch_rows = manifest.iloc[start:start + args.batch_size]
            windows = []
            batch_meta = []
            for _, row in batch_rows.iterrows():
                window, raw_meta = backend.row_to_window(
                    row,
                    args.cache_root,
                    signal_cache,
                    args.duration_sec,
                    args.target_hz,
                )
                windows.append(window)
                batch_meta.append({
                    "embedding_index": int(row["embedding_index"]),
                    "dataset": row["dataset"],
                    "patient_id": row["patient_id"],
                    "source_record_id": row["source_record_id"],
                    "window_id": row["window_id"],
                    "true_label": int(row["true_label"]),
                    **raw_meta,
                })
            source = torch.from_numpy(np.stack(windows)).to(device)
            features = forward_features(args, model, source)
            if embedding_mmap is None:
                embedding_mmap = np.lib.format.open_memmap(
                    embeddings_path,
                    mode="w+",
                    dtype=np.float32,
                    shape=(n_rows, features.shape[1]),
                )
            end = start + len(batch_rows)
            embedding_mmap[start:end, :] = features
            metadata_writer.writerows(batch_meta)
            metadata_handle.flush()
            if args.progress_every and (end == n_rows or end % args.progress_every < args.batch_size):
                elapsed = max(time.time() - started, 1e-6)
                rate = (end - resume_rows) / elapsed
                remaining = (n_rows - end) / rate if rate > 0 else float("nan")
                print(
                    f"embedded={end}/{n_rows} rate={rate:.2f}/s eta_min={remaining/60:.1f}",
                    flush=True,
                )
    if embedding_mmap is None:
        raise SystemExit("No embeddings were extracted.")
    embedding_mmap.flush()
    return embedding_mmap, resume_rows


def maybe_subsample_manifest(manifest: pd.DataFrame, max_windows: int, seed: int) -> pd.DataFrame:
    if max_windows <= 0 or len(manifest) <= max_windows:
        return manifest
    rng = np.random.default_rng(seed)
    chosen = []
    for label in (0, 1):
        sub_idx = manifest.index[manifest["true_label"].astype(int) == label].to_numpy()
        need = min(len(sub_idx), max_windows // 2)
        chosen.extend(rng.choice(sub_idx, size=need, replace=False).tolist())
    if len(chosen) < max_windows:
        remaining = manifest.index.difference(pd.Index(chosen)).to_numpy()
        need = min(len(remaining), max_windows - len(chosen))
        chosen.extend(rng.choice(remaining, size=need, replace=False).tolist())
    return manifest.loc[chosen].sample(frac=1, random_state=seed).reset_index(drop=True)


def validate_fold_data(fold_data: pd.DataFrame, manifest: pd.DataFrame, folds: int) -> None:
    keys = ["dataset", "patient_id", "source_record_id", "window_id"]
    expected_folds = set(range(folds))
    if set(fold_data["fold"]) != expected_folds:
        raise SystemExit("Fold table does not contain the expected outer-fold IDs.")
    if not set(fold_data["partition"]).issubset({"train", "valid", "test"}):
        raise SystemExit("Unexpected outer-fold partition value.")
    if fold_data.duplicated(keys + ["fold"]).any():
        raise SystemExit("A window occurs more than once in an outer fold.")
    if len(fold_data) != len(manifest) * folds:
        raise SystemExit("Each embedded window must occur once in every outer fold.")
    if not fold_data.groupby(keys, dropna=False)["fold"].nunique().eq(folds).all():
        raise SystemExit("Some embedded windows are missing outer folds.")
    if not fold_data.groupby(["patient_id", "fold"])["partition"].nunique().eq(1).all():
        raise SystemExit("A patient crosses train/valid/test within an outer fold.")
    test = fold_data.loc[fold_data["partition"] == "test"]
    if len(test) != len(manifest) or test.duplicated(keys).any():
        raise SystemExit("Every embedded window must be outer-test exactly once.")
    patients = set(manifest["patient_id"].astype(str))
    if set(test["patient_id"].astype(str)) != patients:
        raise SystemExit("Some patients are never outer-test.")
    if not test.groupby("patient_id")["fold"].nunique().eq(1).all():
        raise SystemExit("A patient is outer-test in multiple folds.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ecgfounder", "ecgfm"], required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--fold-assignments", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ecgfounder-code-root", type=Path)
    parser.add_argument("--fairseq-signals-root", type=Path)
    parser.add_argument("--source-protocol", required=True)
    parser.add_argument("--source-repeat-seed", required=True)
    parser.add_argument("--output-protocol", required=True)
    parser.add_argument("--output-repeat-seed", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260919)
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--duration-sec", type=float, default=10.0)
    parser.add_argument("--target-hz", type=float, default=500.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--signal-cache-records", type=int, default=16)
    parser.add_argument("--progress-every", type=int, default=4096)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    started = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    backend = backend_for_model(args.model)
    manifest = read_csv_required(args.dataset_manifest, REQUIRED_MANIFEST).copy()
    manifest = manifest.loc[manifest["include"].astype(str).str.lower().isin({"1", "true", "yes"})].copy()
    if "true_label" in manifest.columns:
        manifest["true_label"] = manifest["true_label"].astype(int)
    elif "rhythm_label" in manifest.columns:
        manifest["true_label"] = manifest["rhythm_label"].map(label_to_int)
    else:
        raise SystemExit("Manifest needs either true_label or rhythm_label.")
    manifest = manifest.loc[manifest["dataset"] == "Icentia11k"].copy()
    keys = ["dataset", "patient_id", "source_record_id", "window_id"]
    if manifest.duplicated(keys).any():
        raise SystemExit("Duplicate Icentia11k window IDs in the dataset manifest.")
    manifest = manifest.reset_index(drop=True)
    manifest = maybe_subsample_manifest(manifest, args.max_windows, args.seed)
    manifest["embedding_index"] = np.arange(len(manifest), dtype=int)

    fold_rows = read_csv_required(args.fold_assignments, REQUIRED_FOLDS).copy()
    fold_rows = fold_rows.loc[fold_rows["protocol"].astype(str) == str(args.source_protocol)].copy()
    fold_rows = fold_rows.loc[fold_rows["repeat_seed"].astype(str) == str(args.source_repeat_seed)].copy()
    fold_rows["fold"] = fold_rows["fold"].astype(int)
    fold_rows["partition"] = fold_rows["partition"].astype(str).str.lower().replace({
        "validation": "valid", "val": "valid", "holdout": "test", "external_test": "test",
    })
    index_df = manifest[keys + ["embedding_index", "true_label"]].copy()
    fold_data = fold_rows.merge(index_df, on=keys, how="inner", validate="many_to_one")
    validate_fold_data(fold_data, manifest, args.folds)
    print(
        f"fold validation passed: windows={len(manifest)} patients={manifest['patient_id'].nunique()} "
        f"fold_rows={len(fold_data)}",
        flush=True,
    )

    if args.cache_only:
        available = manifest.apply(lambda row: backend.cached_segment_available(row, args.cache_root), axis=1)
        missing = int((~available).sum())
        if missing:
            raise SystemExit(f"cache-only requested but {missing} manifest windows lack cache-backed source records")

    device = torch.device(args.device)
    model = load_model(args, backend, device)
    embeddings, resume_rows = extract_unique_embeddings(args, backend, model, device, manifest)

    if args.max_windows > 0:
        print(
            f"max-windows smoke mode: fold rows retained={len(fold_data)} unique_windows={len(manifest)}",
            flush=True,
        )
    prediction_rows: list[dict[str, object]] = []
    fold_metric_rows: list[dict[str, object]] = []
    for fold in range(args.folds):
        one = fold_data.loc[fold_data["fold"] == fold].copy()
        train = one.loc[one["partition"] == "train"].copy()
        valid = one.loc[one["partition"] == "valid"].copy()
        test = one.loc[one["partition"] == "test"].copy()
        for name, rows in [("train", train), ("valid", valid), ("test", test)]:
            if rows.empty:
                raise SystemExit(f"No rows for fold={fold}, partition={name}")
            if rows["true_label"].nunique() < 2:
                raise SystemExit(f"Only one class for fold={fold}, partition={name}")

        x_train = embeddings[train["embedding_index"].to_numpy(dtype=int)]
        y_train = train["true_label"].to_numpy(dtype=int)
        x_valid = embeddings[valid["embedding_index"].to_numpy(dtype=int)]
        y_valid = valid["true_label"].to_numpy(dtype=int)
        x_test = embeddings[test["embedding_index"].to_numpy(dtype=int)]
        y_test = test["true_label"].to_numpy(dtype=int)

        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_valid = scaler.transform(x_valid)
        x_test = scaler.transform(x_test)
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=args.seed + fold,
        )
        clf.fit(x_train, y_train)
        valid_prob = clf.predict_proba(x_valid)[:, 1]
        threshold = choose_threshold(y_valid, valid_prob)
        test_prob = clf.predict_proba(x_test)[:, 1]
        fold_metric_rows.append({
            "fold": fold,
            "train_windows": int(len(train)),
            "valid_windows": int(len(valid)),
            "test_windows": int(len(test)),
            "train_patients": int(train["patient_id"].nunique()),
            "valid_patients": int(valid["patient_id"].nunique()),
            "test_patients": int(test["patient_id"].nunique()),
            "threshold": threshold,
            **metric_dict(y_test, test_prob, threshold),
        })
        for (_, row), score in zip(test.iterrows(), test_prob.tolist()):
            prediction_rows.append({
                "dataset": "Icentia11k",
                "protocol": args.output_protocol,
                "repeat_seed": args.output_repeat_seed,
                "fold": str(fold),
                "partition": "test",
                "patient_id": row["patient_id"],
                "source_record_id": row["source_record_id"],
                "window_id": row["window_id"],
                "true_label": str(int(row["true_label"])),
                "method": args.method,
                "predicted_probability": f"{float(score):.12g}",
                "threshold": f"{threshold:.12g}",
                "predicted_label": str(int(score >= threshold)),
            })
        print(
            f"fold={fold} train={len(train)} valid={len(valid)} test={len(test)} threshold={threshold:.3f}",
            flush=True,
        )

    write_csv(args.out_dir / "record_level_predictions.csv", prediction_rows, PREDICTION_FIELDNAMES)
    write_csv(args.out_dir / "fold_metric_summary.csv", fold_metric_rows)
    report = {
        "status": "PASS",
        "model": args.model,
        "dataset": "Icentia11k",
        "source_protocol": args.source_protocol,
        "source_repeat_seed": args.source_repeat_seed,
        "protocol": args.output_protocol,
        "repeat_seed": args.output_repeat_seed,
        "method": args.method,
        "seed": args.seed,
        "max_windows": args.max_windows,
        "folds": args.folds,
        "unique_embedding_rows": int(len(manifest)),
        "fold_rows_evaluated": int(len(fold_data)),
        "test_prediction_rows": int(len(prediction_rows)),
        "feature_dim": int(embeddings.shape[1]),
        "dataset_manifest": str(args.dataset_manifest),
        "fold_assignments": str(args.fold_assignments),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "cache_root": str(args.cache_root),
        "embeddings": str(args.out_dir / "embeddings.npy"),
        "cache_only": bool(args.cache_only),
        "duration_sec": args.duration_sec,
        "target_hz": args.target_hz,
        "device": str(device),
        "inference_path": (
            "deterministic ECG-FM extract_features(mask=False) encoder-output mean"
            if args.model == "ecgfm"
            else "ECGFounder frozen return_features output"
        ),
        "resumed_from_embedding_rows": int(resume_rows),
        "fold_metrics": fold_metric_rows,
        "limitations": [
            "Frozen-backbone logistic probe; the foundation model is not fine-tuned on Icentia11k.",
            "Thresholds are selected on the validation partition of each fold and evaluated once on the held-out test partition.",
            "The same unique-window embeddings are reused across folds to avoid redundant raw-waveform extraction.",
        ],
        "elapsed_seconds": round(time.time() - started, 3),
    }
    report_name = f"{args.model}_icentia11k_allwindow_probe_report.json"
    (args.out_dir / report_name).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
