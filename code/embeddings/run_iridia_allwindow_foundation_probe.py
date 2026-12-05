#!/usr/bin/env python3
"""Run a unique-once frozen foundation-model probe on all IRIDIA-AF windows.

IRIDIA-AF contains 802,613 unique 30 s windows and five patient-grouped
outer-fold assignments. This runner extracts each raw waveform window once,
stores the frozen embedding in a memory-mapped NumPy array, creates a
patient-disjoint validation split inside each training fold, and reuses the
embedding matrix for all outer-fold probes.

The script deliberately keeps the ECG-FM single-lead repeat-to-12-channel
adapter and the ECGFounder center-10-second adapter explicit. It is an
external transfer evaluation, not fine-tuning on IRIDIA-AF.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn


PREDICTION_FIELDS = [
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

MANIFEST_REQUIRED = {
    "dataset",
    "patient_id",
    "source_record_id",
    "source_file",
    "source_sampling_hz",
    "lead_used",
    "window_id",
    "start_sec",
    "end_sec",
    "rhythm_label",
    "include",
}

FOLD_REQUIRED = {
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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def label_value(value: object) -> int:
    return 1 if str(value).strip().upper() in {"AF", "AFIB", "AFL", "A", "1"} else 0


def read_required(path: Path, required: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} missing required columns: {sorted(missing)}")
    return frame


def normalize_partition(value: object) -> str:
    text = str(value).strip().lower()
    return {
        "training": "train",
        "validation": "valid",
        "val": "valid",
        "holdout": "test",
        "external_test": "test",
    }.get(text, text)


class H5SignalCache:
    def __init__(self, max_open: int = 8) -> None:
        self.max_open = max_open
        self.handles: OrderedDict[str, h5py.File] = OrderedDict()

    def get(self, path: str):
        if path in self.handles:
            handle = self.handles.pop(path)
            self.handles[path] = handle
        else:
            handle = h5py.File(path, "r")
            self.handles[path] = handle
            while len(self.handles) > self.max_open:
                _, old = self.handles.popitem(last=False)
                old.close()
        key = "ecg" if "ecg" in handle else next(iter(handle.keys()))
        return handle[key]

    def close(self) -> None:
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()


def normalize_window(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    mean = float(np.nanmean(signal))
    std = float(np.nanstd(signal))
    if not np.isfinite(std) or std < 1e-6:
        std = 1.0
    return ((signal - mean) / std).astype(np.float32, copy=False)


def lead_index(lead_used: object, n_channels: int) -> int:
    text = str(lead_used)
    if text.lower().startswith("lead_"):
        try:
            return min(max(int(text.split("_", 1)[1]), 0), n_channels - 1)
        except ValueError:
            return 0
    return 0


def row_to_input(
    row: pd.Series,
    cache: H5SignalCache,
    model_name: str,
    duration_sec: float,
    target_hz: float,
) -> np.ndarray:
    source_hz = float(row["source_sampling_hz"])
    start_sec = float(row["start_sec"])
    end_sec = float(row["end_sec"])
    window_duration = end_sec - start_sec
    if duration_sec > window_duration + 1e-9:
        raise ValueError(
            f"Requested duration {duration_sec} exceeds window duration "
            f"{window_duration} for {row['window_id']}"
        )

    if model_name == "ecgfounder":
        center = (start_sec + end_sec) / 2.0
        segment_start = center - duration_sec / 2.0
    else:
        segment_start = start_sec
    segment_end = segment_start + duration_sec
    if segment_start < start_sec - 1e-9 or segment_end > end_sec + 1e-9:
        raise ValueError(f"Adapter window is outside manifest window: {row['window_id']}")

    array = cache.get(str(row["source_file"]))
    shape = tuple(array.shape)
    n_channels = 1 if len(shape) == 1 else shape[1]
    lo = int(round(segment_start * source_hz))
    hi = int(round(segment_end * source_hz))
    if len(shape) == 1:
        raw = np.asarray(array[lo:hi])
    else:
        raw = np.asarray(array[lo:hi, lead_index(row["lead_used"], n_channels)])
    if len(raw) == 0:
        raise ValueError(f"Empty waveform slice for {row['window_id']}")
    target_len = int(round(duration_sec * target_hz))
    if len(raw) != target_len or not math.isclose(source_hz, target_hz):
        if math.isclose(source_hz, 200.0) and math.isclose(target_hz, 500.0):
            raw = scipy_signal.resample_poly(raw, up=5, down=2)
        else:
            raw = scipy_signal.resample(raw, target_len)
        if len(raw) != target_len:
            raw = scipy_signal.resample(raw, target_len)
    normalized = normalize_window(raw)
    if model_name == "ecgfm":
        return np.repeat(normalized[None, :], 12, axis=0).astype(np.float32, copy=False)
    return normalized[None, :].astype(np.float32, copy=False)


def load_ecgfounder(code_root: Path, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    sys.path.insert(0, str(code_root.resolve()))
    from net1d import Net1D  # type: ignore

    model = Net1D(
        in_channels=1,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=2,
        return_features=True,
    )
    checkpoint_obj = torch.load(checkpoint, map_location=device, weights_only=False)
    state_dict = {
        key: value
        for key, value in checkpoint_obj["state_dict"].items()
        if not key.startswith("dense.")
    }
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if set(missing) != {"dense.weight", "dense.bias"} or unexpected:
        raise SystemExit(f"Unexpected ECGFounder checkpoint load mismatch: {missing}, {unexpected}")
    model.dense = nn.Linear(model.dense.in_features, 2)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_ecgfm(fairseq_signals_root: Path, checkpoint: Path, device: torch.device):
    sys.path.insert(0, str(fairseq_signals_root.resolve()))
    from fairseq_signals.models import build_model_from_checkpoint

    model = build_model_from_checkpoint(checkpoint_path=str(checkpoint))
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def forward_features(model_name: str, model, source: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        if model_name == "ecgfounder":
            _, features = model(source)
        else:
            # The public ECG-FM checkpoint exposes a feature-only path.  The
            # ordinary forward also samples contrastive negatives, which is a
            # training-time operation and needlessly dominates frozen-probe
            # inference cost.
            output = model.extract_features(source, padding_mask=None, mask=False)
            # CMSC's get_features reads the ``features`` field, whereas the
            # original frozen probe used the encoder output stored as ``x``
            # by the training forward.  Aggregate that same 768-D encoded
            # representation while avoiding contrastive negative sampling.
            features = output["x"].mean(dim=1)
    return features.detach().cpu().numpy().astype(np.float32, copy=False)


def choose_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        prediction = probability >= threshold
        tp = float(np.sum((prediction == 1) & (y_true == 1)))
        fp = float(np.sum((prediction == 1) & (y_true == 0)))
        fn = float(np.sum((prediction == 0) & (y_true == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return best_threshold


def metric_dict(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = probability >= threshold
    tp = float(np.sum((prediction == 1) & (y_true == 1)))
    tn = float(np.sum((prediction == 0) & (y_true == 0)))
    fp = float(np.sum((prediction == 1) & (y_true == 0)))
    fn = float(np.sum((prediction == 0) & (y_true == 1)))
    total = tp + tn + fp + fn
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "ppv": tp / (tp + fp) if tp + fp else 0.0,
        "npv": tn / (tn + fn) if tn + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "auroc": float(roc_auc_score(y_true, probability)),
        "auprc": float(average_precision_score(y_true, probability)),
        "brier": float(np.mean((probability - y_true) ** 2)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def balanced_subsample(manifest: pd.DataFrame, max_windows: int, seed: int) -> pd.DataFrame:
    if max_windows <= 0 or len(manifest) <= max_windows:
        return manifest
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    per_class = max_windows // 2
    for label in (0, 1):
        indexes = manifest.index[manifest["true_label"] == label].to_numpy()
        selected.extend(rng.choice(indexes, size=min(per_class, len(indexes)), replace=False).tolist())
    if len(selected) < max_windows:
        remaining = manifest.index.difference(pd.Index(selected)).to_numpy()
        selected.extend(
            rng.choice(remaining, size=min(max_windows - len(selected), len(remaining)), replace=False).tolist()
        )
    # Restore source-manifest order after class balancing so HDF5 reads remain
    # mostly sequential and the bounded file-handle cache is effective.
    return manifest.loc[sorted(selected)].reset_index(drop=True)


def add_internal_validation(
    fold_rows: pd.DataFrame,
    manifest: pd.DataFrame,
    fraction: float,
    seed: int,
) -> pd.DataFrame:
    fold_rows = fold_rows.copy()
    fold_rows["partition"] = fold_rows["partition"].map(normalize_partition)
    if "valid" in set(fold_rows["partition"]):
        return fold_rows
    label_by_patient = manifest.groupby("patient_id")["true_label"].max().to_dict()
    fold_rows["patient_id"] = fold_rows["patient_id"].astype(str)
    fold_rows["fold"] = fold_rows["fold"].astype(int)
    for fold in sorted(fold_rows["fold"].unique()):
        train_patients = set(
            fold_rows.loc[
                (fold_rows["fold"] == fold) & (fold_rows["partition"] == "train"),
                "patient_id",
            ]
        )
        by_label: dict[int, list[str]] = defaultdict(list)
        for patient in sorted(train_patients):
            by_label[int(label_by_patient.get(patient, 0))].append(patient)
        valid_patients: set[str] = set()
        for label, patients in by_label.items():
            if len(patients) < 2:
                continue
            n_valid = max(1, int(round(len(patients) * fraction)))
            n_valid = min(n_valid, len(patients) - 1)
            valid_patients.update(
                random.Random(int(seed) + int(fold) * 101 + int(label)).sample(
                    patients, n_valid
                )
            )
        mask = (fold_rows["fold"] == fold) & (fold_rows["partition"] == "train")
        fold_rows.loc[mask & fold_rows["patient_id"].isin(valid_patients), "partition"] = "valid"
    return fold_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ecgfounder", "ecgfm"], required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--fold-assignments", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ecgfounder-code-root", type=Path)
    parser.add_argument("--fairseq-signals-root", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source-protocol", required=True)
    parser.add_argument("--source-repeat-seed", required=True)
    parser.add_argument("--output-protocol", required=True)
    parser.add_argument("--output-repeat-seed", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--valid-patient-fraction", type=float, default=0.2)
    parser.add_argument("--valid-split-seed", type=int, default=20260919)
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--duration-sec", type=float, required=True)
    parser.add_argument("--target-hz", type=float, default=500.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-open-h5", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=4096)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted embedding extraction after validating its row ledger.",
    )
    args = parser.parse_args()

    started = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_required(args.dataset_manifest, MANIFEST_REQUIRED).copy()
    manifest = manifest.loc[
        manifest["include"].astype(str).str.lower().isin({"1", "true", "yes"})
    ].copy()
    manifest = manifest.loc[manifest["dataset"].astype(str) == "IRIDIA-AF"].copy()
    manifest["true_label"] = manifest["rhythm_label"].map(label_value).astype(int)
    keys = ["dataset", "patient_id", "source_record_id", "window_id"]
    if manifest.duplicated(keys).any():
        raise SystemExit("Duplicate unique-window rows detected in the IRIDIA manifest.")
    manifest = balanced_subsample(manifest, args.max_windows, args.valid_split_seed)
    manifest = manifest.reset_index(drop=True)
    manifest["embedding_index"] = np.arange(len(manifest), dtype=np.int64)

    fold_rows = read_required(args.fold_assignments, FOLD_REQUIRED).copy()
    fold_rows = fold_rows.loc[
        (fold_rows["dataset"].astype(str) == "IRIDIA-AF")
        & (fold_rows["protocol"].astype(str) == str(args.source_protocol))
        & (fold_rows["repeat_seed"].astype(str) == str(args.source_repeat_seed))
    ].copy()
    if fold_rows.empty:
        raise SystemExit("No matching IRIDIA fold-assignment rows.")
    fold_rows = add_internal_validation(
        fold_rows,
        manifest,
        fraction=args.valid_patient_fraction,
        seed=args.valid_split_seed,
    )
    fold_rows["fold"] = fold_rows["fold"].astype(int)
    index_frame = manifest[keys + ["embedding_index", "true_label"]]
    fold_data = fold_rows.merge(index_frame, on=keys, how="inner", validate="many_to_one")
    if fold_data.empty:
        raise SystemExit("No fold rows matched the selected IRIDIA manifest.")
    if args.max_windows > 0:
        print(
            f"smoke mode: unique_windows={len(manifest)} fold_rows={len(fold_data)}",
            flush=True,
        )

    device = torch.device(args.device)
    if args.model == "ecgfounder":
        if args.ecgfounder_code_root is None:
            raise SystemExit("--ecgfounder-code-root is required for ECGFounder.")
        model = load_ecgfounder(args.ecgfounder_code_root, args.checkpoint, device)
    else:
        if args.fairseq_signals_root is None:
            raise SystemExit("--fairseq-signals-root is required for ECG-FM.")
        model = load_ecgfm(args.fairseq_signals_root, args.checkpoint, device)

    embedding_path = args.out_dir / "embeddings.npy"
    embeddings: np.memmap | None = None
    embedding_records_path = args.out_dir / "embedding_records.csv"
    resume_rows = 0
    if args.resume:
        if not embedding_path.exists() or not embedding_records_path.exists():
            raise SystemExit("--resume requires both embeddings.npy and embedding_records.csv")
        completed = pd.read_csv(embedding_records_path)
        expected_columns = {
            "embedding_index",
            "dataset",
            "patient_id",
            "source_record_id",
            "window_id",
            "true_label",
            "duration_sec",
            "target_hz",
        }
        if set(completed.columns) != expected_columns:
            raise SystemExit("Resume embedding ledger has unexpected columns.")
        resume_rows = int(len(completed))
        if resume_rows <= 0 or resume_rows > len(manifest):
            raise SystemExit(f"Invalid resume row count: {resume_rows}")
        expected = manifest.iloc[:resume_rows]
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
        embeddings = np.load(embedding_path, mmap_mode="r+")
        if embeddings.shape[0] != len(manifest):
            raise SystemExit(
                f"Resume embedding row capacity {embeddings.shape[0]} != manifest {len(manifest)}"
            )
        print(
            f"resume validated: completed_embeddings={resume_rows}/{len(manifest)} "
            f"feature_dim={embeddings.shape[1]}",
            flush=True,
        )
    signal_cache = H5SignalCache(args.max_open_h5)
    extraction_started = time.time()
    try:
        ledger_mode = "a" if args.resume else "w"
        with embedding_records_path.open(ledger_mode, encoding="utf-8", newline="") as handle:
            metadata_fields = [
                "embedding_index",
                "dataset",
                "patient_id",
                "source_record_id",
                "window_id",
                "true_label",
                "duration_sec",
                "target_hz",
            ]
            writer = csv.DictWriter(handle, fieldnames=metadata_fields)
            if not args.resume:
                writer.writeheader()
            for start in range(resume_rows, len(manifest), args.batch_size):
                batch = manifest.iloc[start : start + args.batch_size]
                windows = [
                    row_to_input(row, signal_cache, args.model, args.duration_sec, args.target_hz)
                    for _, row in batch.iterrows()
                ]
                source = torch.from_numpy(np.stack(windows)).to(device)
                features = forward_features(args.model, model, source)
                if embeddings is None:
                    embeddings = np.lib.format.open_memmap(
                        embedding_path,
                        mode="w+",
                        dtype=np.float32,
                        shape=(len(manifest), features.shape[1]),
                    )
                embeddings[start : start + len(batch)] = features
                for _, row in batch.iterrows():
                    writer.writerow(
                        {
                            "embedding_index": int(row["embedding_index"]),
                            "dataset": row["dataset"],
                            "patient_id": row["patient_id"],
                            "source_record_id": row["source_record_id"],
                            "window_id": row["window_id"],
                            "true_label": int(row["true_label"]),
                            "duration_sec": args.duration_sec,
                            "target_hz": args.target_hz,
                        }
                    )
                end = start + len(batch)
                if args.progress_every and (end == len(manifest) or end % args.progress_every < args.batch_size):
                    elapsed = max(time.time() - extraction_started, 1e-6)
                    rate = (end - resume_rows) / elapsed
                    eta = (len(manifest) - end) / rate if rate else float("nan")
                    print(
                        f"embedded={end}/{len(manifest)} rate={rate:.2f}/s eta_min={eta / 60:.1f}",
                        flush=True,
                    )
    finally:
        signal_cache.close()
    if embeddings is None:
        raise SystemExit("No embeddings were extracted.")
    embeddings.flush()

    prediction_path = args.out_dir / "record_level_predictions.csv"
    fold_metrics: list[dict[str, object]] = []
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for fold in range(args.folds):
            one = fold_data.loc[fold_data["fold"] == fold].copy()
            train = one.loc[one["partition"] == "train"]
            valid = one.loc[one["partition"] == "valid"]
            test = one.loc[one["partition"] == "test"]
            for name, rows in (("train", train), ("valid", valid), ("test", test)):
                if rows.empty:
                    raise SystemExit(f"No rows for fold={fold}, partition={name}.")
                if rows["true_label"].nunique() < 2:
                    raise SystemExit(f"Only one class for fold={fold}, partition={name}.")

            x_train = embeddings[train["embedding_index"].to_numpy(dtype=int)]
            x_valid = embeddings[valid["embedding_index"].to_numpy(dtype=int)]
            x_test = embeddings[test["embedding_index"].to_numpy(dtype=int)]
            y_train = train["true_label"].to_numpy(dtype=int)
            y_valid = valid["true_label"].to_numpy(dtype=int)
            y_test = test["true_label"].to_numpy(dtype=int)
            scaler = StandardScaler()
            x_train = scaler.fit_transform(x_train)
            x_valid = scaler.transform(x_valid)
            x_test = scaler.transform(x_test)
            classifier = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=args.valid_split_seed + fold,
            )
            classifier.fit(x_train, y_train)
            valid_probability = classifier.predict_proba(x_valid)[:, 1]
            threshold = choose_threshold(y_valid, valid_probability)
            test_probability = classifier.predict_proba(x_test)[:, 1]
            metrics = metric_dict(y_test, test_probability, threshold)
            fold_metrics.append(
                {
                    "fold": fold,
                    "train_windows": int(len(train)),
                    "valid_windows": int(len(valid)),
                    "test_windows": int(len(test)),
                    "train_patients": int(train["patient_id"].nunique()),
                    "valid_patients": int(valid["patient_id"].nunique()),
                    "test_patients": int(test["patient_id"].nunique()),
                    "threshold": threshold,
                    **metrics,
                }
            )
            for (_, row), probability in zip(test.iterrows(), test_probability.tolist()):
                writer.writerow(
                    {
                        "dataset": "IRIDIA-AF",
                        "protocol": args.output_protocol,
                        "repeat_seed": args.output_repeat_seed,
                        "fold": fold,
                        "partition": "test",
                        "patient_id": row["patient_id"],
                        "source_record_id": row["source_record_id"],
                        "window_id": row["window_id"],
                        "true_label": int(row["true_label"]),
                        "method": args.method,
                        "predicted_probability": f"{float(probability):.12g}",
                        "threshold": f"{threshold:.12g}",
                        "predicted_label": int(probability >= threshold),
                    }
                )
            print(
                f"fold={fold} train={len(train)} valid={len(valid)} test={len(test)} "
                f"threshold={threshold:.3f} acc={metrics['accuracy']:.4f}",
                flush=True,
            )

    fold_summary_path = args.out_dir / "fold_metric_summary.csv"
    with fold_summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_metrics[0]))
        writer.writeheader()
        writer.writerows(fold_metrics)

    report = {
        "status": "PASS",
        "model": args.model,
        "dataset": "IRIDIA-AF",
        "source_protocol": args.source_protocol,
        "source_repeat_seed": args.source_repeat_seed,
        "output_protocol": args.output_protocol,
        "output_repeat_seed": args.output_repeat_seed,
        "method": args.method,
        "unique_windows": int(len(manifest)),
        "fold_rows_evaluated": int(len(fold_data)),
        "test_prediction_rows": int(sum(row["test_windows"] for row in fold_metrics)),
        "feature_dim": int(embeddings.shape[1]),
        "duration_sec": args.duration_sec,
        "target_hz": args.target_hz,
        "valid_patient_fraction": args.valid_patient_fraction,
        "valid_split_seed": args.valid_split_seed,
        "device": str(device),
        "inference_path": (
            "deterministic ECG-FM extract_features(mask=False) encoder-output mean"
            if args.model == "ecgfm"
            else "ECGFounder frozen return_features output"
        ),
        "resumed_from_embedding_rows": int(resume_rows),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "dataset_manifest": str(args.dataset_manifest),
        "fold_assignments": str(args.fold_assignments),
        "embedding_path": str(embedding_path),
        "prediction_path": str(prediction_path),
        "fold_summary_path": str(fold_summary_path),
        "fold_metrics": fold_metrics,
        "adapter_note": (
            "ECGFounder uses the center 10 seconds of each 30-second window; "
            "ECG-FM uses the full 30-second window and repeats the selected "
            "single lead across 12 input channels."
        ),
        "limitations": [
            "Frozen-backbone logistic probe; no foundation-model fine-tuning on IRIDIA-AF.",
            "The raw waveform is a single selected lead from the IRIDIA manifest.",
            "This is an external transfer evaluation and not clinical validation.",
            "Embedding arrays and raw IRIDIA waveforms remain local-only.",
        ],
        "elapsed_seconds": round(time.time() - started, 3),
    }
    report_path = args.out_dir / f"{args.model}_iridia_allwindow_probe_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
