#!/usr/bin/env python3
"""Run ECGFounder frozen probing on all locked LTAFDB windows.

Each waveform window is embedded once. Five outer folds use three folds for
probe fitting, one cyclic fold for threshold selection, and one fold for test.
The resulting file contains one out-of-fold probability per eligible window.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn


PREDICTION_FIELDS = [
    "dataset", "protocol", "repeat_seed", "fold", "partition", "patient_id",
    "source_record_id", "window_id", "true_label", "method",
    "predicted_probability", "threshold", "predicted_label",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DatCache:
    def __init__(self, root: Path, lengths: dict[str, int], max_open: int = 8) -> None:
        self.root = root
        self.lengths = lengths
        self.max_open = max_open
        self.arrays: OrderedDict[str, np.memmap] = OrderedDict()

    def get(self, record_id: str) -> np.memmap:
        if record_id in self.arrays:
            array = self.arrays.pop(record_id)
            self.arrays[record_id] = array
            return array
        path = self.root / f"{record_id}.dat"
        expected_bytes = self.lengths[record_id] * 2 * 2
        if not path.exists() or path.stat().st_size != expected_bytes:
            actual = path.stat().st_size if path.exists() else 0
            raise FileNotFoundError(f"Incomplete waveform {path}: {actual}/{expected_bytes} bytes")
        array = np.memmap(path, mode="r", dtype="<i2", shape=(self.lengths[record_id], 2))
        self.arrays[record_id] = array
        while len(self.arrays) > self.max_open:
            self.arrays.popitem(last=False)
        return array


def parse_lengths(waveform_root: Path, records: list[str]) -> dict[str, int]:
    lengths: dict[str, int] = {}
    for record in records:
        fields = (waveform_root / f"{record}.hea").read_text().splitlines()[0].split()
        if len(fields) < 4 or int(fields[1]) != 2 or float(fields[2]) != 128:
            raise ValueError(f"Unexpected LTAFDB header for {record}: {fields}")
        lengths[record] = int(fields[3])
    return lengths


def normalize_window(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    mean = float(np.mean(values))
    std = float(np.std(values))
    if not np.isfinite(std) or std < 1e-6:
        std = 1.0
    return ((values - mean) / std).astype(np.float32, copy=False)


def row_to_input(row: pd.Series, cache: DatCache, target_hz: float) -> np.ndarray:
    source_hz = float(row["sampling_rate_hz"])
    start = int(round(float(row["input_start_sec"]) * source_hz))
    end = int(round(float(row["input_end_sec"]) * source_hz))
    raw = np.asarray(cache.get(str(row["source_record_id"]))[start:end, 0])
    target_len = int(round((float(row["input_end_sec"]) - float(row["input_start_sec"])) * target_hz))
    if not math.isclose(source_hz, target_hz) or len(raw) != target_len:
        raw = scipy_signal.resample_poly(raw, up=125, down=32)
        if len(raw) != target_len:
            raw = scipy_signal.resample(raw, target_len)
    return normalize_window(raw)[None, :]


def load_model(code_root: Path, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    sys.path.insert(0, str(code_root.resolve()))
    from net1d import Net1D  # type: ignore

    model = Net1D(
        in_channels=1, base_filters=64, ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2,
        groups_width=16, verbose=False, use_bn=False, use_do=False,
        n_classes=2, return_features=True,
    )
    checkpoint_object = torch.load(checkpoint, map_location=device, weights_only=False)
    state = {key: value for key, value in checkpoint_object["state_dict"].items() if not key.startswith("dense.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != {"dense.weight", "dense.bias"} or unexpected:
        raise ValueError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.dense = nn.Linear(model.dense.in_features, 2)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def choose_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 181):
        prediction = probability >= threshold
        tp = float(np.sum((prediction == 1) & (y_true == 1)))
        fp = float(np.sum((prediction == 1) & (y_true == 0)))
        fn = float(np.sum((prediction == 0) & (y_true == 1)))
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), f1
    return best_threshold


def metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = probability >= threshold
    tp = float(np.sum((prediction == 1) & (y_true == 1)))
    tn = float(np.sum((prediction == 0) & (y_true == 0)))
    fp = float(np.sum((prediction == 1) & (y_true == 0)))
    fn = float(np.sum((prediction == 0) & (y_true == 1)))
    return {
        "n": float(len(y_true)),
        "accuracy": (tp + tn) / len(y_true),
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "ppv": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "auroc": float(roc_auc_score(y_true, probability)),
        "auprc": float(average_precision_score(y_true, probability)),
        "brier": float(np.mean((probability - y_true) ** 2)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-manifest", type=Path, required=True)
    parser.add_argument("--fold-assignments", type=Path, required=True)
    parser.add_argument("--waveform-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--target-hz", type=float, default=500.0)
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    started = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.window_manifest, dtype={"subject_id": str, "patient_id": str, "source_record_id": str})
    folds = pd.read_csv(args.fold_assignments, dtype={"subject_id": str, "source_record_id": str})
    manifest = manifest.drop(columns=["fold"], errors="ignore").merge(
        folds[["subject_id", "fold"]], on="subject_id", how="left", validate="many_to_one"
    )
    manifest = manifest.reset_index(drop=True)
    manifest["embedding_index"] = np.arange(len(manifest), dtype=np.int64)
    records = sorted(manifest["source_record_id"].unique().tolist())
    lengths = parse_lengths(args.waveform_root, records)

    device = torch.device(args.device)
    model = load_model(args.code_root, args.checkpoint, device)
    embedding_path = args.out_dir / "embeddings.npy"
    ledger_path = args.out_dir / "embedding_records.csv"
    resume_rows = 0
    embeddings: np.memmap | None = None
    if args.resume:
        completed = pd.read_csv(ledger_path, dtype={"patient_id": str, "source_record_id": str})
        resume_rows = len(completed)
        expected = manifest.iloc[:resume_rows]
        for column in ["patient_id", "source_record_id", "window_id"]:
            if not np.array_equal(completed[column].astype(str), expected[column].astype(str)):
                raise ValueError(f"Resume ledger mismatch: {column}")
        embeddings = np.load(embedding_path, mmap_mode="r+")
        if embeddings.shape[0] != len(manifest):
            raise ValueError("Resume embedding capacity does not match manifest")

    cache = DatCache(args.waveform_root, lengths)
    mode = "a" if args.resume else "w"
    with ledger_path.open(mode, encoding="utf-8", newline="") as handle:
        fields = ["embedding_index", "patient_id", "source_record_id", "window_id", "true_label"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not args.resume:
            writer.writeheader()
        extraction_started = time.time()
        for start in range(resume_rows, len(manifest), args.batch_size):
            batch = manifest.iloc[start:start + args.batch_size]
            source = np.stack([row_to_input(row, cache, args.target_hz) for _, row in batch.iterrows()])
            with torch.no_grad():
                _, features = model(torch.from_numpy(source).to(device))
            feature_array = features.detach().cpu().numpy().astype(np.float32, copy=False)
            if embeddings is None:
                embeddings = np.lib.format.open_memmap(
                    embedding_path, mode="w+", dtype=np.float32,
                    shape=(len(manifest), feature_array.shape[1]),
                )
            embeddings[start:start + len(batch)] = feature_array
            for _, row in batch.iterrows():
                writer.writerow({key: row[key] for key in fields})
            end = start + len(batch)
            if end == len(manifest) or end % 4096 < args.batch_size:
                rate = (end - resume_rows) / max(time.time() - extraction_started, 1e-9)
                eta = (len(manifest) - end) / max(rate, 1e-9) / 60.0
                print(f"embedded={end}/{len(manifest)} rate={rate:.1f}/s eta_min={eta:.1f}", flush=True)
    if embeddings is None:
        raise ValueError("No embeddings extracted")
    embeddings.flush()

    prediction_path = args.out_dir / "record_level_predictions.csv"
    fold_metrics: list[dict[str, object]] = []
    method = "LTAFDB-allwindow-ECGFounder-frozen-probe"
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for outer_fold in range(5):
            valid_fold = (outer_fold + 1) % 5
            test_all = manifest[manifest["fold"] == outer_fold]
            valid_all = manifest[manifest["fold"] == valid_fold]
            train_all = manifest[~manifest["fold"].isin([outer_fold, valid_fold])]
            eligible = manifest["include_for_window_metrics"].astype(int).eq(1)
            test = test_all[eligible.loc[test_all.index]]
            valid = valid_all[eligible.loc[valid_all.index]]
            train = train_all[eligible.loc[train_all.index]]
            scaler = StandardScaler()
            x_train = scaler.fit_transform(embeddings[train["embedding_index"].to_numpy(dtype=int)])
            x_valid = scaler.transform(embeddings[valid["embedding_index"].to_numpy(dtype=int)])
            y_train = train["true_label"].to_numpy(dtype=int)
            y_valid = valid["true_label"].to_numpy(dtype=int)
            classifier = LogisticRegression(
                max_iter=1000, class_weight="balanced", solver="lbfgs",
                random_state=args.seed + outer_fold,
            )
            classifier.fit(x_train, y_train)
            threshold = choose_threshold(y_valid, classifier.predict_proba(x_valid)[:, 1])
            x_test_all = scaler.transform(embeddings[test_all["embedding_index"].to_numpy(dtype=int)])
            probability_all = classifier.predict_proba(x_test_all)[:, 1]
            metric_mask = test_all["include_for_window_metrics"].astype(int).to_numpy() == 1
            probability_metric = probability_all[metric_mask]
            result = metrics(test["true_label"].to_numpy(dtype=int), probability_metric, threshold)
            fold_metrics.append(
                {
                    "fold": outer_fold, "valid_fold": valid_fold, "threshold": threshold,
                    "train_patients": train["patient_id"].nunique(),
                    "valid_patients": valid["patient_id"].nunique(),
                    "test_patients": test_all["patient_id"].nunique(),
                    "train_windows": len(train), "valid_windows": len(valid),
                    "test_metric_windows": len(test), "test_all_windows": len(test_all),
                    **result,
                }
            )
            for (_, row), value in zip(test_all.iterrows(), probability_all):
                writer.writerow(
                    {
                        "dataset": "LTAFDB", "protocol": "ltafdb-subject-grouped-5fold-3-1-1",
                        "repeat_seed": args.seed, "fold": outer_fold, "partition": "test",
                        "patient_id": row["patient_id"], "source_record_id": row["source_record_id"],
                        "window_id": row["window_id"], "true_label": int(row["true_label"]),
                        "method": method, "predicted_probability": f"{float(value):.12g}",
                        "threshold": f"{threshold:.12g}", "predicted_label": int(value >= threshold),
                    }
                )
            print(f"fold={outer_fold} threshold={threshold:.3f} f1={result['f1']:.4f} auroc={result['auroc']:.4f}", flush=True)

    pd.DataFrame(fold_metrics).to_csv(args.out_dir / "fold_metric_summary.csv", index=False)
    report = {
        "status": "PASS", "dataset": "LTAFDB", "method": method,
        "unique_windows": len(manifest), "patients": manifest["patient_id"].nunique(),
        "feature_dim": int(embeddings.shape[1]), "device": str(device),
        "split": "five subject-disjoint outer folds; three train, one cyclic validation, one test",
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
        "window_manifest": str(args.window_manifest), "fold_assignments": str(args.fold_assignments),
        "prediction_path": str(prediction_path), "fold_metrics": fold_metrics,
        "elapsed_seconds": time.time() - started,
    }
    (args.out_dir / "ecgfounder_ltafdb_allwindow_probe_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
