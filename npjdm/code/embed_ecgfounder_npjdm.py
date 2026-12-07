#!/usr/bin/env python3
"""Frozen ECGFounder (1-lead) embeddings for the new cohorts, identical preprocessing to the IRIDIA-AF/LTAFDB
streams: central 10 s of each 30-s window, first ECG channel, resampled to 500 Hz (polyphase), per-window z-score.
Resumable: embeddings are written to a memmap and a progress file records the last completed row.

Usage: embed_ecgfounder_npjdm.py <cohort>   (cohort parquet from build_rr_cohort.py)
Output: ~/af66_work/npjdm/emb/<cohort>_ecgfounder.npy (rows aligned to the cohort parquet order)
"""
from __future__ import annotations

import os
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wfdb
from scipy import signal as sps

R = Path(os.environ.get("AF_DATA_ROOT", Path.home() / "af_data"))
RAW = R / "data/raw"
CKPT = R / "external/ecgfounder-hf/1_lead_ECGFounder.pth"
CODE = R / "external/ecgfounder/ECGFounder-master"
C = Path.home() / "af66_work/npjdm/cohorts"
OUT = Path.home() / "af66_work/npjdm/emb"
OUT.mkdir(parents=True, exist_ok=True)
DIRS = {"shdb": lambda: next((RAW / "shdb-af").rglob("AdditionalData.csv")).parent,
        "cpsc": None, "afdb": lambda: RAW / "afdb/files"}


def record_path(cohort, rec):
    if cohort == "cpsc":
        hits = list((RAW / "cpsc2021").rglob(f"{rec}.hea"))
        return hits[0].with_suffix("")
    return DIRS[cohort]() / rec


def load_model(device):
    sys.path.insert(0, str(CODE))
    from net1d import Net1D  # type: ignore
    m = Net1D(in_channels=1, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
              m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16, verbose=False,
              use_bn=False, use_do=False, n_classes=2, return_features=True)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    state = {k: v for k, v in ck["state_dict"].items() if not k.startswith("dense.")}
    missing, unexpected = m.load_state_dict(state, strict=False)
    assert set(missing) == {"dense.weight", "dense.bias"} and not unexpected, (missing, unexpected)
    m.dense = nn.Linear(m.dense.in_features, 2)
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def windows_input(sig, fs, starts):
    """sig: 1-D signal; starts: window start times (s) of 30-s windows -> (n, 1, 5000) model input."""
    fr = Fraction(500, int(round(fs))).limit_denominator(1000)
    xs = []
    for s in starts:
        a = int(round((s + 10.0) * fs)); b = a + int(round(10.0 * fs))
        raw = np.nan_to_num(np.asarray(sig[a:b], float))
        if len(raw) < 10 * fs:
            raw = np.pad(raw, (0, int(10 * fs) - len(raw)))
        x = sps.resample_poly(raw, fr.numerator, fr.denominator)
        if len(x) != 5000:
            x = sps.resample(x, 5000)
        sd = x.std()
        x = (x - x.mean()) / (sd if np.isfinite(sd) and sd > 1e-6 else 1.0)
        xs.append(x.astype(np.float32))
    return np.stack(xs)[:, None, :]


def main(cohort, batch=256):
    df = pd.read_parquet(C / f"{cohort}.parquet")
    n = len(df)
    emb_path, prog = OUT / f"{cohort}_ecgfounder.npy", OUT / f"{cohort}_ecgfounder.progress"
    done = int(prog.read_text()) if prog.exists() else 0
    E = (np.load(emb_path, mmap_mode="r+") if done else
         np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float32, shape=(n, 1024)))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_model(device)
    t0 = time.time(); start_done = done
    rows = np.arange(n)
    for rec, idx in df.groupby("record_id", sort=False).indices.items():
        idx = np.sort(idx)
        if idx[-1] < done:
            continue
        h = wfdb.rdrecord(str(record_path(cohort, rec)), channels=[0])
        sig, fs = h.p_signal[:, 0], h.fs
        todo = idx[idx >= done]
        for k in range(0, len(todo), batch):
            b = todo[k:k + batch]
            x = torch.from_numpy(windows_input(sig, fs, df.start_sec.to_numpy()[b])).to(device)
            with torch.no_grad():
                _, feat = model(x)
            E[b] = feat.cpu().numpy()
        done = int(idx[-1]) + 1
        if done - start_done > 0 and (done % 5000 < len(idx) or done == n):
            E.flush(); prog.write_text(str(done))
            rate = (done - start_done) / max(time.time() - t0, 1e-9)
            print(f"{cohort} embedded {done}/{n}  {rate:.0f} win/s  eta {(n - done) / max(rate, 1e-9) / 60:.1f} min", flush=True)
    E.flush(); prog.write_text(str(n)); print("DONE", cohort, emb_path)


if __name__ == "__main__":
    main(sys.argv[1])
