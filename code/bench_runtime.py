#!/usr/bin/env python3
"""Runtime of each RC-TAD stage (wall-clock, Apple M5 Max).

Part 1 (torch env): ECGFounder frozen embedding of 30-s windows (central 10 s at 500 Hz).
Part 2 (analysis env): HMM smoothing, decoding and conformal calibration on real streams.
"""
from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("AF66_WORK", ".")) / "runs/runtime.json"
part = sys.argv[1]
res = json.loads(OUT.read_text()) if OUT.exists() else {}

if part == "embed":
    import torch
    R = Path(os.environ.get("AF66_DATA_ROOT", "./data_root"))
    sys.path.insert(0, str(R / "external/ecgfounder/ECGFounder-master"))
    from net1d import Net1D
    model = Net1D(in_channels=1, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                  m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16, verbose=False,
                  use_bn=False, use_do=False, n_classes=2, return_features=True)
    ck = torch.load(R / "external/ecgfounder-hf/1_lead_ECGFounder.pth", map_location="cpu", weights_only=False)
    model.load_state_dict({k: v for k, v in ck["state_dict"].items() if not k.startswith("dense.")}, strict=False)
    model.eval()
    x = torch.randn(256, 1, 5000)
    for threads in (1, 8):
        torch.set_num_threads(threads)
        with torch.no_grad():
            model(x[:16])
            t = time.perf_counter(); model(x); dt = time.perf_counter() - t
        res[f"embed_cpu_{threads}thr_ms_per_window"] = 1000 * dt / 256
    if torch.backends.mps.is_available():
        m2 = model.to("mps"); xm = x.to("mps")
        with torch.no_grad():
            m2(xm[:16]); torch.mps.synchronize()
            t = time.perf_counter(); m2(xm); torch.mps.synchronize(); dt = time.perf_counter() - t
        res["embed_mps_ms_per_window"] = 1000 * dt / 256
else:
    import pandas as pd
    import alertlib as al
    import smooth_streams as ss
    from run_decoders import counts_for, load
    frame, tl = load("iridia")
    g = frame[frame.seq_id == frame.seq_id.iloc[0]]
    p = frame.loc[g.index, "ecgfounder__out"].to_numpy(float)
    n24 = len(p)
    seq = np.zeros(n24, int)
    t = time.perf_counter()
    for _ in range(20):
        q = ss.forward_backward(p, seq, 0.998, 0.999)
    res["hmm_smoothing_ms_per_record"] = 1000 * (time.perf_counter() - t) / 20
    # decode one record: build a mini timeline for the sequence
    sub = frame.loc[g.index].reset_index(drop=True)
    tl1 = al.build_timeline(sub)
    t = time.perf_counter()
    for _ in range(200):
        al.decode(q, 0.9, (0.2, 2, 2), tl1)
    res["decode_ms_per_record"] = 1000 * (time.perf_counter() - t) / 200
    res["windows_per_record"] = int(n24)
    res["record_hours"] = float((sub.end_sec - sub.start_sec).sum() / 3600)
    # calibration on ~120 tuning patients: counts for one shape over the lambda grid + CRC selection
    pf = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
    tune = np.flatnonzero(pf != 3)
    mask = np.isin(tl.patient_code, tune)
    pin = np.where(mask, frame["ecgfounder__in3"].to_numpy(float), 0.0)
    t = time.perf_counter()
    cnt = np.stack([al.patient_counts(al.decode(np.nan_to_num(pin), float(lam), (0.2, 2, 2), tl), tl)
                    for lam in al.LAMBDAS])[None]
    info = al.select(cnt, tl, tune, rule="crc", alpha=0.10, tail_weight=0.5, shapes=[0])
    res["calibration_s_one_shape"] = time.perf_counter() - t
    res["calibration_patients"] = int(len(tune))
    res["calibration_windows"] = int(mask.sum())
OUT.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
