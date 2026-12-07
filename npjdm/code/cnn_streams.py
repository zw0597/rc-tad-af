#!/usr/bin/env python3
"""Third classifier: a compact 1-D CNN trained from scratch on each cohort (no pre-training), under the same
nested patient-disjoint cross-fitting and patient folds as the other streams.

Input: central 10 s at 125 Hz, per-window z-score. Architecture: 6 residual conv blocks (32-128 channels,
kernel 7, stride-2 downsampling), global average pooling, linear head (0.78 M parameters).
Training per fit: class-balanced sampling of at most MAX_TRAIN windows from the training patients,
AdamW lr 1e-3, 6 epochs, batch 256, seed fixed. 15 fits per cohort (5 outer + 10 inner pairs).
Output: ~/af66_work/npjdm/cnn/<cohort>_cnn.parquet with window_id, cnn__out, cnn__in{k}.

Usage: cnn_streams.py <cohort>   (requires runs/streams_<cohort>.parquet for folds and wave/<cohort>_125hz.npy)
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

RUNS = Path.home() / "af66_work/runs"
NP = Path.home() / "af66_work/npjdm"
OUT = NP / "cnn"
OUT.mkdir(parents=True, exist_ok=True)
SEED, MAX_TRAIN, EPOCHS, BATCH = 20261206, 60_000, 6, 256
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False); self.b2 = nn.BatchNorm1d(cout)
        self.sk = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                   if (cin != cout or stride != 1) else nn.Identity())

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(self.b2(self.c2(y)) + self.sk(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 32, 15, 2, 7, bias=False), nn.BatchNorm1d(32), nn.ReLU())
        chans = [(32, 32, 1), (32, 64, 2), (64, 64, 1), (64, 128, 2), (128, 128, 1), (128, 128, 2)]
        self.blocks = nn.Sequential(*[Block(a, b, s) for a, b, s in chans])
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean(-1)).squeeze(-1)


def zscore(x):
    x = x.astype(np.float32)
    m = x.mean(1, keepdims=True); s = x.std(1, keepdims=True)
    return (x - m) / np.where(s > 1e-6, s, 1.0)


def train_predict(W, y, tr_idx, pred_idx, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    pos, neg = tr_idx[y[tr_idx] == 1], tr_idx[y[tr_idx] == 0]
    k = min(MAX_TRAIN // 2, len(pos), len(neg))
    sel = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])
    Xtr = torch.from_numpy(zscore(np.asarray(W[np.sort(sel)]))[:, None, :])
    ytr = torch.from_numpy(y[np.sort(sel)].astype(np.float32))
    net = Net().to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    steps = EPOCHS * int(np.ceil(len(ytr) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    net.train()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(ytr))
        for b in range(0, len(ytr), BATCH):
            ix = perm[b:b + BATCH]
            xb, yb = Xtr[ix].to(DEV), ytr[ix].to(DEV)
            opt.zero_grad(set_to_none=True); loss = lossf(net(xb), yb); loss.backward(); opt.step(); sched.step()
    net.eval(); out = np.empty(len(pred_idx), np.float32)
    with torch.no_grad():
        for b in range(0, len(pred_idx), 2048):
            ix = pred_idx[b:b + 2048]
            xb = torch.from_numpy(zscore(np.asarray(W[ix]))[:, None, :]).to(DEV)
            out[b:b + len(ix)] = torch.sigmoid(net(xb)).float().cpu().numpy()
    return out


def main(cohort):
    st = pd.read_parquet(RUNS / f"streams_{cohort}.parquet", columns=["window_id", "true_label", "fold"])
    W = np.load(NP / "wave" / f"{cohort}_125hz.npy", mmap_mode="r")
    wid = st.window_id.to_numpy(); y_w = np.zeros(W.shape[0], int); y_w[wid] = st.true_label.to_numpy()
    fold_w = np.full(W.shape[0], -1); fold_w[wid] = st.fold.to_numpy()
    folds = sorted(np.unique(st.fold))
    res = {"out": np.full(W.shape[0], np.nan, np.float32), **{f"in{k}": np.full(W.shape[0], np.nan, np.float32) for k in folds}}
    part = OUT / f"{cohort}_cnn_partial.npz"
    done = set(np.load(part, allow_pickle=True)["done"].tolist()) if part.exists() else set()
    if part.exists():
        z = np.load(part, allow_pickle=True); res = {k: z[k] for k in res}
    t0 = time.time()
    jobs = [("out", j) for j in folds] + [("pair", jk) for jk in itertools.combinations(folds, 2)]
    for kind, key in jobs:
        tag = f"{kind}{key}"
        if tag in done:
            continue
        if kind == "out":
            tr = np.flatnonzero((fold_w != key) & (fold_w >= 0)); te = np.flatnonzero(fold_w == key)
            res["out"][te] = train_predict(W, y_w, tr, te, SEED + key)
        else:
            j, k = key
            tr = np.flatnonzero((fold_w >= 0) & (fold_w != j) & (fold_w != k))
            pm = np.flatnonzero((fold_w == j) | (fold_w == k))
            p = train_predict(W, y_w, tr, pm, SEED + 10 * j + k)
            fj = fold_w[pm]
            res[f"in{k}"][pm[fj == j]] = p[fj == j]; res[f"in{j}"][pm[fj == k]] = p[fj == k]
        done.add(tag); np.savez(part, done=np.array(sorted(done), dtype=object), **res)
        print(f"{cohort} cnn {tag} done  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame({"window_id": wid, "cnn__out": res["out"][wid], **{f"cnn__in{k}": res[f"in{k}"][wid] for k in folds}})
    df.to_parquet(OUT / f"{cohort}_cnn.parquet", index=False)
    from sklearn.metrics import roc_auc_score
    print("DONE", cohort, "out-of-fold window AUROC", round(roc_auc_score(st.true_label, df.cnn__out), 4))


if __name__ == "__main__":
    main(sys.argv[1])
