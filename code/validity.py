#!/usr/bin/env python3
"""Finite-sample validity and calibration-size study (population bootstrap).

The cohort's patients are treated as a finite super-population. Calibration
sets of size n are drawn i.i.d. (with replacement) from it, so exchangeability
holds exactly and the *true* risk of a selected rule is the population mean of
the per-patient loss, which can be computed exactly. This removes the test-set
sampling noise that a small held-out split would add.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import alertlib as al
from run_decoders import OTHER, ROOT, choose_shape, counts_for, load, rule_specs


def population(counts_out, tl, s, l):
    d = al.patient_table(counts_out[s, l], tl, np.arange(len(tl.patients)))
    return al.summarize(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["iridia", "ltafdb"], required=True)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--streams", default="ecgfounder,rr_hgb")
    args = ap.parse_args()
    out = ROOT / f"decoder_{args.dataset}"
    frame, tl = load(args.dataset)
    dev_frame, dev_tl = load(OTHER[args.dataset])
    for stream in args.streams.split(","):
        counts = counts_for(args.dataset, stream, frame, tl)["out"]
        dev = counts_for(OTHER[args.dataset], stream, dev_frame, dev_tl, role="dev")["out"]
        specs = rule_specs(choose_shape(dev, dev_tl, args.alpha, 0.5), choose_shape(dev, dev_tl, args.alpha, 0.0))
        dev_shape = specs["RC-TAD"]["shapes"][0]
        specs = {k: specs[k] for k in ("Empirical constraint", "LTT full grid", "RC-TAD-HP", "RC-TAD")}
        specs["Empirical (dev shape)"] = dict(rule="emp", tail_weight=0.5, shapes=[dev_shape])
        n = len(tl.patients)
        pop_cache: dict[tuple[int, int], dict] = {}
        rng = np.random.default_rng(20261128)
        rows = []
        sizes = sorted({10, 20, 30, 40, 60, 80, int(round(0.8 * n))} | ({120} if n >= 150 else set()))
        for n_cal in sizes:
            for r in range(args.reps if n_cal == int(round(0.8 * n)) else max(200, args.reps // 4)):
                cal = rng.integers(0, n, n_cal)
                for rule, cfg in specs.items():
                    if n_cal != int(round(0.8 * n)) and rule not in ("RC-TAD", "Empirical constraint", "Empirical (dev shape)"):
                        continue
                    info = al.select(counts, tl, cal, alpha=args.alpha, delta=args.delta, **cfg)
                    key = (info["s"], info["l"])
                    if key not in pop_cache:
                        pop_cache[key] = population(counts, tl, *key)
                    pm = pop_cache[key]
                    rows.append({"stream": stream, "n_cal": n_cal, "rep": r, "rule": rule, "status": info["status"],
                                 "true_risk": pm["patient_miss_rate"], "true_sens": pm["episode_sensitivity"],
                                 "true_fa24": pm["fa24_mean"], "true_cvar": pm["fa24_cvar90"]})
        df = pd.DataFrame(rows)
        df.to_csv(out / f"validity_pop_{stream}.csv", index=False)
        g = df.groupby(["n_cal", "rule"]).agg(mean_risk=("true_risk", "mean"),
                                               viol=("true_risk", lambda x: np.mean(x > args.alpha)),
                                               fa=("true_fa24", "mean"), cvar=("true_cvar", "mean"),
                                               abstain=("status", lambda x: np.mean(x == "abstain")))
        print(stream); print(g.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
