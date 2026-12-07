#!/usr/bin/env python3
"""Nested evaluation of risk-controlled tail-aware alert decoding (RC-TAD).

Design: the decoder *shape* (hysteresis width, merge gap, minimum duration) is
chosen once on a development cohort (the other database) by the tail-aware
burden objective; at the target cohort only the scalar threshold lambda is
calibrated on tuning patients with conformal risk control (marginal guarantee)
or Learn-then-Test (high-probability guarantee), and the rule is applied once
to the held-out patients of every outer fold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import alertlib as al

R = Path(os.environ.get("AF_DATA_ROOT", Path.home() / "af_data"))
ROOT = Path.home() / "af66_work/runs"
import os
ALL_SHAPES = os.environ.get("AF66_ALL_SHAPES") == "1"
if ALL_SHAPES:
    al.ACTIVE_RAW = list(range(len(al.SHAPES)))
    al.ACTIVE = al.ACTIVE_RAW + [al.NS + i for i in al.ACTIVE_RAW]
OTHER = {"iridia": "ltafdb", "ltafdb": "iridia"}
# extra cohorts (npj DM extension): AF66_DEV="shdb:iridia,cpsc:ltafdb" sets the development cohort per target
for _kv in filter(None, os.environ.get("AF66_DEV", "").split(",")):
    _t, _d = _kv.split(":"); OTHER[_t] = _d
LAM_INDEX = {round(float(v), 4): i for i, v in enumerate(al.LAMBDAS)}
TAG = f"_{os.environ['AF66_TAG']}" if os.environ.get("AF66_TAG") else ""          # alternative stream file
HMM_MODE = f"_{os.environ['AF66_HMM_MODE']}" if os.environ.get("AF66_HMM_MODE") else ""  # causal smoother


def load(dataset: str) -> tuple[pd.DataFrame, al.Timeline]:
    frame = pd.read_parquet(ROOT / f"streams_{dataset}{TAG}.parquet")
    native = None
    if dataset == "ltafdb":
        native = pd.read_csv(R / "qa/ltafdb_annotation_manifest_v2_continuous/native_af_episodes.csv",
                             dtype={"subject_id": str, "source_record_id": str})
    tl = al.build_timeline(frame, native)
    return tl.frame, tl


def _raw_counts(dataset, stream, frame, tl, suffix=""):
    cache = ROOT / f"decoder_{dataset}{TAG}" / f"counts_{stream}{suffix}{HMM_MODE if suffix else ''}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return dict(np.load(cache))
    if suffix:
        hm = pd.read_parquet(ROOT / f"streams_{dataset}{TAG}_hmm{HMM_MODE}.parquet")
        src = frame[["window_id"]].merge(hm, on="window_id", how="left", validate="one_to_one")
    else:
        src = frame
    cols = ["out"] + [f"in{k}" for k in sorted(frame["fold"].unique())] + (["devout"] if suffix else [])
    counts = {c: al.grid_counts(src[f"{stream}__{c}"].to_numpy(), tl) for c in cols}
    np.savez_compressed(cache, **counts)
    return counts


def counts_for(dataset: str, stream: str, frame: pd.DataFrame, tl: al.Timeline, role: str = "target") -> dict[str, np.ndarray]:
    """Counts for the combined family (raw shapes, then HMM-smoothed shapes).
    role='dev': HMM part uses the cohort's own transitions (development use)."""
    raw = _raw_counts(dataset, stream, frame, tl)
    hmm = _raw_counts(dataset, stream, frame, tl, "_hmm")
    out = {}
    for key in raw:
        h = hmm["devout"] if (role == "dev" and key == "out") else hmm[key]
        out[key] = np.concatenate([raw[key], h], axis=0)
    return out


def choose_shape(counts_out: np.ndarray, tl: al.Timeline, alpha: float, tail_weight: float, shapes=None) -> int:
    """Development-cohort shape selection: CRC-calibrated lambda per shape, then
    minimise mean + w * CVaR90 false alerts per 24 h over all patients."""
    idx = np.arange(len(tl.patients))
    best, best_obj = 0, np.inf
    for s in (al.ACTIVE if shapes is None else shapes):
        info = al.select(counts_out, tl, idx, rule="crc", alpha=alpha, tail_weight=tail_weight, shapes=[s])
        obj = info["tune_obj"] if info["status"] == "certified" else np.inf
        if obj < best_obj:
            best, best_obj = s, obj
    return best


def f1_threshold(p: np.ndarray, y: np.ndarray) -> float:
    best, thr = -1.0, 0.5
    for t in al.LAMBDAS:
        pr = p >= t
        tp = np.sum(pr & (y == 1)); fp = np.sum(pr & (y == 0)); fn = np.sum(~pr & (y == 1))
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best:
            best, thr = f1, float(t)
    return thr


def rule_specs(dev_shape: int, dev_shape_mean: int, dev_shape_raw: int | None = None) -> dict[str, dict | None]:
    plain = al.SHAPES.index((0.0, 0, 1))
    return {
        "Fixed 0.5": None,
        "Fixed 0.5 + 60 s": None,
        "Window-F1 threshold": None,
        "Empirical constraint": dict(rule="emp", tail_weight=0.5),
        "LTT full grid": dict(rule="rc", tail_weight=0.5),
        "CRC threshold only": dict(rule="crc", tail_weight=0.5, shapes=[plain]),
        "RC-TAD (mean objective)": dict(rule="crc", tail_weight=0.0, shapes=[dev_shape_mean]),
        "RC-TAD (no smoothing)": dict(rule="crc", tail_weight=0.5, shapes=[dev_shape_raw if dev_shape_raw is not None else dev_shape]),
        "CRC + 60 s": dict(rule="crc", tail_weight=0.5, shapes=[al.SHAPES.index((0.0, 0, 2))]),
        "HMM-Viterbi": None,
        "RC-TAD-HP": dict(rule="rc", tail_weight=0.5, shapes=[dev_shape]),
        "RC-TAD (split)": dict(rule="crc", tail_weight=0.5, shapes=[dev_shape]),
        "RC-TAD": dict(rule="crc", tail_weight=0.5, shapes=[dev_shape]),
        "RC-TAD (local shape)": dict(local=True),
    }


def hmm_transitions(frame: pd.DataFrame, mask: np.ndarray, seq_start: np.ndarray) -> tuple[float, float]:
    """Stay probabilities P(AF->AF), P(non->non) estimated from reference labels of tuning windows."""
    y = frame["true_label"].to_numpy(int)
    prev_ok = mask & np.r_[False, mask[:-1]] & ~seq_start
    idx = np.flatnonzero(prev_ok)
    frm, to = y[idx - 1], y[idx]
    n1, n0 = max(1, np.sum(frm == 1)), max(1, np.sum(frm == 0))
    stay1 = 1 - np.sum((frm == 1) & (to == 0)) / n1
    stay0 = 1 - np.sum((frm == 0) & (to == 1)) / n0
    return float(np.clip(stay1, 1e-6, 1 - 1e-6)), float(np.clip(stay0, 1e-6, 1 - 1e-6))


def viterbi_mask(p: np.ndarray, seq_start: np.ndarray, rows: np.ndarray, stay1: float, stay0: float) -> np.ndarray:
    """Two-state Viterbi on windows `rows` (sorted); emissions use the balanced-probe posterior."""
    out = np.zeros(len(p), dtype=bool)
    pc = np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1 - 1e-6)
    e1, e0 = np.log(pc), np.log(1 - pc)
    t11, t10, t00, t01 = np.log(stay1), np.log(1 - stay1), np.log(stay0), np.log(1 - stay0)
    starts = rows[seq_start[rows] | np.r_[True, np.diff(rows) != 1]]
    bounds = list(starts) + [rows[-1] + 1]
    for a, b in zip(bounds[:-1], bounds[1:]):
        n = b - a
        bp1 = np.zeros(n, dtype=bool); bp0 = np.zeros(n, dtype=bool)
        d1, d0 = np.log(0.5) + e1[a], np.log(0.5) + e0[a]
        for t in range(1, n):
            c11, c01 = d1 + t11, d0 + t01
            c10, c00 = d1 + t10, d0 + t00
            bp1[t] = c11 >= c01
            bp0[t] = c10 > c00
            d1 = (c11 if bp1[t] else c01) + e1[a + t]
            d0 = (c10 if bp0[t] else c00) + e0[a + t]
        state = d1 >= d0
        for t in range(n - 1, -1, -1):
            out[a + t] = state
            state = bp1[t] if state else bp0[t]
    return out


def nested(counts, tl, frame, stream, specs, alpha, delta):
    pat_fold = frame.groupby("patient_id")["fold"].first().reindex(tl.patients).to_numpy(int)
    tables = {r: [] for r in specs}
    log = []
    for k in sorted(np.unique(pat_fold)):
        tune, test = np.flatnonzero(pat_fold != k), np.flatnonzero(pat_fold == k)
        for rule, cfg in specs.items():
            if rule == "Fixed 0.5":
                s, l, info = al.SHAPES.index((0.0, 0, 1)), LAM_INDEX[0.5], {"status": "fixed"}
            elif rule == "Fixed 0.5 + 60 s":
                s, l, info = al.SHAPES.index((0.0, 0, 2)), LAM_INDEX[0.5], {"status": "fixed"}
            elif rule == "HMM-Viterbi":
                st1, st0 = hmm_transitions(frame, (frame["fold"] != k).to_numpy(), tl.seq_start)
                rows = np.flatnonzero((frame["fold"] == k).to_numpy())
                mask = viterbi_mask(frame[f"{stream}__out"].to_numpy(float), tl.seq_start, rows, st1, st0)
                d = al.patient_table(al.patient_counts(mask, tl), tl, test)
                d["fold"] = k
                tables[rule].append(d)
                log.append({"stream": stream, "fold": int(k), "rule": rule, "shape": f"stay1={st1:.4f},stay0={st0:.4f}",
                            "lambda": float("nan"), "status": "tuned"})
                continue
            elif rule == "RC-TAD (local shape)":
                # Shape selected on half of the tuning folds (CRC-feasible, lowest alert load), threshold calibrated
                # by CRC on the other half; the shape never sees the calibration half, so Theorem 1 holds exactly.
                tf = [f for f in sorted(np.unique(pat_fold)) if f != k]
                half_a = np.flatnonzero(np.isin(pat_fold, tf[: len(tf) // 2]))
                half_b = np.flatnonzero(np.isin(pat_fold, tf[len(tf) // 2:]))
                s_loc, best = None, np.inf
                for sg in al.ACTIVE:
                    ia = al.select(counts[f"in{k}"], tl, half_a, rule="crc", alpha=alpha, tail_weight=0.5, shapes=[sg])
                    if ia["status"] == "certified" and ia["tune_obj"] < best:
                        s_loc, best = sg, ia["tune_obj"]
                if s_loc is None:
                    info = {"status": "abstain", "s": 0, "l": 0, "tune_risk": 0.0, "n_cal": len(half_b)}
                else:
                    info = al.select(counts[f"in{k}"], tl, half_b, rule="crc", alpha=alpha, tail_weight=0.5, shapes=[s_loc])
                s, l = info["s"], info["l"]
            elif rule == "RC-TAD (split)":
                folds = sorted(np.unique(pat_fold))
                c = folds[(folds.index(k) + 1) % len(folds)]
                cal = np.flatnonzero(pat_fold == c)
                info = al.select(counts[f"in{k}"], tl, cal, alpha=alpha, delta=delta, **cfg)
                s, l = info["s"], info["l"]
                d = al.patient_table(counts[f"in{c}"][s, l], tl, test)
                d["fold"] = k
                tables[rule].append(d)
                log.append({"stream": stream, "fold": int(k), "rule": rule, "shape": str(al.shape_name(s)),
                            "lambda": float(al.LAMBDAS[l]), "status": info.get("status"),
                            "tune_risk": info.get("tune_risk"), "n_cal": info.get("n_cal"), "cal_fold": int(c)})
                continue
            elif rule == "Window-F1 threshold":
                m = (frame["fold"] != k) & (frame["include"] == 1)
                thr = f1_threshold(frame.loc[m, f"{stream}__in{k}"].to_numpy(float), frame.loc[m, "true_label"].to_numpy(int))
                s, l, info = al.SHAPES.index((0.0, 0, 1)), LAM_INDEX[round(thr, 4)], {"status": "tuned"}
            else:
                info = al.select(counts[f"in{k}"], tl, tune, alpha=alpha, delta=delta, **cfg)
                s, l = info["s"], info["l"]
            d = al.patient_table(counts["out"][s, l], tl, test)
            d["fold"] = k
            tables[rule].append(d)
            log.append({"stream": stream, "fold": int(k), "rule": rule, "shape": str(al.shape_name(s)),
                        "lambda": float(al.LAMBDAS[l]), "status": info.get("status"),
                        "tune_risk": info.get("tune_risk"), "n_cal": info.get("n_cal"),
                        "n_certified": info.get("n_certified")})
    return {r: pd.concat(v, ignore_index=True).sort_values("patient").reset_index(drop=True) for r, v in tables.items()}, log


def bootstrap(tables, ref, reps, seed):
    rng = np.random.default_rng(seed)
    n = len(next(iter(tables.values())))
    keys = [k for k in al.summarize(tables[ref]) if k not in ("patients", "episodes")]
    boot = {r: {k: [] for k in keys} for r in tables}
    for _ in range(reps):
        ix = rng.integers(0, n, n)
        for r, t in tables.items():
            cur = al.summarize(t.iloc[ix])
            for k in keys:
                boot[r][k].append(cur[k])
    rows, drows = [], []
    ref_pt = al.summarize(tables[ref])
    for r, t in tables.items():
        pt = al.summarize(t)
        row = {"rule": r, **pt}
        for k in keys:
            row[f"{k}_lo"] = float(np.nanquantile(boot[r][k], 0.025))
            row[f"{k}_hi"] = float(np.nanquantile(boot[r][k], 0.975))
        rows.append(row)
        if r != ref:
            drow = {"rule": r, "reference": ref}
            for k in keys:
                diff = np.asarray(boot[ref][k]) - np.asarray(boot[r][k])
                drow[f"d_{k}"] = ref_pt[k] - pt[k]
                drow[f"d_{k}_lo"] = float(np.nanquantile(diff, 0.025))
                drow[f"d_{k}_hi"] = float(np.nanquantile(diff, 0.975))
            drows.append(drow)
    return pd.DataFrame(rows), pd.DataFrame(drows)


def window_metrics(frame, stream, reps, seed):
    f = frame[frame["include"] == 1]
    y = f["true_label"].to_numpy(int)
    p = f[f"{stream}__out"].to_numpy(float)
    uniq, inv = np.unique(f["patient_id"].to_numpy(), return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    pred = p >= 0.5
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))

    def m(yy, pp):
        return {"auroc": roc_auc_score(yy, pp), "auprc": average_precision_score(yy, pp), "brier": float(np.mean((pp - yy) ** 2))}

    out = m(y, p)
    out.update({"sen@0.5": tp / (tp + fn), "spe@0.5": tn / (tn + fp), "f1@0.5": 2 * tp / (2 * tp + fp + fn),
                "windows": int(len(y)), "af_windows": int(y.sum())})
    rng = np.random.default_rng(seed)
    bs = {k: [] for k in ("auroc", "auprc", "brier")}
    for _ in range(reps):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[ix].min() == y[ix].max():
            continue
        cur = m(y[ix], p[ix])
        for k in bs:
            bs[k].append(cur[k])
    for k in bs:
        out[f"{k}_lo"], out[f"{k}_hi"] = float(np.quantile(bs[k], 0.025)), float(np.quantile(bs[k], 0.975))
    return out


def resample_study(counts_out, tl, specs, alpha, delta, reps, seed, sizes):
    """Repeated random calibration/test patient splits on outer-test probabilities."""
    rng = np.random.default_rng(seed)
    n = len(tl.patients)
    rows = []
    for n_cal in sizes:
        for r in range(reps):
            perm = rng.permutation(n)
            cal, test = perm[:n_cal], perm[n_cal:]
            for rule, cfg in specs.items():
                info = al.select(counts_out, tl, cal, alpha=alpha, delta=delta, **cfg)
                sm = al.summarize(al.patient_table(counts_out[info["s"], info["l"]], tl, test))
                rows.append({"n_cal": n_cal, "rep": r, "rule": rule, "status": info["status"],
                             "test_risk": sm["patient_miss_rate"], "test_sens": sm["episode_sensitivity"],
                             "test_fa24": sm["fa24_mean"], "test_cvar": sm["fa24_cvar90"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--valid-reps", type=int, default=500)
    ap.add_argument("--streams", default="ecgfounder,rr_hgb")
    ap.add_argument("--quick", action="store_true", help="skip alpha sweep and resampling studies")
    args = ap.parse_args()
    out = ROOT / (f"decoder_{args.dataset}{TAG}{HMM_MODE}" + ("_allshapes" if ALL_SHAPES else "")
                  + (f"_dev{OTHER[args.dataset]}" if os.environ.get("AF66_DEV") else ""))
    out.mkdir(parents=True, exist_ok=True)
    frame, tl = load(args.dataset)
    dev_frame, dev_tl = load(OTHER[args.dataset])
    meta = {"dataset": args.dataset, "windows": len(frame), "patients": len(tl.patients),
            "reference_episodes": int(tl.ep_cover.shape[0]), "alpha": args.alpha, "delta": args.delta,
            "shapes": len(al.SHAPES), "lambdas": len(al.LAMBDAS), "dev_cohort": OTHER[args.dataset],
            "streams": {}}
    logs, summaries, deltas = [], [], []
    for stream in args.streams.split(","):
        counts = counts_for(args.dataset, stream, frame, tl)
        dev_counts = counts_for(OTHER[args.dataset], stream, dev_frame, dev_tl, role="dev")
        dev_shape = choose_shape(dev_counts["out"], dev_tl, args.alpha, 0.5)
        dev_shape_mean = choose_shape(dev_counts["out"], dev_tl, args.alpha, 0.0)
        dev_shape_raw = choose_shape(dev_counts["out"], dev_tl, args.alpha, 0.5, shapes=al.ACTIVE_RAW)
        specs = rule_specs(dev_shape, dev_shape_mean, dev_shape_raw)
        meta["streams"][stream] = {"dev_shape": al.shape_name(dev_shape), "dev_shape_mean": al.shape_name(dev_shape_mean), "dev_shape_raw": al.shape_name(dev_shape_raw),
                                   "window": window_metrics(frame, stream, 500, 20261128)}
        print(stream, "dev shape", al.shape_name(dev_shape), "mean-only", al.shape_name(dev_shape_mean), "raw", al.shape_name(dev_shape_raw), flush=True)
        tables, log = nested(counts, tl, frame, stream, specs, args.alpha, args.delta)
        logs += log
        for r, t in tables.items():
            t.to_csv(out / f"patients_{stream}_{r.replace(' ', '_').replace('/', '')}.csv", index=False)
        summ, dl = bootstrap(tables, "RC-TAD", args.reps, 20261128)
        summ.insert(0, "stream", stream); dl.insert(0, "stream", stream)
        summaries.append(summ); deltas.append(dl)
        print(summ[["rule", "patient_miss_rate", "episode_sensitivity", "episode_ppv", "fa24_mean", "fa24_median",
                    "fa24_cvar90", "frac_fa24_gt10", "burden_mae", "fp_min24"]].round(4).to_string(index=False), flush=True)
        if args.quick:
            continue
        # nested alpha sweep
        sweep = []
        for a in (0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30):
            ds = choose_shape(dev_counts["out"], dev_tl, a, 0.5)
            sp = {"RC-TAD": dict(rule="crc", tail_weight=0.5, shapes=[ds]),
                  "RC-TAD-HP": dict(rule="rc", tail_weight=0.5, shapes=[ds]),
                  "Empirical constraint": dict(rule="emp", tail_weight=0.5)}
            tb, lg = nested(counts, tl, frame, stream, sp, a, args.delta)
            for r, t in tb.items():
                st = [x["status"] for x in lg if x["rule"] == r]
                sweep.append({"stream": stream, "alpha": a, "rule": r, "abstain_folds": st.count("abstain"),
                              **al.summarize(t)})
        pd.DataFrame(sweep).to_csv(out / f"alpha_sweep_{stream}.csv", index=False)
        # validity and calibration-size studies on outer-test probabilities
        vspecs = {k: specs[k] for k in ("Empirical constraint", "LTT full grid", "RC-TAD-HP", "RC-TAD")}
        vspecs["Empirical (dev shape)"] = dict(rule="emp", tail_weight=0.5, shapes=[dev_shape])
        n = len(tl.patients)
        val = resample_study(counts["out"], tl, vspecs, args.alpha, args.delta, args.valid_reps, 7,
                             [int(round(0.8 * n))])
        val.to_csv(out / f"validity_{stream}.csv", index=False)
        print(val.groupby("rule").agg(mean_risk=("test_risk", "mean"),
                                      viol=("test_risk", lambda x: np.mean(x > args.alpha)),
                                      fa=("test_fa24", "mean")).round(4).to_string(), flush=True)
        sizes = [s for s in (10, 20, 30, 40, 60, 80, 100) if s <= n - 20]
        cs = resample_study(counts["out"], tl, {"RC-TAD": specs["RC-TAD"], "Empirical constraint": specs["Empirical constraint"]},
                            args.alpha, args.delta, 300, 11, sizes)
        cs.to_csv(out / f"calsize_{stream}.csv", index=False)
    pd.DataFrame(logs).to_csv(out / "selection_log.csv", index=False)
    pd.concat(summaries).to_csv(out / "summary.csv", index=False)
    pd.concat(deltas).to_csv(out / "paired_vs_rctad.csv", index=False)
    (out / "report.json").write_text(json.dumps(meta, indent=2, default=float))


if __name__ == "__main__":
    main()
