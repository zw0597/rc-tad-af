#!/usr/bin/env python3
"""Icentia11k scale study, step 3: how many reported patients does a monitoring service need?

Patients are split by the classifier folds: fold 0 = shape-selection set, folds 1-3 = calibration pool,
fold 4 = fixed test set. The decoder shape is chosen once on fold 0 (CRC-feasible, minimum burden objective,
identical to choose_shape in run_decoders.py). For every calibration size n (patients with AF) and REPS random
draws from the pool, lambda is calibrated by CRC (patient unit) and the rule is applied to the test set.
Comparators: CRC + 60 s (raw stream, fixed 60-s minimum duration).
Also: alpha sweep with the full pool, and prevalence-reweighted alert load / alert PPV.
Outputs: icentia_scale/results/*.csv
"""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / "af66_work/scripts"))
import alertlib as al  # noqa: E402

D = Path.home() / "af66_work/npjdm/icentia_scale"
R = D / "results"; R.mkdir(exist_ok=True)
ALPHA, REPS, SEED = 0.10, 500, 20261206
SIZES = [10, 25, 50, 100, 200, 400, 800]


def load():
    zs = [np.load(f, allow_pickle=True) for f in sorted((D / "counts").glob("block_*.npz"))]
    C = np.concatenate([np.concatenate([z["raw"], z["hmm"]], axis=0) for z in zs], axis=2)  # (2*NS, L, P, 6)
    obs = np.concatenate([z["obs_sec"] for z in zs]); fold = np.concatenate([z["fold"] for z in zs])
    pats = np.concatenate([z["patients"] for z in zs])
    return C, SimpleNamespace(obs_sec=obs, patients=pats), fold


def choose_shape(C, tl, idx):
    best, best_obj = None, np.inf
    for s in al.ACTIVE:
        info = al.select(C, tl, idx, rule="crc", alpha=ALPHA, tail_weight=0.5, shapes=[s])
        if info["status"] == "certified" and info["tune_obj"] < best_obj:
            best, best_obj = s, info["tune_obj"]
    return best


def evaluate(C, tl, s, l, idx):
    c = C[s, l][idx]; has = c[:, 0] > 0
    miss = c[has, 1] / c[has, 0]
    fa = 24 * c[:, 3] / (tl.obs_sec[idx] / 3600)
    return dict(test_miss=miss.mean(), test_fa24=fa.mean(), test_fa24_p90=np.quantile(fa, 0.9),
                test_frac_gt10=(fa > 10).mean(), test_fa24_afpatients=fa[has].mean(), test_fa24_afree=fa[~has].mean(),
                test_alerts=c[:, 2].sum(), test_false=c[:, 3].sum(), test_days=tl.obs_sec[idx].sum() / 86400)


def main():
    C, tl, fold = load()
    has_af = C[0, 0, :, 0] > 0
    sel, pool, test = [np.flatnonzero(m) for m in (fold == 0, np.isin(fold, [1, 2, 3]), fold == 4)]
    print(f"patients {len(fold):,}; with AF {has_af.sum():,}; selection {len(sel)} ({has_af[sel].sum()} AF), "
          f"pool {len(pool)} ({has_af[pool].sum()} AF), test {len(test)} ({has_af[test].sum()} AF)", flush=True)
    shape = choose_shape(C, tl, sel)
    plain60 = al.SHAPES.index((0.0, 0, 2))
    rules = {"RC-TAD (shape from selection set)": shape, "CRC + 60 s": plain60}
    print("selected shape", al.shape_name(shape), flush=True)
    rng = np.random.default_rng(SEED); pool_af = pool[has_af[pool]]; pool_free = pool[~has_af[pool]]
    rows = []
    for n in [s for s in SIZES if s < len(pool_af)] + [len(pool_af)]:
        for rep in range(REPS if n < len(pool_af) else 1):
            cal_af = rng.choice(pool_af, n, replace=False) if n < len(pool_af) else pool_af
            # AF-free calibration patients do not enter the CRC risk; add a proportional share for the objective
            k = int(round(n * len(pool_free) / len(pool_af)))
            cal = np.concatenate([cal_af, rng.choice(pool_free, min(k, len(pool_free)), replace=False)])
            for name, s in rules.items():
                info = al.select(C, tl, cal, rule="crc", alpha=ALPHA, tail_weight=0.5, shapes=[s])
                r = dict(n_cal_af=n, rep=rep, rule=name, status=info["status"], lam=info["lambda"])
                if info["status"] == "certified":
                    r.update(evaluate(C, tl, s, info["l"], test))
                rows.append(r)
        print("size", n, "done", flush=True)
    d = pd.DataFrame(rows); d.to_csv(R / "calibration_size_draws.csv", index=False)
    g = d.groupby(["rule", "n_cal_af"])
    summ = pd.DataFrame({"draws": g.size(), "abstain_prob": g.apply(lambda x: (x.status == "abstain").mean()),
                         "mean_test_miss_certified": g.test_miss.mean(),
                         "p_test_miss_gt_alpha": g.apply(lambda x: (x.test_miss > ALPHA).mean() / max((x.status == 'certified').mean(), 1e-9)),
                         "median_fa24": g.test_fa24.median(), "fa24_q10": g.test_fa24.quantile(0.1), "fa24_q90": g.test_fa24.quantile(0.9),
                         "median_frac_gt10": g.test_frac_gt10.median()}).reset_index()
    summ.to_csv(R / "calibration_size_summary.csv", index=False); print(summ.round(3).to_string(index=False), flush=True)
    # alpha sweep with the full pool (shape re-chosen on the selection set at each alpha)
    sweep = []
    for a in [0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]:
        globals()["ALPHA"] = a
        s = choose_shape(C, tl, sel)
        for name, sh in {"RC-TAD": s, "CRC + 60 s": plain60}.items():
            if sh is None:
                sweep.append(dict(alpha=a, rule=name, status="no feasible shape")); continue
            info = al.select(C, tl, pool, rule="crc", alpha=a, tail_weight=0.5, shapes=[sh])
            r = dict(alpha=a, rule=name, shape=al.shape_name(sh), status=info["status"], lam=info["lambda"])
            if info["status"] == "certified":
                r.update(evaluate(C, tl, sh, info["l"], test))
            sweep.append(r)
    globals()["ALPHA"] = 0.10
    sw = pd.DataFrame(sweep); sw.to_csv(R / "alpha_sweep.csv", index=False); print(sw.round(3).to_string(index=False))
    # prevalence reweighting at alpha = 0.10 (full pool): alerts per 1,000 patient-days and alert PPV
    info = al.select(C, tl, pool, rule="crc", alpha=0.10, tail_weight=0.5, shapes=[shape])
    if info["status"] != "certified":
        print("prevalence analysis skipped: full-pool calibration abstained"); return
    c = C[shape, info["l"]][test]; has = c[:, 0] > 0; days = tl.obs_sec[test] / 86400
    a_af, f_af = c[has, 2].sum() / days[has].sum(), c[has, 3].sum() / days[has].sum()
    a_fr = c[~has, 2].sum() / days[~has].sum()
    prev = []
    for pi in [has.mean(), 0.02, 0.05, 0.10, 0.20, 0.40]:
        alerts = pi * a_af + (1 - pi) * a_fr; true = pi * (a_af - f_af)
        prev.append(dict(prevalence=pi, alerts_per_1000_patient_days=1000 * alerts, alert_ppv=true / alerts if alerts else np.nan))
    pv = pd.DataFrame(prev); pv.to_csv(R / "prevalence.csv", index=False); print(pv.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
