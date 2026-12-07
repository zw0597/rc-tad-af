#!/usr/bin/env python3
"""Certified-only summary of decoder runs (abstaining folds excluded; lambda=0 fallback never reported as a result).
Writes npjdm/results/transfer_summary.csv and attainable_alpha.csv for every runs/decoder_*_dev* directory."""
import glob
from pathlib import Path
import numpy as np
import pandas as pd

RUNS = Path.home() / "af66_work/runs"; OUT = Path.home() / "af66_work/npjdm/results"
RULES = ["RC-TAD", "RC-TAD (local shape)", "RC-TAD (split)", "CRC + 60 s", "Empirical constraint", "HMM-Viterbi", "Fixed 0.5 + 60 s"]
rows, att = [], []
for d in sorted(glob.glob(str(RUNS / "decoder_*_dev*"))):
    name = Path(d).name; tgt, dev = name.replace("decoder_", "").split("_dev"); tag = "3clf" if "_3clf" in tgt else ""
    tgt = tgt.replace("_3clf", "")
    if not Path(f"{d}/selection_log.csv").exists():
        continue
    sel = pd.read_csv(f"{d}/selection_log.csv")
    for st in sel.stream.unique():
        for ru in RULES:
            g = sel[(sel.stream == st) & (sel.rule == ru)]
            f = Path(d) / f"patients_{st}_{ru.replace(' ', '_').replace('/', '')}.csv"
            if g.empty or not f.exists():
                continue
            ok = g.status.isin(["certified", "feasible", "fixed", "tuned"])
            folds = g.loc[ok, "fold"].astype(int).tolist()
            p = pd.read_csv(f); p = p[p.fold.isin(folds)]; af = p[p.n_ep > 0]
            rng = np.random.default_rng(20261207); ci = {}
            if len(af) >= 3:
                mr = af.miss_rate.to_numpy(); fa = p.fa24.to_numpy()
                bm = [mr[rng.integers(0, len(mr), len(mr))].mean() for _ in range(1000)]
                bf = [fa[rng.integers(0, len(fa), len(fa))].mean() for _ in range(1000)]
                ci = dict(miss_lo=np.quantile(bm, .025), miss_hi=np.quantile(bm, .975), fa24_lo=np.quantile(bf, .025), fa24_hi=np.quantile(bf, .975))
            rows.append(dict(target=tgt, dev=dev, set=tag or "2clf", stream=st, rule=ru, folds_ok=len(folds), folds=len(g),
                             af_patients=af.patient.nunique(), miss=af.miss_rate.mean() if len(af) else None,
                             share_miss_gt_alpha=(af.miss_rate > 0.10).mean() if len(af) else None,
                             fa24=p.fa24.mean() if len(p) else None, fa24_p90=p.fa24.quantile(0.9) if len(p) else None,
                             frac_fa24_gt10=(p.fa24 > 10).mean() if len(p) else None, **ci))
    for f in glob.glob(f"{d}/alpha_sweep_*.csv"):
        s = pd.read_csv(f); st = Path(f).stem.replace("alpha_sweep_", "")
        for ru, g in s.groupby("rule"):
            ok = g[(g.abstain_folds == 0) & (g.patient_miss_rate <= g.alpha)].sort_values("alpha")
            att.append(dict(target=tgt, dev=dev, set=tag or "2clf", stream=st, rule=ru,
                            smallest_alpha=ok.alpha.iloc[0] if len(ok) else None,
                            miss_at=ok.patient_miss_rate.iloc[0] if len(ok) else None, fa24_at=ok.fa24_mean.iloc[0] if len(ok) else None))
pd.DataFrame(rows).to_csv(OUT / "transfer_summary.csv", index=False)
pd.DataFrame(att).to_csv(OUT / "attainable_alpha.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
