import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path.home() / "af66_work/scripts")); sys.path.insert(0, str(__import__("pathlib").Path.home() / "af66_work/npjdm/audit"))
import alertlib as al, run_decoders as rd
from deployment_audit import apple
frame, tl = rd.load("iridia")
p = np.nan_to_num(frame["rr_hgb__out"].to_numpy(float))
R = {"esc": al.decode(p, .5, (0., 0, 1), tl), "dev6": al.decode(p, .5, (0., 0, 12), tl), "apple": apple(p, tl)}
y = frame.true_label.to_numpy(int); seq = tl.seq_code; fold = frame.fold.to_numpy(); tf = frame.true_fraction.to_numpy()
out = []
for f in range(5):
    lam = {0: .825, 1: .875, 2: .8, 3: .8, 4: .85}[f]
    rc = al.decode(p, lam, (0.1, 0, 2), tl)
    for s in np.unique(seq[fold == f]):
        idx = np.flatnonzero(seq == s)
        for W in (720, 960):
            for a in range(0, len(idx) - W, 120):
                w = idx[a:a + W]; yy = y[w]; s0 = np.r_[True, np.zeros(W - 1, bool)]
                st, en = al.runs_with_breaks(yy == 1, s0)
                if not (3 <= len(st) <= 6): continue
                lens = en - st; gaps = st[1:] - en[:-1]
                if gaps.min() < 40 or lens.min() > 6 or lens.max() < 60: continue
                def stats(m):
                    mm = m[w]; ps, pe = al.runs_with_breaks(mm, s0)
                    fa = sum(tf[w][a_:b_].mean() < .5 for a_, b_ in zip(ps, pe)); found = sum(mm[a_:b_].mean() >= .5 for a_, b_ in zip(st, en))
                    return found, fa
                e, d6, ap, r = stats(R["esc"]), stats(R["dev6"]), stats(R["apple"]), stats(rc)
                if e[1] >= 3 and r[1] <= 1 and r[0] >= d6[0] and d6[0] < len(st):
                    out.append((len(st), lens.min(), lens.max(), e, d6, ap, r, f, frame.patient_id.iat[w[0]], frame.seq_id.iat[w[0]], frame.start_sec.iat[w[0]], W, lam))
o = pd.DataFrame(out, columns=["n", "min", "max", "esc", "dev6", "apple", "rc", "fold", "pid", "seq", "start", "W", "lam"])
print(len(o)); print(o.sort_values(["n"], ascending=False).drop_duplicates("pid").head(15).to_string())
