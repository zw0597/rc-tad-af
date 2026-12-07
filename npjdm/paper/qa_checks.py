#!/usr/bin/env python3
"""QA: (1) first-citation order of figures, tables, supplementary tables and equations; (2) every decimal number in the
main text is traceable to an analysis output (CSV/JSON), allowing rounding to the printed precision and percentages."""
import glob, json, re
from pathlib import Path
import numpy as np, pandas as pd
L = Path(__file__).parent; NP = L.parent
tex = (L / "main.tex").read_text()
body = tex[tex.index("\\begin{document}"):tex.index("\\bibliography")]
# ---------- (1) order
for pat, name in [(r"Fig(?:s)?\.~\\ref\{fig(\d)\}", "Figure"), (r"Table~\\ref\{tab(\d)\}", "Table"), (r"Supplementary Table~(\d)", "Supp Table"),
                  (r"equations? \((\d+)\)", "Equation")]:
    seen = []
    for m in re.finditer(pat, body):
        v = int(m.group(1))
        if v not in seen:
            seen.append(v)
    ok = seen == sorted(seen)
    print(f"{name:11s} first-citation order {seen} -> {'OK' if ok else 'OUT OF ORDER'}")
# ---------- (2) traceability
vals = []
def harvest(x):
    if isinstance(x, dict):
        for v in x.values(): harvest(v)
    elif isinstance(x, list):
        for v in x: harvest(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x):
        vals.append(float(x))
for f in glob.glob(str(NP / "**/*.csv"), recursive=True) + glob.glob(str(Path.home() / "af66_work/runs/decoder_*_dev*/*.csv")):
    if "draws" in f or "patients_" in Path(f).name or "audit_patients" in f:
        continue
    try:
        d = pd.read_csv(f)
    except Exception:
        continue
    for c in d.select_dtypes("number").columns:
        vals += [float(v) for v in d[c].dropna().to_numpy()]
for f in glob.glob(str(NP / "**/*.json"), recursive=True):
    try:
        harvest(json.load(open(f)))
    except Exception:
        pass
cands = set()
for v in vals:
    for k in (1, 2, 3):
        cands.add(f"{v:.{k}f}"); cands.add(f"{100 * v:.{k - 1}f}" if k > 1 else f"{100 * v:.0f}")
# strip figure/table environments' LaTeX commands but keep text
txt = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", body, flags=re.S)
txt = re.sub(r"\\cite\{[^}]*\}", " ", txt)
nums = re.findall(r"(?<![\w.])(\d+\.\d+)(?![\w.])", txt)
miss = sorted(set(n for n in nums if n not in cands), key=float)
print(f"\nDecimal numbers in text: {len(set(nums))}; not found in outputs: {len(miss)}")
print(" ".join(miss))
