#!/usr/bin/env python3
"""Merge the from-scratch CNN stream (cnn/<c>_cnn.parquet) into runs/streams_<c>_3clf.parquet."""
import sys
from pathlib import Path
import pandas as pd

RUNS = Path.home() / "af66_work/runs"
NP = Path.home() / "af66_work/npjdm"

def main(c):
    st = pd.read_parquet(RUNS / f"streams_{c}.parquet")
    cn = pd.read_parquet(NP / "cnn" / f"{c}_cnn.parquet")
    out = st.merge(cn, on="window_id", how="left", validate="one_to_one")
    assert out.cnn__out.notna().mean() > 0.999, out.cnn__out.isna().mean()
    (RUNS / f"streams_{c}_3clf.parquet").unlink(missing_ok=True)
    out.to_parquet(RUNS / f"streams_{c}_3clf.parquet", index=False)
    print("wrote", c, out.shape, flush=True)

if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
