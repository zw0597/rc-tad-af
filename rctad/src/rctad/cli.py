"""Command line: rctad calibrate | rctad apply."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .calibrate import Rule, apply, calibrate


def _rule(a) -> Rule:
    return Rule(delta=a.delta, gap=a.gap, dur=a.dur, hmm=not a.no_hmm, stay1=a.stay1, stay0=a.stay0)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rctad", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="calibrate the alert threshold on previously reported recordings")
    c.add_argument("windows", help="CSV/Parquet: patient_id, record_id, start_sec, end_sec, prob, af_fraction")
    c.add_argument("--alpha", type=float, default=0.10, help="accepted expected per-patient miss rate")
    c.add_argument("--delta", type=float, default=0.2); c.add_argument("--gap", type=int, default=2)
    c.add_argument("--dur", type=int, default=2); c.add_argument("--no-hmm", action="store_true")
    c.add_argument("--stay1", type=float); c.add_argument("--stay0", type=float)
    c.add_argument("--group", help="column for group-conditional calibration (e.g. sex)")
    c.add_argument("--out", default="rctad_report.json")
    r = sub.add_parser("apply", help="run a calibrated rule on new recordings")
    r.add_argument("windows"); r.add_argument("--report", required=True); r.add_argument("--out", default="alerts.csv")
    a = ap.parse_args(argv)
    read = pd.read_parquet if a.windows.endswith(".parquet") else pd.read_csv
    w = read(a.windows)
    if a.cmd == "calibrate":
        rep = calibrate(w, a.alpha, _rule(a), group_col=a.group)
        rep.to_json(a.out)
        print(f"status: {rep.status}; threshold: {rep.threshold}; {rep.reason}")
        return 0 if rep.status == "ready" else 2
    rep = json.load(open(a.report))
    alerts = apply(w, rep)
    alerts.to_csv(a.out, index=False)
    print(f"{len(alerts)} alerts written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
