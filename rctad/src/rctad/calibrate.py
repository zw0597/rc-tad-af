"""Local calibration of the alert threshold to a pre-specified per-patient episode miss rate.

Guarantee (conformal risk control with the patient as the unit): if the calibration patients with AF and a
future patient are exchangeable, the selected rule satisfies E[miss rate of the future patient] <= alpha.
If no threshold satisfies the calibrated bound, the procedure abstains (readiness check failed).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .core import (LAMBDAS, Timeline, build_timeline, cvar, decode, hmm_transitions, objective, patient_counts,
                   smooth)


@dataclass
class Rule:
    """A decoder shape (selected on a development cohort) plus optional HMM smoothing."""
    delta: float = 0.2
    gap: int = 2
    dur: int = 2
    hmm: bool = True
    stay1: float | None = None   # HMM transitions; estimated from the calibration data if None
    stay0: float | None = None

    @property
    def shape(self):
        return (self.delta, self.gap, self.dur)


@dataclass
class CalibrationReport:
    status: str                      # "ready" or "abstain"
    alpha: float
    threshold: float | None
    rule: dict
    n_patients: int
    n_patients_with_af: int
    min_patients_needed: int         # ceil(1/alpha - 1): necessary condition for any admissible threshold
    calibration_miss_rate: float | None
    calibrated_bound: float | None   # (n * miss + 1) / (n + 1)
    expected_false_alerts_per_24h: float | None
    p90_false_alerts_per_24h: float | None
    share_patients_gt10_false_alerts: float | None
    smallest_attainable_alpha: float  # bound at the lowest informative threshold
    reason: str
    groups: dict | None = None

    def to_json(self, path=None):
        s = json.dumps(asdict(self), indent=2, default=float)
        if path:
            open(path, "w").write(s)
        return s


def _stream(tl: Timeline, rule: Rule) -> tuple[np.ndarray, Rule]:
    p = tl.frame["prob"].to_numpy(float)
    if not rule.hmm:
        return p, rule
    if rule.stay1 is None or rule.stay0 is None:
        # Transitions estimated on the calibration patients themselves make the smoother depend on their labels,
        # so the guarantee becomes approximate. For the exact guarantee, pass transitions fitted on the
        # classifier's training patients (Rule(stay1=..., stay0=...)).
        s1, s0 = hmm_transitions(tl)
        rule = Rule(rule.delta, rule.gap, rule.dur, True, s1, s0)
        rule._estimated_on_calibration = True
    return smooth(p, tl, rule.stay1, rule.stay0), rule


def _endpoints(q: np.ndarray, lam: float, rule: Rule, tl: Timeline, idx: np.ndarray):
    c = patient_counts(decode(q, lam, rule.shape, tl), tl)[idx]
    hours = tl.obs_sec[idx] / 3600.0
    has = c[:, 0] > 0
    miss = float(np.mean(c[has, 1] / c[has, 0])) if has.any() else float("nan")
    fa24 = 24.0 * c[:, 3] / hours
    fph = 24.0 * (c[:, 5] / 3600.0) / hours
    return miss, fa24, fph, int(has.sum())


def calibrate(windows: pd.DataFrame, alpha: float = 0.10, rule: Rule | None = None, tail_weight: float = 0.5,
              group_col: str | None = None) -> CalibrationReport:
    """Calibrate the threshold on previously reported recordings (window table with prob and af_fraction).

    Among thresholds whose calibrated bound (n * miss + 1) / (n + 1) is <= alpha (an initial segment of the
    grid, because the miss rate cannot decrease with the threshold), the one with the lowest alert-load
    objective is returned. With group_col, the threshold is calibrated separately within each group
    (group-conditional guarantee) and the report lists every group.
    """
    rule = rule or Rule()
    if group_col:
        reps = {}
        for g, sub in windows.groupby(group_col):
            reps[str(g)] = asdict(calibrate(sub.drop(columns=[group_col]), alpha, rule, tail_weight))
        ok = all(r["status"] == "ready" for r in reps.values())
        return CalibrationReport("ready" if ok else "abstain", alpha, None, asdict(rule),
                                 int(windows["patient_id"].nunique()),
                                 sum(r["n_patients_with_af"] for r in reps.values()),
                                 math.ceil(1 / alpha - 1), None, None, None, None, None,
                                 max(r["smallest_attainable_alpha"] for r in reps.values()),
                                 "group-conditional calibration: " + ("all groups ready" if ok else
                                 "at least one group abstained"), reps)
    if "prob" not in windows or "af_fraction" not in windows:
        raise ValueError("calibration needs columns prob and af_fraction")
    tl = build_timeline(windows)
    q, rule = _stream(tl, rule)
    idx = np.arange(len(tl.patients))
    need = math.ceil(1 / alpha - 1)
    best, best_obj, first_bound, chosen = None, np.inf, None, None
    n_af = 0
    for lam in LAMBDAS[1:]:
        miss, fa24, fph, n_af = _endpoints(q, float(lam), rule, tl, idx)
        bound = (n_af * miss + 1.0) / (n_af + 1.0)
        if first_bound is None:
            first_bound = bound
        if bound > alpha:
            break
        obj = objective(fa24, fph, tail_weight)
        if obj < best_obj:
            best, best_obj, chosen = float(lam), obj, (miss, bound, fa24)
    common = dict(alpha=alpha, rule=asdict(rule), n_patients=len(tl.patients), n_patients_with_af=n_af,
                  min_patients_needed=need, smallest_attainable_alpha=float(first_bound))
    if best is None:
        why = (f"only {n_af} calibration patients with AF; at least {need} are needed for alpha={alpha}"
               if n_af < need else
               f"the lowest attainable calibrated miss-rate bound is {first_bound:.3f} > alpha={alpha}: label more "
               f"patients, improve the classifier, change the rule, or relax alpha explicitly")
        return CalibrationReport("abstain", threshold=None, calibration_miss_rate=None, calibrated_bound=None,
                                 expected_false_alerts_per_24h=None, p90_false_alerts_per_24h=None,
                                 share_patients_gt10_false_alerts=None, reason=why, **common)
    miss, bound, fa24 = chosen
    return CalibrationReport("ready", threshold=best, calibration_miss_rate=float(miss), calibrated_bound=float(bound),
                             expected_false_alerts_per_24h=float(fa24.mean()),
                             p90_false_alerts_per_24h=float(np.percentile(fa24, 90)),
                             share_patients_gt10_false_alerts=float(np.mean(fa24 > 10)),
                             reason="admissible threshold found" + _note(rule), **common)


def _note(rule: Rule) -> str:
    return ("; HMM transitions were estimated on the calibration patients, so the guarantee is approximate"
            if getattr(rule, "_estimated_on_calibration", False) else "")


def apply(windows: pd.DataFrame, report: CalibrationReport | dict) -> pd.DataFrame:
    """Run a calibrated rule on new recordings (window table with prob). Returns alert intervals."""
    from .core import alert_intervals
    r = report if isinstance(report, dict) else asdict(report)
    if r["status"] != "ready":
        raise RuntimeError("calibration abstained: no rule may be deployed (" + r["reason"] + ")")
    rule = Rule(**r["rule"])
    tl = build_timeline(windows)
    p = tl.frame["prob"].to_numpy(float)
    q = smooth(p, tl, rule.stay1, rule.stay0) if rule.hmm else p
    return alert_intervals(decode(q, r["threshold"], rule.shape, tl), tl)
