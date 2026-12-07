"""rctad must reproduce the study's analysis code exactly (decoder, endpoint accounting, HMM smoothing).
Run: python -m pytest tests -q   (needs the study's streams and scripts; skipped otherwise)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import os
STUDY = Path(os.environ.get("AF66_WORK", Path.home() / "af66_work"))
sys.path.insert(0, str(STUDY / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytestmark = pytest.mark.skipif(not (STUDY / "runs/streams_iridia.parquet").exists(), reason="study data absent")

import rctad.core as rc  # noqa: E402


@pytest.fixture(scope="module")
def data():
    import alertlib as al
    f = pd.read_parquet(STUDY / "runs/streams_iridia.parquet")
    f = f[f.patient_id.isin(sorted(f.patient_id.unique())[:40])].copy()
    tl_al = al.build_timeline(f)
    w = tl_al.frame.rename(columns={"seq_id": "record_id", "true_fraction": "af_fraction"})[
        ["patient_id", "record_id", "start_sec", "end_sec", "af_fraction", "rr_hgb__out"]].rename(columns={"rr_hgb__out": "prob"})
    tl_rc = rc.build_timeline(w)
    return al, tl_al, tl_rc


def test_alignment(data):
    al, tl_al, tl_rc = data
    assert np.array_equal(tl_al.patients, tl_rc.patients)
    assert np.array_equal(tl_al.seq_start, tl_rc.seq_start)
    assert tl_al.ep_cover.shape == tl_rc.ep_cover.shape


@pytest.mark.parametrize("lam", [0.002, 0.3, 0.6, 0.9])
@pytest.mark.parametrize("shape", [(0.0, 0, 1), (0.0, 0, 2), (0.2, 2, 2), (0.1, 1, 4)])
def test_decode_and_counts(data, lam, shape):
    al, tl_al, tl_rc = data
    p = tl_rc.frame["prob"].to_numpy(float)
    a = al.decode(p, lam, shape, tl_al); b = rc.decode(p, lam, shape, tl_rc)
    assert np.array_equal(a, b)
    assert np.allclose(al.patient_counts(a, tl_al), rc.patient_counts(b, tl_rc))


def test_hmm_smoothing(data):
    import smooth_streams as ss
    al, tl_al, tl_rc = data
    p = tl_rc.frame["prob"].to_numpy(float)
    s1, s0 = 0.97, 0.995
    ref = ss.forward_backward(p, tl_rc.seq_code, s1, s0)
    assert np.allclose(ref, rc.smooth(p, tl_rc, s1, s0), atol=1e-9)
    for lag in (0, 4):
        ref = ss.fixed_lag(p, tl_rc.seq_code, s1, s0, lag)
        assert np.allclose(ref, rc.smooth(p, tl_rc, s1, s0, lag=lag), atol=1e-9)


def test_calibration_runs(data):
    import rctad
    al, tl_al, tl_rc = data
    rep = rctad.calibrate(tl_rc.frame, alpha=0.10, rule=rctad.Rule(0.1, 0, 2, hmm=False))
    assert rep.status in ("ready", "abstain")
    assert rep.min_patients_needed == 9
    if rep.status == "ready":
        assert rep.calibrated_bound <= 0.10 + 1e-12
        alerts = rctad.apply(tl_rc.frame.drop(columns=["af_fraction"]), rep)
        assert {"patient_id", "record_id", "start_sec", "end_sec"} <= set(alerts.columns)
