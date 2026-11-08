"""test_gate.py -- tests for the pure decide() function (synthetic numbers, no MLflow server needed).
Run from the repo root: pytest partB -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eta_mlflow import decide  # noqa: E402

PROD = dict(mae=10.0, mae_rush=20.0, mae_rain=12.0, p95_ms=3.0)


def cand(**kw):
    return {**dict(mae=6.0, mae_rush=9.0, mae_rain=6.0, p95_ms=4.0), **kw}


def test_clear_win_promotes():
    r = decide(PROD, cand())
    assert r["promote"] is True and all(r["criteria"].values())


def test_gain_exactly_at_threshold_passes():            # 10 -> 9.7 is exactly 3 %
    assert decide(PROD, cand(mae=9.7))["criteria"]["mae_gain"] is True


def test_gain_just_below_threshold_fails():             # 2.9 % improvement
    r = decide(PROD, cand(mae=9.71))
    assert r["criteria"]["mae_gain"] is False and r["promote"] is False


def test_worse_overall_mae_fails():
    assert decide(PROD, cand(mae=10.5))["promote"] is False


def test_latency_boundary():
    assert decide(PROD, cand(p95_ms=10.0))["criteria"]["p95_latency"] is True        # inclusive
    r = decide(PROD, cand(p95_ms=10.01))
    assert r["criteria"]["p95_latency"] is False and r["promote"] is False


def test_rush_slice_boundary():                          # allowed up to prod*1.05 = 21.0
    assert decide(PROD, cand(mae_rush=21.0))["criteria"]["rush_slice"] is True
    r = decide(PROD, cand(mae_rush=21.01))
    assert r["criteria"]["rush_slice"] is False and r["promote"] is False


def test_rain_slice_boundary():                          # allowed up to 12*1.05 = 12.6
    assert decide(PROD, cand(mae_rain=12.6))["criteria"]["rain_slice"] is True
    r = decide(PROD, cand(mae_rain=12.61))
    assert r["criteria"]["rain_slice"] is False and r["promote"] is False


def test_good_average_but_bad_slice_blocks_promotion():
    """The point of slice criteria: big overall gain must not hide a regression on rush hours."""
    r = decide(PROD, cand(mae=5.0, mae_rush=25.0))
    assert r["criteria"]["mae_gain"] is True and r["promote"] is False


def test_custom_thresholds_change_outcome():
    c = cand(mae=9.0)                                    # 10 % gain
    assert decide(PROD, c)["promote"] is True
    assert decide(PROD, c, min_rel_gain=0.15)["promote"] is False
    assert decide(PROD, cand(p95_ms=12), max_p95_ms=15)["promote"] is True
    assert decide(PROD, cand(mae_rush=22), max_slice_regression=0.10)["criteria"]["rush_slice"] is True


def test_return_shape_and_purity():
    p, c = dict(PROD), cand()
    snap = (dict(p), dict(c))
    r = decide(p, c)
    assert set(r) == {"criteria", "promote"} and isinstance(r["promote"], bool)
    assert (p, c) == snap                                # inputs not mutated


def test_gain_exactly_equal_uses_inclusive_comparison():
    """8 -> 6 is exactly 0.25 in binary floating point, so this pins '>=' (not '>')."""
    p = dict(PROD, mae=8.0)
    assert decide(p, cand(mae=6.0), min_rel_gain=0.25)["criteria"]["mae_gain"] is True
    assert decide(p, cand(mae=6.001), min_rel_gain=0.25)["criteria"]["mae_gain"] is False
