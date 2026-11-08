"""test_gate.py -- pytest suite for the pure decide() function (Module 4, Part B2).

Run from the assignment root folder:
    pytest -v partB/test_gate.py
Synthetic numbers only; no MLflow server or model files needed.
"""
import pytest

from eta_mlflow import decide

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 3.0}


def cand(**kw):
    c = {"mae": 8.0, "mae_rush": 10.0, "mae_rain": 9.0, "p95_ms": 4.0}   # clearly better
    c.update(kw)
    return c


def test_clear_improvement_is_promoted():
    r = decide(PROD, cand())
    assert r["promote"] is True
    assert all(r["criteria"].values())
    assert set(r["criteria"]) == {"mae_gain", "latency", "rush_slice", "rain_slice"}


# ---------------- overall MAE gain (default 3 %)
def test_mae_gain_exactly_at_threshold_promotes():
    assert decide(PROD, cand(mae=9.70))["criteria"]["mae_gain"] is True          # gain = 3.0 %


def test_mae_gain_just_inside_threshold_promotes():
    assert decide(PROD, cand(mae=9.69))["promote"] is True                        # 3.1 %


def test_mae_gain_just_outside_threshold_blocks():
    r = decide(PROD, cand(mae=9.71))                                              # 2.9 %
    assert r["criteria"]["mae_gain"] is False and r["promote"] is False


def test_worse_candidate_blocks():
    assert decide(PROD, cand(mae=10.5))["promote"] is False


def test_custom_min_rel_gain():
    assert decide(PROD, cand(mae=8.0), min_rel_gain=0.60)["promote"] is False     # 20 % < 60 %
    assert decide(PROD, cand(mae=3.9), min_rel_gain=0.60)["promote"] is True      # 61 %


# ---------------- latency (default 10 ms)
@pytest.mark.parametrize("p95,ok", [(9.99, True), (10.0, True), (10.01, False)])
def test_latency_boundary(p95, ok):
    r = decide(PROD, cand(p95_ms=p95))
    assert r["criteria"]["latency"] is ok and r["promote"] is ok


# ---------------- slices (default: at most 5 % worse than prod)
@pytest.mark.parametrize("slice_key,prod_val", [("mae_rush", 12.0), ("mae_rain", 11.0)])
def test_slice_just_inside_allowed(slice_key, prod_val):
    r = decide(PROD, cand(**{slice_key: prod_val * 1.049}))
    assert r["promote"] is True


@pytest.mark.parametrize("slice_key,crit,prod_val", [("mae_rush", "rush_slice", 12.0),
                                                     ("mae_rain", "rain_slice", 11.0)])
def test_slice_just_outside_blocks(slice_key, crit, prod_val):
    r = decide(PROD, cand(**{slice_key: prod_val * 1.051}))
    assert r["criteria"][crit] is False and r["promote"] is False


def test_better_overall_but_slice_regression_blocks():
    # big overall win cannot hide a rush-hour regression
    r = decide(PROD, cand(mae=5.0, mae_rush=14.0))
    assert r["criteria"]["mae_gain"] is True
    assert r["criteria"]["rush_slice"] is False
    assert r["promote"] is False


def test_custom_slice_threshold():
    c = cand(mae_rain=11.0 * 1.08)                                                # 8 % worse on rain
    assert decide(PROD, c)["promote"] is False
    assert decide(PROD, c, max_slice_regression=0.10)["promote"] is True


def test_decide_is_pure():
    p, c = dict(PROD), cand()
    decide(p, c)
    assert p == PROD and c == cand()                                              # inputs not mutated
    assert decide(p, c) == decide(p, c)                                           # deterministic
