import math

import numpy as np
import pandas as pd
import pytest

from bt_audit.exposure import audit_exposure
from examples.Regions import evaluate


def sample():
    # Training likes A. On the test window A trades twice without changing rules.
    r = pd.Series([0.01, 0.02, -0.30, 0.04, 0.03, -0.01])
    p = pd.DataFrame({"A": [1, 1, 0, 1, 0, 0], "B": [0, 0, 1, 1, 1, 1]})
    return r, p


def test_charge_flips_not_renaming():
    r, p = sample()
    v = audit_exposure(r, p, train=2, test=3, fee_bps=10)
    assert v["selection"]["switches"] == 0
    assert v["selected"]["trades"] == 2
    assert v["selected"]["months_in_market"] == 1
    assert v["selected"]["net_bp"] == pytest.approx((-300 + 100 - 20) / 3)
    assert v["net_gap_bp"] == 0
    assert not v["beats_both"]


def test_rename_without_trade_and_truncated_tail():
    r = pd.Series([0.1, 0.1, -0.1, 0.5, -0.1, 0.1, 0.2, 0.1])
    p = pd.DataFrame({"A": [1, 1, 1, 1, 1, 0, 0, 0], "B": [0, 0, 0, 1, 1, 1, 1, 1]})
    v = audit_exposure(r, p, train=2, test=2)
    assert v["selection"]["switches"] == 1
    assert v["selection"]["held_observations"] == 5
    assert v["selected"]["trades"] == 1
    assert v["frozen"]["trades"] == 2
    assert v["net_gap_bp"] == pytest.approx((4000 + 10) / 5)


@pytest.mark.parametrize("fee", [-1, True, float("nan"), float("inf"), 10001])
def test_bad_fee(fee):
    with pytest.raises(ValueError):
        audit_exposure(*sample(), train=2, test=3, fee_bps=fee)


@pytest.mark.parametrize("val", [0.4, 2.0, math.nan, np.inf])
def test_exposures(val):
    r, p = sample()
    p = p.astype(float)
    p.loc[0, "A"] = val
    with pytest.raises(ValueError):
        audit_exposure(r, p, train=2, test=3)


def test_returns_must_be_aligned_and_finite():
    r, p = sample()
    with pytest.raises(ValueError):
        audit_exposure(r[::-1], p, train=2, test=3)
    r.loc[3] = np.inf
    with pytest.raises(ValueError):
        audit_exposure(r, p, train=2, test=3)


def test_future_perturbation_cannot_change_selection_or_past():
    r = np.random.default_rng(17)
    data = pd.DataFrame(
        {"cash": np.full(426, 0.001), "excess": r.normal(0.006, 0.05, 426)},
        index=pd.period_range("1990-07", periods=426, freq="M"),
    )
    past = evaluate(data)
    data.loc["2025-01":, "excess"] = -0.08
    future = evaluate(data)
    a, b = past["selection"]["folds"], future["selection"]["folds"]
    assert a[:-1] == b[:-1]
    assert a[-1]["variant"] == b[-1]["variant"]
    assert (
        len(a) == 9
        and a[0]["train_end"] == "2016-11"
        and a[-1]["test_end"] == "2025-12"
    )


def test_equal_totals_ignore_summation_order():
    from bt_audit.walk import walk_forward

    panel = pd.DataFrame(
        {
            "first": [0.1, 0.2, 0.3, 0.4, 0.0, 0.5],
            "second": [0.4, 0.3, 0.2, 0.1, 0.0, -0.1],
        }
    )
    assert walk_forward(panel, train=4, test=1)["frozen_variant"] == "first"
    panel.iloc[0, 1] += 1e-14
    assert walk_forward(panel, train=4, test=1)["frozen_variant"] == "second"
