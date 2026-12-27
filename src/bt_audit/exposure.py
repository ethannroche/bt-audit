"""Compare actual exposure changes to renaming a strategy at the annual rebalance."""

from __future__ import annotations

from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from .walk import walk_forward


def audit_exposure(
    excess: pd.Series,
    positions: pd.DataFrame,
    *,
    train: int,
    test: int,
    gap: int = 1,
    fee_bps: float = 10,
) -> dict:
    """Score market/cash decisions, including exposure changes within and between folds.

    Supply same-period market minus cash returns in decimals and lagged 0/1
    positions (1 = market). Caller must construct signals before entry. Select
    by gross training mean. Start both paths in cash. No liquidation fee at end.
    The passive benchmark is continuous market exposure with no entry charge.
    """
    if (
        not isinstance(excess, pd.Series)
        or not isinstance(positions, pd.DataFrame)
        or not positions.index.equals(excess.index)
    ):
        raise ValueError("align the identical return and position indexes first")
    if (
        not pd.api.types.is_numeric_dtype(excess)
        or pd.api.types.is_bool_dtype(excess)
        or pd.api.types.is_complex_dtype(excess)
    ):
        raise ValueError("excess returns must be real numbers")
    if any(
        not pd.api.types.is_numeric_dtype(d) or pd.api.types.is_complex_dtype(d)
        for d in positions.dtypes
    ):
        raise ValueError("positions must be numeric market/cash indicators")
    if not positions.isin([0, 1]).all().all():
        raise ValueError("only complete binary exposures are supported")
    if (
        isinstance(fee_bps, bool)
        or not isinstance(fee_bps, Real)
        or not isfinite(fee_bps)
        or not 0 <= fee_bps <= 10_000
    ):
        raise ValueError("invalid one-way cost")
    market = excess.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(market).all():
        raise ValueError("excess returns must be finite")
    signals = positions.astype(int)
    active = (signals - 1).mul(market, axis=0)
    choice = walk_forward(active, train=train, test=test, gap=gap)
    start = train + gap
    ids = np.repeat(
        [positions.columns.get_loc(f["variant"]) for f in choice["folds"]],
        [f["n"] for f in choice["folds"]],
    )
    rows = np.arange(start, start + len(ids))
    matrix = signals.to_numpy()

    def score(columns):
        path = matrix[rows, columns]
        changes = np.abs(np.diff(path, prepend=0))
        gross = (path - 1) * market[rows] * 10_000
        net = gross - changes * float(fee_bps)
        return dict(
            trades=int(changes.sum()),
            gross_bp=float(gross.mean()),
            net_bp=float(net.mean()),
            months_in_market=int(path.sum()),
        )

    selected = score(ids)
    frozen = score(ids[0])
    return dict(
        selection=choice,
        fee_bps=float(fee_bps),
        selected=selected,
        frozen=frozen,
        net_gap_bp=selected["net_bp"] - frozen["net_bp"],
        beats_both=selected["net_bp"] > max(frozen["net_bp"], 0),
    )
