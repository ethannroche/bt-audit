"""Historical sensitivity to the strongest and weakest contiguous return windows."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _summary(returns: np.ndarray, periods_per_year: int) -> dict:
    mean = float(returns.mean())
    deviation = float(returns.std(ddof=1))
    ratio = mean / deviation * math.sqrt(periods_per_year) if deviation and np.ptp(returns) > 0 else None
    if not math.isfinite(mean) or not math.isfinite(deviation) or (
        ratio is not None and not math.isfinite(ratio)
    ):
        raise ValueError("concentration statistics exceed the supported numeric range")
    return {"mean_per_period": mean, "annualized_ratio": ratio}


def concentration(
    returns: np.ndarray,
    periods_per_year: int,
    window: int,
    active: bool = False,
    dates: list[str] | None = None,
) -> dict:
    """Zero out one observed contiguous block at a time, keeping the sample length fixed."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or len(r) < 2 or not np.isfinite(r).all():
        raise ValueError("concentration analysis needs at least two complete, finite returns")
    if type(window) is not int or not 1 <= window < len(r):
        raise ValueError("concentration window must be at least 1 and shorter than the return series")
    if type(periods_per_year) is not int or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")
    if dates is not None and len(dates) != len(r):
        raise ValueError("one date is required per return")
    if not active and (r < -1).any():
        raise ValueError("raw simple returns below -100% cannot describe a wealth path")

    sums = pd.Series(r).rolling(window).sum().to_numpy()[window - 1:]
    if not np.isfinite(sums).all():
        raise ValueError("concentration window sums exceed the supported numeric range")

    def neutralized(start: int) -> dict:
        end = start + window
        stress = r.copy()
        stress[start:end] = 0
        return {
            "start_period": start + 1,
            "end_period": end,
            "start_date": dates[start] if dates is not None else None,
            "end_date": dates[end - 1] if dates is not None else None,
            "window_return_sum": float(sums[start]),
            **_summary(stress, periods_per_year),
        }

    # Equivalent sums can differ by a few bits after a sliding update. Prefer
    # the earliest candidate within rounding error of the extreme.
    precision = float(np.abs(r).max()) * (8 * window * np.finfo(float).eps)
    strongest_start = int(np.flatnonzero(sums >= sums.max() - precision)[0])
    weakest_start = int(np.flatnonzero(sums <= sums.min() + precision)[0])
    original = _summary(r, periods_per_year)
    strongest = neutralized(strongest_start)
    weakest = neutralized(weakest_start)
    return {
        "window": window,
        "periods": len(r),
        "metric": "information ratio" if active else "Sharpe",
        "original": original,
        "strongest_neutralized": strongest,
        "weakest_neutralized": weakest,
        "positive_mean_depends_on_strongest_window": (
            original["mean_per_period"] > 0 and strongest["mean_per_period"] <= 0
        ),
    }
