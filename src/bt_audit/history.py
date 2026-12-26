"""Chronological diagnostics for a supplied return series. No selection or refitting."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def history(
    returns: np.ndarray,
    periods_per_year: int,
    window: int,
    active: bool = False,
    dates: list[str] | None = None,
) -> dict:
    """Annualized rolling ratios, plus peak, trough, and recovery for raw returns.

    Period numbers start at one. Period zero is initial wealth before row one.
    Windows slide by one observation. Undefined ratios have a null value.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or not np.isfinite(r).all():
        raise ValueError("rolling analysis needs a complete, finite series")
    if not isinstance(window, int) or not 2 <= window <= len(r):
        raise ValueError("window must be between 2 and the number of returns")
    if not isinstance(periods_per_year, int) or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")
    if dates is not None and len(dates) != len(r):
        raise ValueError("one date is required per return")

    def label(t):
        if t == 0:
            return "initial"
        return dates[t - 1] if dates is not None else int(t)

    windows = pd.Series(r).rolling(window)
    mean = windows.mean().to_numpy()[window - 1 :]
    std = windows.std(ddof=1).to_numpy()[window - 1 :]
    variable = (windows.max() > windows.min()).to_numpy()[window - 1 :]
    ratios = np.divide(
        mean * math.sqrt(periods_per_year), std, out=np.full_like(mean, np.nan), where=(std > 0) & variable
    )
    points = [
        {"start": label(t - window + 1), "end": label(t), "ratio": float(v) if np.isfinite(v) else None}
        for t, v in enumerate(ratios, window)
    ]
    valid = [p for p in points if p["ratio"] is not None]
    out = {
        "window": window,
        "metric": "information ratio" if active else "Sharpe",
        "points": points,
        "worst": min(valid, key=lambda p: p["ratio"], default=None),
        "nonpositive": sum(p["ratio"] <= 0 for p in valid),
        "undefined": len(points) - len(valid),
        "drawdowns": None,
    }
    if active:
        return out

    if (r < -1).any():
        raise ValueError("raw simple returns below -100% cannot describe a wealth path")
    # Work in log space so decades of compounding cannot overflow.
    with np.errstate(divide="ignore"):
        log_wealth = np.r_[0.0, np.cumsum(np.log1p(r))]
    episodes = []
    peak = trough = 0

    def record(end):
        episodes.append(
            {
                "peak": label(peak),
                "trough": label(trough),
                "recovery": label(end) if end is not None else None,
                "depth": float(-np.expm1(log_wealth[trough] - log_wealth[peak])),
                "periods": (end if end is not None else len(r)) - peak,
            }
        )

    for t in range(1, len(log_wealth)):
        if log_wealth[t] >= log_wealth[peak] - 1e-14:
            if trough != peak:
                record(t)
            peak = trough = t
        elif log_wealth[t] < log_wealth[trough]:
            trough = t
    if trough != peak:
        record(None)
    out["drawdowns"] = sorted(episodes, key=lambda e: -e["depth"])
    return out
