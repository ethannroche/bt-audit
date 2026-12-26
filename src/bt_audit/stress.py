"""Cost and sizing stress tests.

Reference for the bootstrap
---------------------------
Politis, D. N. and Romano, J. P. (1994). The Stationary Bootstrap. Journal of the American
Statistical Association 89(428). Blocks of random (geometric) length keep the short-range
dependence of returns, which an i.i.d. shuffle would destroy.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostResult:
    bps_grid: tuple[float, ...]
    sharpe_annual: tuple[float, ...]
    breakeven_bps: float  # cost per unit turnover at which mean return reaches zero


def cost_stress(
    returns: np.ndarray,
    turnover: float,
    periods_per_year: int = 252,
    bps_grid: tuple[float, ...] = (0, 5, 10, 20, 50),
) -> CostResult:
    """Returns are treated as GROSS of costs. Cost per period = turnover * bps / 10,000."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if turnover <= 0:
        raise ValueError("turnover must be > 0")
    out = []
    for bps in bps_grid:
        net = r - turnover * bps / 1e4
        sd = net.std(ddof=1)
        out.append(float(net.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else 0.0)
    mean = float(r.mean())
    breakeven = mean / turnover * 1e4 if mean > 0 else 0.0
    return CostResult(tuple(float(b) for b in bps_grid), tuple(out), float(breakeven))


def stationary_bootstrap_indices(
    t: int, n_paths: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    idx = np.empty((n_paths, t), dtype=np.int64)
    for k, current in enumerate(_draws(t, n_paths, mean_block, rng)):
        idx[:, k] = current
    return idx


def _draws(
    t: int, n_paths: int, mean_block: float, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Share the same random stream between the SPA matrix and online sizing."""
    p_jump = 1.0 / max(mean_block, 1.0)
    current = rng.integers(0, t, n_paths)
    yield current
    for _ in range(1, t):
        jump = rng.random(n_paths) < p_jump
        current = np.where(jump, rng.integers(0, t, n_paths), (current + 1) % t)
        yield current


@dataclass(frozen=True)
class SizingRow:
    leverage: float
    median_max_drawdown: float
    p95_max_drawdown: float
    prob_drawdown_50: float  # P(max drawdown >= 50%)
    prob_ruin: float  # P(wealth hits zero)


def sizing_stress(
    returns: np.ndarray,
    leverages: tuple[float, ...] = (1.0, 2.0, 3.0),
    n_paths: int = 5000,
    seed: int = 7,
) -> list[SizingRow]:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    t = r.size
    rng = np.random.default_rng(seed)
    if not t or not isinstance(n_paths, int) or n_paths < 1:
        raise ValueError("sizing needs finite returns and a positive path count")
    if not leverages or any(not math.isfinite(v) or v <= 0 for v in leverages):
        raise ValueError("leverage levels must be finite and positive")

    # Each column is a path. Keep exactly one period of state, including the
    # initial peak of 1. Zero wealth stays at zero even when the market recovers.
    levels = np.array(leverages, dtype=float)[:, None]
    wealth = np.ones((len(levels), n_paths))
    peak = wealth.copy()
    worst = np.zeros_like(wealth)
    ruined = np.zeros_like(wealth, dtype=bool)
    for current in _draws(t, n_paths, math.sqrt(t), rng):
        growth = 1.0 + levels * r[current]
        ruined |= growth <= 0
        wealth *= np.maximum(growth, 0.0)
        np.maximum(peak, wealth, out=peak)
        np.maximum(worst, 1.0 - wealth / peak, out=worst)
        # Periodically rescale large paths by their own high water mark.
        if peak.max() > 1e100:
            wealth /= peak
            peak.fill(1.0)
    rows = []
    for lev, mdd, lost in zip(leverages, worst, ruined):
        rows.append(
            SizingRow(
                leverage=float(lev),
                median_max_drawdown=float(np.median(mdd)),
                p95_max_drawdown=float(np.quantile(mdd, 0.95)),
                prob_drawdown_50=float(np.mean(mdd >= 0.5)),
                prob_ruin=float(np.mean(lost)),
            )
        )
    return rows
