"""bt-audit command line.

bt-audit returns.csv [--column NAME] [--equity] [--trials trials.csv | --n-trials N]
         [--turnover X] [--periods-per-year 252] [--repo PATH] [-o report.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .lookahead import scan
from .report import run_audit, to_dict, to_markdown


def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    num = df.apply(pd.to_numeric, errors="coerce")
    return num.loc[:, num.notna().mean() > 0.9]


def load(path: str, equity: bool) -> pd.DataFrame:
    source = pd.read_csv(path)
    date_column = next((c for c in source if c.lower().strip() in {"date", "timestamp", "datetime"}), None)
    if date_column is not None:
        values = source.pop(date_column)
        if pd.api.types.is_numeric_dtype(values) and not values.astype(str).str.fullmatch(r"\d{8}").all():
            stamps = values
        else:
            stamps = pd.to_datetime(values.astype(str), utc=True, errors="coerce")
        if stamps.isna().any() or not stamps.is_monotonic_increasing or not stamps.is_unique:
            raise ValueError(f"{path}: dates must be valid, unique and ascending")
        source.index = pd.Index(stamps, name="date")
    df = _numeric(source)
    if df.empty:
        raise ValueError(f"{path}: no numeric columns found")
    if equity:
        if (df < 0).any().any():
            raise ValueError(f"{path}: equity must be nonnegative")
        df = df.pct_change(fill_method=None).iloc[1:]
    if np.isinf(df.to_numpy(dtype=float)).any():
        raise ValueError(f"{path}: infinite return or zero equity denominator")
    return df


def _grid(value: str) -> tuple[float, ...]:
    try:
        levels = tuple(float(x) for x in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if len(set(levels)) != len(levels):
        raise argparse.ArgumentTypeError("duplicate scenario levels")
    return levels


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bt-audit", description="Grade a backtest before trusting it.")
    ap.add_argument("returns", help="CSV of per-period returns (or an equity curve with --equity)")
    ap.add_argument("--column", help="strategy column (default: first numeric column)")
    ap.add_argument(
        "--equity", action="store_true", help="input columns are equity/price levels, not returns"
    )
    ap.add_argument("--trials", help="CSV of every variant's returns (T x N); enables PBO")
    ap.add_argument("--n-trials", type=int, help="number of variants tried, if no trials CSV")
    ap.add_argument("--turnover", type=float, help="average fraction of the book traded per period")
    ap.add_argument("--periods-per-year", type=int, default=252)
    ap.add_argument(
        "--active", action="store_true", help="returns are active (strategy minus benchmark); skips sizing"
    )
    ap.add_argument("--window", type=int, help="rolling risk window in observed periods")
    ap.add_argument(
        "--concentration-window", type=int,
        help="measure sensitivity to zeroing the strongest and weakest windows of this many periods",
    )
    ap.add_argument(
        "--max-drawdown",
        type=float,
        help="fail if full historical drawdown exceeds this fraction (requires --window)",
    )
    ap.add_argument(
        "--cost-bps", type=_grid, help="cost scenarios in bps, e.g. 0,2,8 (requires --turnover)"
    )
    ap.add_argument("--leverages", type=_grid, help="sizing levels including 1x, e.g. 0.5,1,2")
    ap.add_argument("--paths", type=int, help="bootstrap paths for sizing (default 5000)")
    ap.add_argument("--seed", type=int, help="sizing seed (default 7), independent of SPA")
    ap.add_argument("--repo", help="source tree to scan for lookahead patterns")
    ap.add_argument("-o", "--output", help="write the markdown report here")
    ap.add_argument("--json", action="store_true", help="print the report as JSON instead of markdown")
    a = ap.parse_args(argv)

    if a.active and any(v is not None for v in (a.leverages, a.paths, a.seed, a.max_drawdown)):
        ap.error("active returns do not support sizing or drawdown controls")
    if a.cost_bps is not None and a.turnover is None:
        ap.error("--cost-bps needs --turnover")
    if a.trials and a.n_trials is not None:
        ap.error("choose --trials or --n-trials")
    if a.output and any(
        Path(a.output).resolve() == Path(path).resolve() for path in (a.returns, a.trials) if path
    ):
        ap.error("output must not overwrite an input CSV")
    try:
        df = load(a.returns, a.equity)
        col = a.column or df.columns[0]
        if col not in df.columns:
            ap.error(f"column {col!r} not found; numeric columns: {list(df.columns)}")
        returns = df[col].to_numpy(dtype=float)
        trials = None
        if a.trials:
            variants = load(a.trials, a.equity)
            if not df.index.equals(variants.index) or df.index.name != variants.index.name:
                ap.error("trial rows and dates must match the strategy CSV exactly")
            trials = variants.to_numpy(dtype=float)
        elif df.shape[1] > 1:
            trials = df.to_numpy(dtype=float)
        if trials is not None and a.n_trials is not None and a.n_trials < trials.shape[1]:
            ap.error("--n-trials cannot be less than the supplied variant count")

        dates = df.index.astype(str).tolist() if df.index.name == "date" else None
        findings = scan(Path(a.repo)) if a.repo else None
        options = {
            k: v
            for k, v in vars(a).items()
            if k in {"cost_bps", "leverages", "paths", "seed"} and v is not None
        }
        audit = run_audit(
            returns,
            trials,
            a.n_trials,
            a.turnover,
            a.periods_per_year,
            findings,
            a.active,
            window=a.window,
            dates=dates,
            max_drawdown=a.max_drawdown,
            concentration_window=a.concentration_window,
            **options,
        )
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    md = to_markdown(audit, title=f"Backtest audit: {Path(a.returns).name} [{col}]")
    if a.output:
        Path(a.output).write_text(md)
    sys.stdout.write(json.dumps(to_dict(audit), indent=2) + "\n" if a.json else md)
    return {"PASS": 0, "WARN": 1, "FAIL": 2}[audit.grade]


if __name__ == "__main__":
    raise SystemExit(main())
