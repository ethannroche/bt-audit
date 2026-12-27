"""Replay a historical variant choice. All periods are equally weighted observations."""

from __future__ import annotations

import argparse
import csv
import json
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd


def walk_forward(
    panel: pd.DataFrame, *, train: int, test: int, gap: int = 1, switch_bps: float = 0
) -> dict:
    """Select by highest trailing mean. Freeze the initial choice as the paired baseline.

    Input must be a complete panel of same-period decimal returns on the same basis.
    One optional *extra* fee is charged on the first test row after changing variants.
    All result means and differences are arithmetic basis points per observation.
    """
    if any(type(n) is not int for n in (train, test, gap)) or train < 2 or test < 1 or gap < 0:
        raise ValueError("train >= 2, test >= 1 and gap >= 0 must be whole observation counts")
    if (isinstance(switch_bps, bool) or not isinstance(switch_bps, (int, float))
            or not np.isfinite(switch_bps) or not 0 <= switch_bps <= 10000):
        raise ValueError("switch_bps must be between 0 and 10000")
    if not isinstance(panel, pd.DataFrame) or panel.shape[1] < 2:
        raise ValueError("at least two variant columns required")
    if not panel.columns.is_unique or any(not isinstance(c, str) or not c.strip() or c != c.strip()
                                          for c in panel.columns):
        raise ValueError("variant names must be unique nonempty strings without surrounding spaces")
    if not panel.index.is_unique or not panel.index.is_monotonic_increasing or panel.index.hasnans:
        raise ValueError("expected unique ascending observation labels")
    if any(not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t)
           or pd.api.types.is_complex_dtype(t) for t in panel.dtypes):
        raise ValueError("all columns must be real-valued decimal returns")
    x = panel.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(x).all():
        raise ValueError("each variant must have complete finite observations")
    start = train + gap
    if len(x) - start < test:
        raise ValueError("one complete test block required after training and gap")
    labels = panel.index.astype(str).tolist()
    names = panel.columns.tolist()
    folds, selected, switches = [], [], 0
    fixed = previous = None
    with np.errstate(over="raise", invalid="raise"):
        for first in range(start, len(x), test):
            stop = min(first + test, len(x))
            until = first - gap
            # Ties go to the first input column. The entire next block is unseen.
            past = x[until - train:until].mean(axis=0)
            # Recheck near ties with compensated summation. Different addition
            # orders can otherwise choose different rules on equal totals.
            tied = np.flatnonzero(np.isclose(past, past.max(), rtol=1e-12, atol=1e-15))
            pick = int(max(tied, key=lambda k: fsum(x[until-train:until, k])))
            if fixed is None:
                fixed = pick
            changed = previous is not None and previous != pick
            switches += int(changed)
            actual = x[first:stop, pick].copy() * 1e4
            if changed:
                actual[0] -= switch_bps
            selected.extend(actual)
            folds.append(dict(train_start=labels[until-train], train_end=labels[until-1],
                              test_start=labels[first], test_end=labels[stop-1], n=stop-first,
                              variant=names[pick], changed=changed,
                              train_mean_bp=float(past[pick] * 1e4),
                              selected_bp=float(actual.mean()),
                              frozen_bp=float(x[first:stop, fixed].mean() * 1e4)))
            previous = pick
        # Hindsight is a deliberately infeasible diagnostic, computed only after replay.
        means = x[start:].mean(axis=0) * 1e4
        hindsight = int(means.argmax())
        observed = float(np.mean(selected))
        frozen = float(means[fixed])
        result = dict(
            train=train, test=test, gap=gap, switch_bps=switch_bps, variants=len(names),
            held_observations=len(selected), switches=switches, frozen_variant=names[fixed],
            hindsight_variant=names[hindsight], selected_bp=observed, frozen_bp=frozen,
            hindsight_bp=float(means[hindsight]), delta_vs_frozen_bp=observed-frozen,
            folds=folds,
        )
    return result


def summary(report: dict) -> str:
    r = report
    return "\n".join([
        f"{r['variants']} variants | {len(r['folds'])} folds | {r['held_observations']} test observations",
        f"Train {r['train']} | gap {r['gap']} | test {r['test']} | "
        f"{r['switches']} switches at {r['switch_bps']:g} bp each",
        "Mean bp per observation over the same test dates",
        f"  Reselect          {r['selected_bp']:+.3f}",
        f"  Freeze            {r['frozen_bp']:+.3f}  ({r['frozen_variant']})",
        f"  Difference        {r['delta_vs_frozen_bp']:+.3f}",
        f"  Hindsight only    {r['hindsight_bp']:+.3f}  ({r['hindsight_variant']})",
        "Historical sensitivity only. Reselection uses trailing means. Inputs may still contain bias.",
    ])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bt-walk", description="Audit repeated selection against a frozen choice.")
    ap.add_argument("panel", type=Path, help="date,variant1,variant2,... with complete decimal returns")
    ap.add_argument("--train", required=True, type=int)
    ap.add_argument("--gap", type=int, default=1)
    ap.add_argument("--test", required=True, type=int)
    ap.add_argument("--switch-bps", type=float, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        with args.panel.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f, strict=True)
            header = next(reader, [])
            if not header or len(header) != len(set(header)) or header[0] != "date":
                raise ValueError("first column must be date with unique column names")
            rows = list(reader)
            if any(len(row) != len(header) for row in rows):
                raise ValueError("incomplete or extra columns")
        frame = pd.DataFrame(rows, columns=header)
        frame.index = pd.to_datetime(frame.pop("date"), format="%Y-%m-%d", utc=True)
        report = walk_forward(frame.apply(pd.to_numeric, errors="raise"), train=args.train,
                              test=args.test, gap=args.gap, switch_bps=args.switch_bps)
    except (ValueError, FloatingPointError, OSError, csv.Error, OverflowError) as e:
        ap.error(str(e))
    print(json.dumps(report, indent=2, allow_nan=False) if args.json else summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
