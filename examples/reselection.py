"""Offline reproduction of the 60-rule selection experiment. See Reselection.md."""

import argparse
import csv
import hashlib
from pathlib import Path

import pandas as pd

from bt_audit.walk import summary, walk_forward

DATA = Path(__file__).with_name("Shiller price.csv")
DIGEST = "d89a67c75f672857867b9bc56cf13cb818bf41baa7e8d5ca6725b65dbc3c8557"


def panel():
    if not DATA.is_file():
        raise FileNotFoundError("Run python examples/ImportPrices.py --fetch or --source PATH first")
    if hashlib.sha256(DATA.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != DIGEST:
        raise ValueError("Price snapshot differs from the documented input")
    price = pd.read_csv(DATA, index_col="Date", parse_dates=["Date"])["SP500"]
    if not price.index.equals(pd.date_range("1900-01-01", "2025-12-01", freq="MS")) or not (price > 0).all():
        raise ValueError("Incomplete monthly price history")
    returns = price.pct_change(fill_method=None)
    # The month t return runs from average price t-1 to average price t. Allow only
    # monthly signals known through t-2, before the start of the entry month.
    active = {}
    for n in range(2, 62):
        avg = price.rolling(n).mean()
        held = (price > avg).astype(float).where(avg.notna()).shift(2)
        active[f"ma{n}"] = (held - 1) * returns
    return pd.DataFrame(active).loc["1905-12-01":]


def study():
    return walk_forward(panel(), train=240, test=12, gap=1)


def chart(r):
    """Mean monthly difference for ten equal, non-overlapping ten-year blocks."""
    out = ["""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 344" role="img">
<title>Annual reselection minus frozen 14-month rule</title>
<desc>Mean monthly difference in basis points by ten-year period. Both sides of zero occur.</desc>
<rect width="760" height="344" rx="14" fill="#102135"/>
<g font-family="system-ui, sans-serif" fill="#edf5ff">
<text x="28" y="38" font-size="22" font-weight="600">What did changing the rule add?</text>
<text x="28" y="64" font-size="15" fill="#bad0e6">Annual reselection minus the frozen rule, in basis points per month</text>
<path d="M 28 186 H 732" stroke="#869cba"/>"""]
    folds = r["folds"]
    changes = [sum(f["selected_bp"] - f["frozen_bp"] for f in folds[i:i+10])/10
               for i in range(0, 100, 10)]
    scale = 80/max(abs(n) for n in changes)
    for i, delta in enumerate(changes):
        x, y = 65+i*70, 186-delta*scale
        color = "#63dbc7" if delta >= 0 else "#ffad7e"
        label = y - 9 if delta >= 0 else y + 17
        first = 1926+i*10
        out.append(f'<rect x="{x-19}" y="{min(186,y):.2f}" width="38" height="{abs(delta)*scale:.2f}" fill="{color}"/>')
        out.append(f'<text x="{x}" y="{label:.2f}" font-size="14" text-anchor="middle" fill="{color}">{delta:+.2f}</text>')
        out.append(f'<text x="{x}" y="314" font-size="12" text-anchor="middle">{first}–{(first+9)%100:02d}</text>')
    return "\n".join(out + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="new CSV of monthly active variant returns")
    parser.add_argument("--ledger", type=Path, help="new CSV of the 100 selections")
    parser.add_argument("--chart", type=Path, help="new SVG of the ten-year differences")
    args = parser.parse_args()
    if args.export:
        panel().to_csv(args.export, index_label="date", mode="x")
    r = study()
    if args.ledger:
        with args.ledger.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(r["folds"][0]), lineterminator="\n")
            writer.writeheader()
            for fold in r["folds"]:
                writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in fold.items()})
    if args.chart:
        with args.chart.open("x", encoding="utf-8") as f:
            f.write(chart(r))
    print("US price series | January 1926 to December 2025 | active vs holding the price index")
    print(summary(r))
    print("Price-only comparison. Cash earns zero. Excludes dividends, fees, taxes and slippage.")
