"""Fixed international transfer test. Provide the three local French ZIP files."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bt_audit.exposure import audit_exposure

FILES = {
    "Europe": "a8615ddb136af22e47608f1f01249cc369878b2d6f3556427fa63e05d6ca782f",
    "Japan": "b1e51fe866d4bd8ef0627247299ee13926ed7a6025f08c5570a7cba7d5bcafc7",
    "Asia_Pacific_ex_Japan": "82ca45aa38a741300d34ef4692e774c0f52f9623979219b6ee65b6a0f72d143a",
}


def load(path, expected, allow_revision):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not allow_revision and digest != expected:
        raise ValueError(
            f"Changed archive {path.name}. Use --allow-revision for a separate run."
        )
    with ZipFile(path) as z:
        (member,) = [i for i in z.namelist() if i.lower().endswith(".csv")]
        lines = z.read(member).decode("latin1").splitlines()
    allrows = [[v.strip() for v in r] for r in csv.reader(lines)]
    if ["", "Mkt-RF", "SMB", "HML", "RF"] not in allrows:
        raise ValueError("Unexpected columns")
    observations = [
        r
        for r in allrows
        if r and len(r[0]) == 6 and r[0].isdigit() and "199007" <= r[0] <= "202512"
    ]
    idx = pd.period_range("1990-07", "2025-12", freq="M")
    if [r[0] for r in observations] != list(idx.strftime("%Y%m")):
        raise ValueError("Missing or misordered returns")
    vals = np.array([(float(r[1]), float(r[4])) for r in observations])
    if (
        not np.isfinite(vals).all()
        or (vals <= -99).any()
        or (vals.sum(axis=1) <= -100).any()
    ):
        raise ValueError("Invalid or missing return")
    return pd.DataFrame(vals / 100, index=idx, columns=["excess", "cash"]), digest


def evaluate(data):
    # t-2 is the last level usable for month t. January choices skip December.
    level = (1 + data.excess + data.cash).cumprod().shift(2)
    test_start = data.index.get_loc("2017-01")
    idx = data.index[test_start - 241 :]
    if len(idx) != 349 or idx[0] != pd.Period("1996-12", freq="M"):
        raise ValueError("Require 240 training months plus a gap and 108 test months")
    ma = pd.DataFrame(
        {f"ma{k}": level.rolling(k).mean() for k in range(2, 62)}, index=data.index
    ).loc[idx]
    if ma.isna().any().any() or level.loc[idx].isna().any():
        raise ValueError("Insufficient history")
    pos = ma.lt(level.loc[idx], axis=0).astype(int)
    return audit_exposure(
        data.excess.loc[idx], pos, train=240, test=12, gap=1, fee_bps=10
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--allow-revision", action="store_true")
    args = ap.parse_args()
    results = {}
    for region, expected in FILES.items():
        data, digest = load(
            args.folder / (region + ".zip"), expected, args.allow_revision
        )
        results[region] = dict(
            sha256=digest, reference=(digest == expected), **evaluate(data)
        )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
