"""Explicitly prepare the pinned monthly price input. No network by default."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://raw.githubusercontent.com/datasets/s-and-p-500/13557f803ee9220b88e3790cfd43ab48ac36cf0c/data/data.csv"
SOURCE_HASH = "fbc16004c823bea62372940ca733ead0a84a1f24d8a55862ef059f63551ecf1d"
EXTRACT_HASH = "d89a67c75f672857867b9bc56cf13cb818bf41baa7e8d5ca6725b65dbc3c8557"
OUTPUT = Path(__file__).with_name("Shiller price.csv")


def extract(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASH:
        raise ValueError("The source does not match the pinned SHA-256")
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    selected = [(r["Date"], r["SP500"]) for r in rows if "1900" <= r["Date"] < "2026"]
    dates = [f"{y}-{m:02d}-01" for y in range(1900, 2026) for m in range(1, 13)]
    if [dt for dt, _ in selected] != dates:
        raise ValueError("Expected 1,512 consecutive monthly observations")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["Date", "SP500"])
    writer.writerows(selected)
    data = out.getvalue().encode("utf-8")
    if hashlib.sha256(data).hexdigest() != EXTRACT_HASH:
        raise ValueError("Unexpected extract SHA-256")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch", action="store_true", help="download the pinned public CSV")
    mode.add_argument("--source", type=Path, help="read the same CSV from disk offline")
    args = parser.parse_args(argv)
    try:
        if OUTPUT.exists() or OUTPUT.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
        if args.fetch:
            with urlopen(SOURCE, timeout=30) as response:
                raw = response.read(1_000_000)
        else:
            raw = args.source.read_bytes()
        data = extract(raw)
        with OUTPUT.open("xb") as f:
            f.write(data)
        print(f"Verified 1,512 monthly prices in {OUTPUT.name}  SHA-256 {EXTRACT_HASH}")
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
