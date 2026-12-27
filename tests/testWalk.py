import csv
import hashlib
import random
import json
from statistics import fmean

import pandas as pd
import pytest

from bt_audit.walk import main, walk_forward
from examples import ImportPrices, reselection
from examples.reselection import DATA, study


def test_reselection_uses_only_mature_rows_and_charges_a_switch_once():
    # The omitted row favors b. The last block is shorter and must get half the weight.
    x = pd.DataFrame({"a": [0.01, .01, 0, 0, 0, .015], "b": [0, 0, .2, .02, 0, .01]})
    r = walk_forward(x, train=2, gap=1, test=2, switch_bps=5)
    assert [(f["variant"], f["n"]) for f in r["folds"]] == [("a", 2), ("b", 1)]
    assert r["switches"] == 1 and r["selected_bp"] == pytest.approx(95 / 3)
    assert r["frozen_bp"] == pytest.approx(50)
    assert r["hindsight_bp"] == pytest.approx(100)
    assert r["delta_vs_frozen_bp"] == pytest.approx(-55/3)


def test_future_and_embargo_perturbations_cannot_rewrite_choices():
    x = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6, 7, 8], "b": [1, 2, 4, 6, 6, 7, 8, 9]}) / 1000
    picks = lambda p: [f["variant"] for f in walk_forward(p, train=2, gap=1, test=2)["folds"]]
    assert picks(x) == ["a", "b", "b"]
    for i, winner in enumerate(picks(x)):
        y = x.copy()
        y.iloc[2+i*2:] = [0.5, -0.5]
        assert picks(y)[i] == winner


@pytest.mark.parametrize("change", [dict(gap=-1), dict(train=True), dict(train=1),
    dict(test=0), dict(test=3), dict(switch_bps=float("nan")), dict(switch_bps=-1)])
def test_bad_settings(change):
    opts = {"train": 2, "test": 2, **change}
    with pytest.raises(ValueError):
        walk_forward(pd.DataFrame({"a": [0]*5, "b": [0]*5}), **opts)


@pytest.mark.parametrize("csv_text", [
    "date,a,a\n2020-01-01,0,0", "date,a,b\n2020-01-01,0,0,1",
    "date,a,b\n2020-01-01,0,0\n2020-01-01,0,0\n2020-01-03,0,0",
    "date,a,b\n2020-01-01,0,0\n2020-01-02,0,\n2020-01-03,0,0",
    "date,a,b\n2020-01-01,0,0\n2020-01-02,0,inf\n2020-01-03,0,0",
])
def test_cli_rejects_bad_rows(tmp_path, csv_text):
    f = tmp_path / "invalid.csv"
    f.write_text(csv_text)
    with pytest.raises(SystemExit) as e:
        main([str(f), "--train", "2", "--test", "1", "--gap", "0"])
    assert e.value.code == 2


def test_cli_control(tmp_path, capsys):
    f = tmp_path / "series.csv"
    f.write_text("date,x,y\n2020-01-01,0,0\n2020-01-02,0,0\n2020-01-03,0,.1\n")
    main([str(f), "--train", "2", "--test", "1", "--gap", "0", "--json"])
    r = json.loads(capsys.readouterr().out)
    assert r["frozen_variant"] == "x" and r["hindsight_variant"] == "y"


@pytest.mark.parametrize("source", ["historical" if DATA.is_file() else "synthetic"])
def test_study_against_independent_scalar_loop(source, tmp_path, monkeypatch):
    if source == "synthetic":
        rng = random.Random(605)
        rows = [f"{y}-{m:02d}-01,{rng.uniform(90, 125):.8f}\n"
                for y in range(1900, 2026) for m in range(1, 13)]
        data = ("Date,SP500\n" + "".join(rows)).encode()
        path = tmp_path / "Synthetic.csv"
        path.write_bytes(data)
        monkeypatch.setattr(reselection, "DATA", path)
        monkeypatch.setattr(reselection, "DIGEST", hashlib.sha256(data).hexdigest())
    with reselection.DATA.open() as f:
        p = [float(row["SP500"]) for row in csv.DictReader(f)]
    # First held observation is January 1926. Relative to always holding,
    # return is zero when invested and the negative index return otherwise.
    variants = {n: {i: 0 if p[i-2] > fmean(p[i-1-n:i-1]) else 1 - p[i]/p[i-1]
                    for i in range(71, len(p))} for n in range(2, 62)}
    r = study()
    selected = []
    assert len(r["folds"]) == 100 and r["held_observations"] == 1200
    if source == "historical":
        assert r["frozen_variant"] == "ma14" and r["hindsight_variant"] == "ma12"
    for fold, first in zip(r["folds"], range(26*12, len(p), 12), strict=True):
        best = max(variants, key=lambda n: fmean(variants[n][j] for j in range(first-241, first-1)))
        assert f"ma{best}" == fold["variant"]
        selected.extend(variants[best][j] for j in range(first, first+12))
    assert r["selected_bp"] == pytest.approx(fmean(selected)*10000)
    initial = int(r["folds"][0]["variant"][2:])
    assert r["frozen_bp"] == pytest.approx(fmean(variants[initial][i] for i in range(312,len(p)))*10000)
    if source == "historical":
        assert round(r["delta_vs_frozen_bp"], 3) == -1.756


def test_published_ledger_and_plot_reconcile_without_raw_input():
    import xml.etree.ElementTree as et
    from examples.reselection import chart
    with DATA.with_name("Selections.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 100
    folds = []
    for i, row in enumerate(rows):
        year = 1926 + i
        assert (row["train_start"], row["train_end"]) == (f"{year-21}-12-01", f"{year-1}-11-01")
        assert (row["test_start"], row["test_end"], row["n"]) == (f"{year}-01-01", f"{year}-12-01", "12")
        assert row["variant"] in {f"ma{x}" for x in range(2, 62)}
        assert row["changed"] == str(i > 0 and row["variant"] != rows[i-1]["variant"])
        folds.append({k: float(row[k]) for k in ("selected_bp", "frozen_bp")})
    assert rows[0]["variant"] == "ma14"
    assert sum(row["changed"] == "True" for row in rows) == 34
    active = fmean(x["selected_bp"] for x in folds)
    frozen = fmean(x["frozen_bp"] for x in folds)
    assert [round(x, 3) for x in (active, frozen, active-frozen)] == [-10.663, -8.907, -1.756]
    svg = DATA.with_name("Reselection.svg").read_text(encoding="utf-8")
    assert chart({"folds": folds}) == svg
    assert et.fromstring(svg).tag.endswith("svg")
    if DATA.is_file():
        r = study()
        for row, fold in zip(rows, r["folds"], strict=True):
            for key, original in fold.items():
                if isinstance(original, float):
                    assert float(row[key]) == pytest.approx(original, abs=1e-7)
                else:
                    assert row[key] == str(original)
        assert chart(r) == svg


def test_import_is_explicit_pinned_and_no_overwrite(tmp_path, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("unexpected download")
    monkeypatch.setattr(ImportPrices, "urlopen", forbid)
    target = tmp_path / "Output.csv"
    monkeypatch.setattr(ImportPrices, "OUTPUT", target)
    with pytest.raises(SystemExit):
        ImportPrices.main([])
    assert ImportPrices.EXTRACT_HASH == reselection.DIGEST
    source = tmp_path / "Input.csv"
    source.write_bytes(b"bad")
    with pytest.raises(SystemExit):
        ImportPrices.main(["--source", str(source)])
    assert not target.exists()
    target.write_bytes(b"preserve")
    with pytest.raises(SystemExit):
        ImportPrices.main(["--fetch"])
    assert target.read_bytes() == b"preserve"


def test_import_preserves_numeric_strings_and_validates_output(tmp_path, monkeypatch):
    monthly = [f"{y}-{m:02d}-01,1.23000" for y in range(1900,2026) for m in range(1,13)]
    extract = ("Date,SP500\n"+"\n".join(monthly)+"\n").encode()
    blob = ("Date,SP500,extra\r\n"+"\r\n".join(r+",0" for r in monthly)+"\r\n2026-01-01,3,0\r\n").encode()
    monkeypatch.setattr(ImportPrices,"SOURCE_HASH",hashlib.sha256(blob).hexdigest())
    with pytest.raises(ValueError,match="extract"):
        ImportPrices.extract(blob)
    monkeypatch.setattr(ImportPrices,"EXTRACT_HASH",hashlib.sha256(extract).hexdigest())
    source = tmp_path / "source.csv"
    source.write_bytes(blob)
    target = tmp_path / "output.csv"
    monkeypatch.setattr(ImportPrices,"OUTPUT",target)
    ImportPrices.main(["--source",str(source)])
    assert target.read_bytes() == extract
