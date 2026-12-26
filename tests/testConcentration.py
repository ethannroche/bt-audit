"""Check the audit's counterfactual with a separate, deliberately simple reference."""

import csv
import json
import math
from statistics import mean, stdev

import numpy as np
import pytest

from bt_audit.cli import main
from bt_audit.concentration import concentration
from bt_audit.report import run_audit, to_dict, to_markdown


def reference(values, window, annual):
    rows = []
    for start in range(len(values) - window + 1):
        stop = start + window
        remaining = values[:start] + [0] * window + values[stop:]
        average = mean(remaining)
        sd = stdev(remaining)
        rows.append((sum(values[start:stop]), start + 1, stop, average,
                     average / sd * math.sqrt(annual) if sd else None))
    return max(rows, key=lambda row: row[0]), min(rows, key=lambda row: row[0])


@pytest.mark.parametrize("window", [1, 3, 8, 24])
def test_matches_independent_slice_reference(window):
    values = np.random.default_rng(31).integers(-63, 64, size=25).astype(float) / 1024
    report = concentration(values, 52, window)
    for scenario, expected in zip(
        ("strongest_neutralized", "weakest_neutralized"), reference(values.tolist(), window, 52), strict=True
    ):
        row = report[scenario]
        assert row["window_return_sum"] == expected[0]
        assert (row["start_period"], row["end_period"]) == expected[1:3]
        assert row["mean_per_period"] == pytest.approx(expected[3])
        assert row["annualized_ratio"] == pytest.approx(expected[4])


def test_returns_remain_on_the_same_sample_and_grade():
    values = np.array([-.002, -.001, .000, .002] * 30)
    values[50:55] = [.009, .012, .015, .011, .013]
    base = run_audit(values, active=True)
    with_scenario = run_audit(values, active=True, concentration_window=5)
    s = to_dict(with_scenario)["scenarios"]["concentration"]
    assert with_scenario.grade == base.grade
    assert with_scenario.checks == base.checks
    assert to_dict(base)["scenarios"].get("concentration") is None
    assert s["periods"] == len(values)
    assert s["weakest_neutralized"]["start_period"] == 1
    assert s["metric"] == "information ratio"
    assert s["positive_mean_depends_on_strongest_window"]
    assert s["strongest_neutralized"]["mean_per_period"] < 0 < s["original"]["mean_per_period"]
    assert "The reported positive mean becomes nonpositive" in to_markdown(with_scenario)

    spread = np.array([-.002, -.001, .000, .002] * 30)
    spread += (values.sum() - spread.sum()) / len(spread)
    spread_scenario = concentration(spread, 252, 5, active=True)
    assert spread_scenario["original"]["mean_per_period"] == pytest.approx(s["original"]["mean_per_period"])
    assert spread_scenario["strongest_neutralized"]["mean_per_period"] > 0
    assert not spread_scenario["positive_mean_depends_on_strongest_window"]


def test_tied_windows_choose_earliest_and_neutralizing_all_nonzero_is_undefined():
    scenario = concentration(np.array([0, 0.125, 0, 0, 0]), 12, 2)
    assert scenario["strongest_neutralized"]["start_period"] == 1
    assert scenario["weakest_neutralized"]["start_period"] == 3
    assert scenario["strongest_neutralized"]["annualized_ratio"] is None
    assert scenario["positive_mean_depends_on_strongest_window"]


@pytest.mark.parametrize(
    "returns, window, annual, dates",
    [
        ([1, 0, 0], 0, 12, None),
        ([1, 0, 0], 3, 12, None),
        ([1, 0, 0], True, 12, None),
        ([0.1, np.nan, 0.2], 1, 12, None),
        ([0.1, np.inf, 0.2], 1, 12, None),
        ([0.1, -1.1, 0.2], 1, 12, None),
        ([0.1, 0, 0.2], 1, -1, None),
        ([0.1, 0, 0.2], 1, 12, ["first"]),
    ],
)
def test_reject_invalid_concentration_inputs(returns, window, annual, dates):
    with pytest.raises(ValueError):
        concentration(returns, annual, window, dates=dates)


def test_active_allows_large_benchmark_shortfall():
    result = concentration([0.07, -1.5, 0.03], 12, 1, active=True)
    assert result["weakest_neutralized"]["mean_per_period"] == pytest.approx(0.1 / 3)
    assert not result["positive_mean_depends_on_strongest_window"]


def test_cli_exposes_dated_windows_in_json_and_markdown(tmp_path, capsys):
    path = tmp_path / "Returns.csv"
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows([["date", "returns"], ["2025-01-01", -.01], ["2025-01-02", .15],
                                     ["2025-01-03", .10], ["2025-01-04", -.04], ["2025-01-05", -.02]])
    markdown = tmp_path / "Review.md"
    code = main([str(path), "--concentration-window", "2", "--json", "-o", str(markdown), "--paths", "19"])
    result = json.loads(capsys.readouterr().out)
    assert code == {"PASS": 0, "WARN": 1, "FAIL": 2}[result["grade"]]
    scenario = result["scenarios"]["concentration"]
    strongest = scenario["strongest_neutralized"]
    assert strongest["start_date"].startswith("2025-01-02")
    assert strongest["end_date"].startswith("2025-01-03")
    assert strongest["mean_per_period"] == pytest.approx(-.014)
    assert scenario["metric"] == "Sharpe"
    assert "Strongest window neutralized" in markdown.read_text()

    with pytest.raises(SystemExit, match="2"):
        main([str(path), "--concentration-window", "5"])
    assert "shorter than the return series" in capsys.readouterr().err
