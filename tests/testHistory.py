"""Check chronology and statistics independently of the production aggregations."""

import json

import numpy as np
import pytest

from bt_audit.cli import main
from bt_audit.history import history
from bt_audit.report import run_audit, to_dict, to_markdown
from bt_audit.stress import sizing_stress, stationary_bootstrap_indices


def test_rolling_matches_slices_and_does_not_read_future():
    r = np.random.default_rng(89).normal(0, 0.01, 100)
    h = history(r, 12, 7)
    expected = [
        np.sqrt(12) * v.mean() / v.std(ddof=1) for v in np.lib.stride_tricks.sliding_window_view(r, 7)
    ]
    np.testing.assert_allclose([p["ratio"] for p in h["points"]], expected)
    assert history(r[:40], 12, 7)["points"] == h["points"][:34]
    assert h["worst"]["ratio"] == min(p["ratio"] for p in h["points"])


def test_drawdown_includes_start_recovery_and_open_episode():
    h = history(np.array([-0.2, 0.25, 0.1, -0.1, -0.1, 0.05]), 12, 2)
    first, second = h["drawdowns"]
    assert first == dict(peak="initial", trough=1, recovery=2, depth=pytest.approx(0.2), periods=2)
    assert second == dict(peak=3, trough=5, recovery=None, depth=pytest.approx(0.19), periods=3)
    assert h["undefined"] == 1
    assert h["points"][3]["ratio"] is None


def test_ruin_is_permanent():
    d = history(np.array([0.1, -1, 2, 3]), 12, 3)["drawdowns"][0]
    assert d["depth"] == 1 and d["recovery"] is None


def test_active_and_missing_observations():
    a = run_audit(np.array([0.3, 0.1, -0.1]), active=True, window=2)
    assert a.timeline["drawdowns"] is None
    assert "information ratio" in to_markdown(a)
    with pytest.raises(ValueError, match="finite"):
        history(np.array([0.3, np.nan, 0.1]), 252, 2)


@pytest.mark.parametrize("seed", [7, 0, 441])
def test_sizing_matches_full_path_reference(seed):
    r = np.random.default_rng(seed).normal(0, 0.09, 123)
    r[10] = -0.55
    t, n = len(r), 203
    i = stationary_bootstrap_indices(t, n, np.sqrt(t), np.random.default_rng(seed))
    for row in sizing_stress(r, (2, 1, 0.2), n_paths=n, seed=seed):
        g = (1 + r[i] * row.leverage).clip(min=0)
        v = np.column_stack([np.ones(n), g.cumprod(axis=1)])
        mdd = (1 - v / np.maximum.accumulate(v, axis=1)).max(axis=1)
        assert row.median_max_drawdown == np.median(mdd)
        assert row.p95_max_drawdown == np.quantile(mdd, 0.95)
        assert row.prob_drawdown_50 == np.mean(mdd >= 0.5)
        assert row.prob_ruin == np.mean(v[:, -1] == 0)


def test_risk_limit_can_veto_and_is_inclusive():
    r = np.array([0.02, 0.03, 0.04, 0.01] * 30 + [-0.1, 0.2])
    for limit, grade in [(0.10, "PASS"), (0.09, "FAIL")]:
        a = run_audit(r, window=8, max_drawdown=limit, paths=250)
        assert a.grade == grade and a.checks[-1].verdict == grade
        assert to_dict(a)["timeline"]["max_drawdown_limit"] == limit


def test_scenarios_go_end_to_end(tmp_path, capsys):
    p = tmp_path / "r.csv"
    p.write_text("date,return\n20200101,0.1\n20200102,-0.2\n20200103,0.25\n20200104,0.05\n")
    md = tmp_path / "report.md"
    assert (
        main(
            [
                str(p),
                "--window",
                "2",
                "--max-drawdown",
                ".18",
                "--paths",
                "57",
                "--seed",
                "19",
                "--leverages",
                "2,1",
                "--turnover",
                ".2",
                "--cost-bps",
                "0,6",
                "--json",
                "-o",
                str(md),
            ]
        )
        == 2
    )
    rep = json.loads(capsys.readouterr().out)
    assert rep["timeline"]["drawdowns"][0]["trough"].startswith("2020-01-02")
    assert rep["scenarios"]["sizing"]["paths"] == 57
    assert rep["scenarios"]["sizing"]["seed"] == 19
    assert rep["scenarios"]["cost"]["bps_grid"] == [0, 6]
    assert "20.00%" in md.read_text() and rep["spa"] is None


@pytest.mark.parametrize(
    "args",
    [
        ["--window", "5"],
        ["--max-drawdown", ".2"],
        ["--window", "2", "--active", "--max-drawdown", ".3"],
        ["--paths", "0"],
        ["--leverages", "2,3"],
        ["--seed", "-1"],
        ["--turnover", "nan"],
        ["--cost-bps", "0,2"],
        ["--turnover", ".1", "--cost-bps", "1,inf"],
        ["--periods-per-year", "0"],
    ],
)
def test_reject_invalid_inputs(tmp_path, args):
    p = tmp_path / "r.csv"
    p.write_text("r\n.1\n.2\n.3\n.4\n")
    with pytest.raises(SystemExit, match="2"):
        main([str(p), *args])


@pytest.mark.parametrize("values", ["1,2,2", "1,3,2", "1,2,4"])
def test_misaligned_or_duplicate_trials_fail(tmp_path, values):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("date,r\n1,.2\n2,.1\n3,.3\n")
    b.write_text("date,t\n" + "".join(f"{i},.2\n" for i in values.split(",")))
    with pytest.raises(SystemExit, match="2"):
        main([str(a), "--trials", str(b)])
