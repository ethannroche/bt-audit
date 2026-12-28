import numpy as np
import pandas as pd

from bt_audit.cli import main


def _csv(tmp_path, arr, name):
    df = pd.DataFrame(arr, columns=[f"v{i}" for i in range(arr.shape[1])])
    df.insert(0, "date", pd.date_range("2020-01-01", periods=len(df), freq="B").astype(str))
    p = tmp_path / name
    df.to_csv(p, index=False)
    return p


def test_cherry_picked_noise_fails(tmp_path, capsys):
    x = np.random.default_rng(0).normal(0, 0.01, (1000, 40))
    best = int((x.mean(0) / x.std(0)).argmax())
    p = _csv(tmp_path, x, "trials.csv")
    code = main([str(p), "--column", f"v{best}", "--turnover", "0.5"])
    out = capsys.readouterr().out
    assert code == 2
    assert "Overall: FAIL" in out
    assert "Overfitting (PBO, CSCV) | FAIL" in out or "Selection bias (Deflated Sharpe) | FAIL" in out


def test_real_edge_with_low_costs_passes_stat_checks(tmp_path, capsys):
    rng = np.random.default_rng(1)
    # 6,000 periods keeps every check comfortably clear of its threshold for this seed
    x = rng.normal(0, 0.01, (6000, 10))
    x[:, 0] += 0.0012
    p = _csv(tmp_path, x, "trials.csv")
    main([str(p), "--column", "v0", "--turnover", "0.05"])
    out = capsys.readouterr().out
    assert "Sharpe significance (PSR) | PASS" in out
    assert "Selection bias (Deflated Sharpe) | PASS" in out
    assert "Overfitting (PBO, CSCV) | PASS" in out
    assert "Costs | PASS" in out


def test_equity_curve_input(tmp_path, capsys):
    rng = np.random.default_rng(2)
    eq = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 800))
    p = _csv(tmp_path, eq[:, None], "equity.csv")
    main([str(p), "--equity"])
    assert "Headline Sharpe" in capsys.readouterr().out


def test_json_output(tmp_path, capsys):
    import json

    x = np.random.default_rng(3).normal(0.0005, 0.01, (600, 3))
    p = _csv(tmp_path, x, "t.csv")
    main([str(p), "--json"])
    d = json.loads(capsys.readouterr().out)
    assert d["grade"] in {"PASS", "WARN", "FAIL"}
    assert {c["name"] for c in d["checks"]} >= {"Sharpe significance (PSR)", "Overfitting (PBO, CSCV)"}


def _panel(tmp_path,rows,name="returns.csv"):
    path = tmp_path / name
    path.write_text("date,r\n"+rows)
    return str(path)


def test_numeric_dates_are_not_strategies(tmp_path):
    from bt_audit.cli import load
    panel = load(_panel(tmp_path, "20231231,100\n20240131,105\n"),True)
    assert list(panel)==["r"]
    assert panel.index[0].year==2024
    np.testing.assert_allclose(panel["r"],[.05])


def test_missing_duplicate_or_reversed_dates_stop_before_grading(tmp_path):
    import pytest
    from bt_audit.cli import load
    for d in ("202401","202312","202413","","invalid"):
        with pytest.raises(SystemExit):
            load(_panel(tmp_path,f"202401,.1\n{d},.2\n"),False)


def test_reject_gaps_and_unsafe_levels(tmp_path):
    import pytest
    from bt_audit.cli import load
    for value in ("", "nan","inf","-1","0","bad"):
        with pytest.raises(SystemExit):
            load(_panel(tmp_path,f"202401,100\n202402,{value}\n202403,110\n"),True)


def test_do_not_compare_shifted_trials_or_omit_opening_level(tmp_path):
    import pytest
    mainpath=_panel(tmp_path,"202401,101\n202402,107\n202403,106\n")
    for equity in ([],["--equity"]):
        for dates in ["202312,100\n202402,105\n202403,106\n","202401,99\n202402,100\n"]:
            trials=_panel(tmp_path,dates,"trials.csv")
            with pytest.raises(SystemExit, match="identical rows"):
                main([mainpath,"--trials",trials,*equity])


def test_iso_and_monthly_rows_align(tmp_path):
    from bt_audit.cli import load
    a=load(_panel(tmp_path,"2024-01-01,.1\n2024-02-01,.2\n"),False)
    b=load(_panel(tmp_path,"202401,.1\n202402,.2\n"),False)
    assert a.index.equals(b.index)


def test_duplicate_series_names_rejected(tmp_path):
    import pytest
    from bt_audit.cli import load
    p=tmp_path/"duplicates.csv"
    p.write_text("date,X,X\n20250101,.1,.2\n")
    with pytest.raises(SystemExit,match="duplicate column"):
        load(str(p),False)
