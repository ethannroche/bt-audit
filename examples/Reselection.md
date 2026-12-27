# Did annual reselection improve the result?

**No, on this historical comparison.** Updating the lookback every January trailed the initial choice by 1.756 basis points per month over January 1926 through December 2025. Both policies trailed continuous exposure to the price index. This measures selection on a historical price series. It is not an executable strategy, evidence of future returns or a recommendation.

| Rule | Basis points per month relative to the price index |
|---|---:|
| Hold the price index | 0.000 |
| Freeze the initial 14-month rule | −8.907 |
| Reselect every January | −10.663 |
| Reselect with an extra 10 bp per change of rule | −10.946 |
| Best fixed rule picked using all test months, 12 months | −4.679 |

![Reselection minus the frozen 14-month rule by decade](Reselection.svg)

The average hides reversals. In 1956–65 reselection led by 12.29 bp per month. In 1966–75 it lagged by 14.41. Inspect the [100 annual decisions](Selections.csv), including the training cutoff, the next test block and both results. Choosing the best fixed rule after seeing the whole sample is an intentionally infeasible reference.

## Reproduce the comparison

Use Python 3.11+ from the repository root in a fresh environment. The public release includes the decision ledger and plot. It excludes raw prices. If `examples/Shiller price.csv` is absent, run the explicit importer once. For an offline import, replace the fetch command with `python examples/ImportPrices.py --source /path/to/data.csv` using the original pinned CSV below. The importer rejects changed sources, checks the resulting extract and refuses to overwrite an existing file.

```sh
python -m pip install -e ".[dev]"
python examples/ImportPrices.py --fetch
python examples/reselection.py --export panel.csv --ledger choices.csv --chart replay.svg
bt-walk panel.csv --train 240 --gap 1 --test 12 --switch-bps 10
bt-walk panel.csv --train 240 --gap 1 --test 12 --json > selections.json
python -m pytest tests/testWalk.py -q
```

The example writes only new files. The JSON includes each choice. Tests make no downloads. Without the historical input they check all 100 ledger rows against the reported results and plot, and run the full 60-rule calculation on a deterministic synthetic history. After import, the scalar reference in the test reconstructs each signal from prices with Python slices, verifies all 100 choices and checks both mean returns. Tests also change future rows and omitted rows to check that they cannot change a pick. An initial missing month, backfilled features, data revisions or omitted variants inside a supplied return panel remain the caller's responsibility.

## Method

- Use 1,512 monthly average prices from January 1900 through December 2025. The early history is a predecessor series. Average prices are proxies, not closing or execution prices.
- For each lookback from 2 to 61 months inclusive, use the price through month *t−2* against the simple average ending in *t−2*. Hold the index if strictly higher. Otherwise use cash earning zero. Subtract the index price change from *t−1* to *t* from that return. The extra lag keeps the signal prior to the entry month.
- Each January choose the highest arithmetic mean active return over the previous 240 training observations ending in November. Skip December, then evaluate the selected variant for 12 months. Train first on December 1905 through November 1925. The initial choice remains the frozen baseline throughout. The test blocks do not overlap. Previous test rows can later become training rows.
- There were 34 changes of rule. The optional scenario charges 10 bp for each change, with no initial fee. That lowers the mean by 340 / 1,200 = 0.2833 bp per month. It does not model actual trades inside each rule.
- Gross price changes omit dividends, interest, taxes, execution and fees. This differs from the older dividend and interest proxy illustration. The trailing windows overlap, these rules were selected retrospectively and the price history can be revised. This is not a prospectively held-out test. No significance claim is made.

## Review another panel

`bt-walk` accepts a UTF-8 CSV with an ascending unique `date` column in YYYY-MM-DD format and two or more named columns of complete decimal returns on a common basis. All counts refer to observations. The minimum is one full test block after training and the gap. A shorter final block contributes only its observed rows. An exact tie goes to the first column. The optional switching cost is a fixed charge per change of column. It is separate from any costs already included in the series. The score is the arithmetic mean, with no compounding. The result never changes the separate `bt-audit` grade.

## Price source

Robert Shiller's historical US stock data, assembled by [datasets/s-and-p-500](https://github.com/datasets/s-and-p-500/tree/13557f803ee9220b88e3790cfd43ab48ac36cf0c). The maintainer lists the [ODC PDDL](https://github.com/datasets/s-and-p-500/blob/13557f803ee9220b88e3790cfd43ab48ac36cf0c/datapackage.json) for the database and notes that the original series has no explicit statement. The locally generated `examples/Shiller price.csv` keeps Date and SP500, inclusive years 1900 to 2025, original numeric strings and LF endings. The script checks SHA-256 `d89a67c75f672857867b9bc56cf13cb818bf41baa7e8d5ca6725b65dbc3c8557` before use.

The [pinned original CSV](https://raw.githubusercontent.com/datasets/s-and-p-500/13557f803ee9220b88e3790cfd43ab48ac36cf0c/data/data.csv) has SHA-256 `fbc16004c823bea62372940ca733ead0a84a1f24d8a55862ef059f63551ecf1d`. The study used Python 3.12.13, NumPy 2.5.5 and pandas 3.1.2.
