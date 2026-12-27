# bt-audit

Audit how much a reported trading result depends on the sample, the search for a winning variant, costs and sizing. Every check states its assumptions. A passing grade cannot predict live returns.

## Did a rule survive a change of market?

A 60-rule backtest failed both comparison tests in **all three** non-US regions. Annual selection trailed the frozen choice by 2.23 to 10.74 basis points per month after assumed trading costs. A separate calculation reproduced all 27 annual choices. This is historical evidence about a specific rule.

[Reproduce the international check](examples/Markets.md) · [Review how position changes are charged](src/bt_audit/exposure.py)

## Would annual retuning have helped?

Across **1,200 monthly observations from 1926 through 2025**, reselecting from 60 moving-average rules each January trailed freezing the initial rule by **1.756 basis points per month**. Both lagged the price index. The choice made with hindsight looks better than either. This historical comparison excludes dividends, interest and real-world execution.

[Read the price study](examples/Reselection.md) · [Inspect 100 decisions](examples/Selections.csv) · [Check the independent calculation](tests/testWalk.py)

The price input is excluded from this release. Import the pinned CSV once, or use the [offline source option](examples/Reselection.md). The study and tests never fetch prices automatically.

```sh
python -m pip install -e .
python examples/ImportPrices.py --fetch
python examples/reselection.py
```

## Try a concentration check

**[Try the browser lab](lab/README.md)** · [Download the standalone HTML](https://raw.githubusercontent.com/ethannroche/bt-audit/codex/configurable-workflows/lab/index.html) · [MIT license](LICENSE)

Two synthetic histories each average **+2.58 basis points of daily excess return**. Set each one's strongest five days to benchmark performance. One falls to **−2.42 bp**. The other stays positive at **+2.29 bp**. Open `lab/index.html` locally to inspect the dates, change the window or load your own CSV. The calculation runs in your browser. No account or email required.

An optional local practice desk includes three separate cases with worked answers. A test address unlocks the instant download in the hosted-form preview. Updates are opt-in. You can also build the pack directly from the source. No signup service is deployed by this repository.

## What the CLI checks

| Check | What it catches | Method |
|---|---|---|
| Sharpe significance | a track record too short or too fat-tailed to tell from luck | Probabilistic Sharpe Ratio, Minimum Track Record Length |
| Selection bias | "I tried 60 versions and published the best one" | Deflated Sharpe Ratio, adjusted for how correlated the variants are |
| Selection bias, resampled | the same, without assuming normal returns or a correlation summary | Hansen's SPA test (stationary bootstrap), with White's Reality Check alongside |
| Overfitting | an in-sample winner that does not stay a winner | Probability of Backtest Overfitting (CSCV, 12,870 splits) |
| Costs | an edge that fees and slippage eat | Sharpe by cost, breakeven cost in bps |
| Sizing | leverage that turns a good average into ruin | stationary block bootstrap of drawdowns at 1x/2x/3x |
| Lookahead | code that reads the future | static scan of `.py` and `.ipynb` for known leak patterns |

It measures evidence. It does not generate strategies, tune parameters, fetch prices or trade,
and nothing it prints is investment advice.

## Install and run

```bash
python -m pip install -e .   # from this checkout
bt-audit returns.csv --trials all_variants.csv --turnover 0.3 --repo ./strategy-src -o report.md
```

`returns.csv`: a date column plus per-period returns. Extra numeric columns are treated as the
other variants you tried. Use `--equity` for an equity curve, `--active` for returns versus a
benchmark, `--periods-per-year 12` for monthly data, `--json` for machine-readable output. Exit code: 0 PASS, 1 WARN, 2 FAIL, so it
drops into CI.

## Replay a risk review

A risk reviewer can inspect the worst rolling interval, the deepest peak-to-trough declines and the recovery dates before accepting an aggregate score. The reference workflow is [QuantConnect's backtest report](https://www.quantconnect.com/docs/v2/cloud-platform/backtesting/report). This audit works on supplied CSV observations, with no order simulator, live brokerage or claim of matching QuantConnect's estimates.

From a checkout with `python -m pip install -e .`, run this small synthetic control. The first command passes. The second exits 2 because its loss limit is tighter than the single 10% decline. This shows how a risk limit can veto a statistical pass.

```sh
python -c 'import pandas as pd; pd.DataFrame({"date":pd.bdate_range("2025-01-01", periods=122),"example":[.02,.03,.04,.01]*30+[-.10,.20]}).to_csv("control.csv",index=False)'
bt-audit control.csv --window 8 --max-drawdown .10 --turnover .2 --cost-bps 0,3,8 --leverages 0.5,1,2 --paths 5000 --seed 7 -o review.md
bt-audit control.csv --window 8 --max-drawdown .09 --json
```

- `--window` counts observations. The rolling series uses the sample standard deviation and square-root annualization, with zero as the reference. A flat window produces null. The windows overlap and cannot be counted as independent trials. With `--active`, only the rolling information ratio is available.
- `--max-drawdown` is an optional full-history limit in [0, 1], independent of window length. Peak, trough, recovery and elapsed periods include the initial wealth before row one. Open episodes have a null recovery. Markdown lists the five deepest, JSON includes the entire series and all episodes.
- Recognized date headers are `date`, `datetime` and `timestamp`. Use ascending unique dates with identical dates for any second CSV. Without dates, row order is authoritative. Provide numeric strategy columns only. Rolling mode rejects missing observations in the selected series.
- `--cost-bps` requires positive turnover. Keep 1x in the leverage list for the original grading rule. Changing path count or seed changes the simulation and its uncertainty, so record them before evaluation. The separate SPA test keeps its calibrated parameters. The GitHub Action accepts the same six options without leading dashes.

### Test whether one window carries the result

Choose a block length in observations before reviewing results. For daily data, five observations provide a short stress window. Pass `--concentration-window 5` to locate the strongest and weakest five-observation windows by their arithmetic return sums. The report replaces one window at a time with zero returns, then recomputes the average return and annualised Sharpe or information ratio on the original number of observations. JSON exposes the dates, observation numbers and sensitivity under `scenarios.concentration`. Calendar dates are displayed in UTC. If the input has no dates, window positions follow its original row order. The Action supports the same setting as `concentration-window`.

This paired synthetic exercise gives two 120-period active return histories the same headline mean. One earns most of its gains in five sessions. The other spreads the excess return across the sample.

```sh
work="$(mktemp -d)"
python - "$work" <<'PYCODE'
import csv
from pathlib import Path
import sys

folder = Path(sys.argv[1])
base = [-.002, -.001, 0, .002] * 30
burst = base.copy()
burst[50:55] = [.009, .012, .015, .011, .013]
shift = (sum(burst) - sum(base)) / len(base)
spread = [value + shift for value in base]
for name, returns in [("Burst", burst), ("Spread", spread)]:
    with (folder / f"{name}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["active_return"])
        writer.writerows([value] for value in returns)
PYCODE
bt-audit "$work/Burst.csv" --active --concentration-window 5
bt-audit "$work/Spread.csv" --active --concentration-window 5
```

Check the strongest-window row first. Both start at +2.58 basis points per period. Neutralizing observations 51 through 55 takes the burst series to −2.42 basis points per period. The spread series stays positive at +2.29. In active returns, zero means matching the benchmark. In raw returns, zero means no gain or loss for that period. This is a historical sensitivity check with windows selected from the full sample and no re-estimation. It does not change the audit grade. An independent holdout and a check of return construction are still needed to validate the strategy.

### Engineering benchmark

Run `python benchmarks/sizing.py` for a deterministic comparison to the original matrix algorithm. For 1,000 synthetic observations, 5,000 bootstrap paths and three leverage levels, all 12 risk statistics matched exactly on the development Mac. Peak traced allocations in the sizing function fell from about 325 MB to 0.8 MB. The script uses Python tracemalloc and reports median wall time over five additional untraced calls. This measures one calculation, excludes the rest of the process and does not establish investment performance. The new simulation keeps only the current period, running highs, losses and ruin flags for each path.

## In CI (GitHub Action)

```yaml
- uses: ethannroche/bt-audit@main
  id: audit
  with:
    returns: results/returns.csv
    trials: results/all_variants.csv   # enables the Deflated Sharpe, PBO and SPA
    turnover: "0.3"
    fail-on: FAIL   # or WARN, or NONE to report only
```

The report card lands in the job summary; the job fails at the grade you choose, and
`steps.audit.outputs.grade-code` carries 0/1/2. Other inputs: `n-trials` (count of variants when
you have no trials CSV), `equity`, `active`, `column`, `periods-per-year`, `repo-path`. The
repo's own CI runs the action on 20 noise variants: the cherry-picked one passes the naive
Sharpe test (PSR 0.976) and fails the Deflated Sharpe (0.533) and
the SPA test (p 0.283).

## Real results

**1. "Hold the S&P 500 only when it is above its moving average."** The classic timing rule,
on Shiller's monthly data from 1900 to June 2023 (the newer months still carry zero
placeholders for dividends and rates, so they are left out), with every lookback from 2 to 61
months. The best variant (2 months) beats buy-and-hold with an active Sharpe of 0.20 and a
naive significance of 99.0%. After correcting for having tried 60 versions (mean correlation
0.84), the Deflated Sharpe is 0.910: **suggestive, not proven at 95%**. Its edge also needs costs
under 40 bps per unit traded.
Reproduce: `python examples/sp500_ma_timing.py data.csv out/`, report in
[`examples/sp500_ma_report.md`](examples/sp500_ma_report.md).

**2. A lookahead leak in a popular open-source trading-agent framework.** The scanner flagged
`processed_full.bfill(axis="rows")` in FinRL's fundamental stock-trading example
(`finrl/applications/stock_trading/fundamental_stock_trading.py`). Reading the code confirms it:
quarterly ratios (EPS, book value, dividends) are backfilled onto every earlier calendar day, so
the agent trades on each quarter's numbers before the quarter is reported. Six public repos scanned and hand-checked: [`examples/SCAN-RESULTS.md`](examples/SCAN-RESULTS.md).

**3. The lookahead scanner on a labelled set.** freqtrade-strategies keeps four strategies its
maintainers marked as leaking the future. The scanner flags all four at medium or high
confidence and flags nothing at that level in the other 65 strategy files.
`python benchmarks/freqtrade_lookahead.py` clones the repo (GPL-3.0, never copied here) and
reruns it. Honest caveat: the min-max rule was written after reading that set, so 4/4 is not a
held-out score.

## How the statistics were verified

Against simulation, not remembered examples: the PSR test rejects at 5% under a true null; the
closed-form expected maximum Sharpe matches brute force within 5%; PBO sits near 0.5 on pure
noise and near 0 when one variant carries a real edge; the mean-correlation estimate recovers a
planted 0.5. An independent review checked every formula against the papers; its one real finding (an anti-conservative Deflated Sharpe on correlated variants) is fixed and pinned by a regression test.

The SPA test is checked the same way, with 300 bootstrap resamples per p-value in tests (the
report uses 2,000). Its PASS cut is p <= 0.025, not 0.05, because the test runs hot in finite
samples. Simulated on 20 zero-edge variants at T = 1,000 (600 runs each), the share graded PASS is:

| Returns | p <= 0.05 | p <= 0.025 (the PASS cut) |
|---|---|---|
| independent | 7.8% | 3.5% |
| pairwise correlation 0.5 | 7.7% | 3.3% |
| fat-tailed (t, 4 df) | 8.0% | 4.8% |
| AR(1) 0.2 | 9.0% | 5.2% |
| AR(1) 0.5 | 13.5% | 7.3% |
| independent, T = 250 | 8.3% | 5.3% |
| AR(1) 0.2, T = 250 | 12.3% | 7.3% |

One variant with a per-period Sharpe of 0.12 among 10 (T = 2,000) still passes in 60 of 60 runs.
A weaker edge is mostly missed: per-period Sharpe 0.06 (about 1.0 annualised on daily data) among 20
at T = 1,000 passes in 12.5% of 200 runs at the 0.025 cut (24.5% at 0.05). The stricter cut buys a
lower false-pass rate with that power. With one modest winner among 29 clearly losing
variants, SPA_c rejects far more often than White's Reality Check, which is the failure SPA was
designed to fix. Independent review also found that twenty variants that all lose money got
p = 0.0 and a PASS (a strict inequality in the p-value); ties now count against rejection and a
regression test pins it. Removing the studentization, the recentring, the SPA_c trimming or the
tie rule each makes a test fail. `pytest` runs all of it (including independent matrix and rolling-slice checks), and CI
also runs the GitHub Action end to end.

## Known limits

- The Deflated Sharpe takes V[SR] at its zero-edge value, (1 - rho)/(T - 1), with rho the mean
  pairwise correlation of the variants, instead of the trials' observed Sharpe dispersion. The
  observed dispersion lets one genuine edge among the trials raise the bar for that same
  strategy. Simulated false-pass rate on zero-edge trials stays at or under the nominal 5% at
  correlations 0, 0.5 and 0.9 (tested). This deviates from the paper and the report says so.
- Lookahead findings are static pattern matches: "look here", never "proven". Test files and
  test folders are skipped.
- SPA on raw returns tests whether any variant beats a zero return (cash), which any long-only
  drift does; pass `--active` returns to test against a benchmark. The report says which. A low
  p-value does not say the audited column is the variant that does. Variants missing more than
  10% of periods are left out, and the report says how many. Its mean block length is the cube root of the sample, a fixed
  rule; the square-root rule used for sizing made it reject about 10% of the time at a 5% level on
  independent noise.
- The bootstrap compounds simple returns and ignores financing, so leveraged rows are optimistic.
- Power: a real per-period Sharpe of 0.12 (about 1.9 annualised on daily data), hidden among
  10 variants, clears the deflated test in 40 of 40 simulated runs at 2,000 periods.

## Related tools

- **overfit-gauntlet** (MIT, July 2026): PSR, DSR, permutation and bootstrap tests, walk-forward
  and purged k-fold, cost stress, and an AST lookahead linter. The closest neighbour. bt-audit
  adds PBO via CSCV, a correlation-aware Deflated Sharpe with a tested false-pass rate, bootstrap
  drawdown and ruin by leverage, and published evidence (a labelled benchmark and hand-checked
  scans of public repos). Compared head to head in [`examples/VS-OVERFIT-GAUNTLET.md`](examples/VS-OVERFIT-GAUNTLET.md): on cherry-picked noise and a planted edge the two tie at their top grade (neither validates noise, both validate the edge); on freqtrade's four labelled leaky strategies bt-audit flags 4 and overfit-gauntlet 0, with the caveat that bt-audit's rule was written after seeing that set. Rerun with `bash benchmarks/run_vs_overfit_gauntlet.sh`.
- **backtest-reality-check** (MIT, MCP server): deflated Sharpe, noise Sharpe, track-record
  length and fill realism, for use inside an AI assistant. No overfitting or lookahead checks.
- **pypbo**: a Python library for PBO and related statistics.

## References

- Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk* 15(2).
- Bailey, D. H. and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management* 40(5).
- Bailey, D. H., Borwein, J., Lopez de Prado, M. and Zhu, Q. J. (2017). The Probability of Backtest Overfitting. *Journal of Computational Finance* 20(4).
- Hansen, P. R. (2005). A Test for Superior Predictive Ability. *Journal of Business & Economic Statistics* 23(4).
- Politis, D. N. and Romano, J. P. (1994). The Stationary Bootstrap. *JASA* 89(428).
- White, H. (2000). A Reality Check for Data Snooping. *Econometrica* 68(5).

MIT licensed.
