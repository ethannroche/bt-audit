# Did the rule transfer outside the United States?

**No region cleared both benchmarks.** The selection rule lagged the original choice and continuous exposure in Europe, Japan and Asia Pacific excluding Japan. These are arithmetic mean differences in basis points per month, January 2017 to December 2025. A negative difference means annual selection trailed.

| Region | Initial average, months | Annual vs. frozen | Annual vs. market | Position changes, annual / frozen |
|---|---:|---:|---:|---:|
| Europe | 20 | −8.09 | −54.30 | 17 / 15 |
| Japan | 18 | −2.23 | −13.70 | 9 / 7 |
| Asia Pacific excluding Japan | 16 | −10.74 | −58.93 | 39 / 21 |

## Decision and controls

I fixed the 20-year rule and regions before retrieving these three files. The local study plan was not publicly registered. A portability claim required strictly positive average differences against **both** benchmarks in **all three** regions. Nine annual decisions per region and common market shocks limit inference. This is a descriptive historical check, with no risk-adjusted or future-return claim.

Form a dollar market wealth index by compounding monthly excess return plus the one-month US bill return from July 1990. In month t, hold stocks if the index through t−2 exceeds its trailing average through t−2, otherwise hold bills. Test 60 averages of length 2 to 61. Each January choose by average gross active return on the prior 240 months through November. December is a gap. Ties favor the shorter average. Freeze the first choice for a paired comparison. Both strategies start in cash and pay an illustrative 10 bp each time their exposure changes, including initial entry. Changing rule names alone is free. The continuously invested benchmark has no entry charge. There is no terminal liquidation. Net returns do not include taxes, spreads beyond the fee assumption or market impact.

The first possible full evaluation year is 2016. The plan incorrectly called 2017 the earliest feasible year. The original 2017–2025 window was retained. In January 2024 in Europe, the five- and ten-month rules tied exactly. Compensated summation resolved an earlier rounding difference. Neither positions nor results changed. A separate decimal calculation reproduced all 27 rule choices and the reported averages.

## Replay

The [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_3developed.html) supplies monthly USD returns including dividends. Use its three regional ZIP files locally. The reference snapshot is the October 2026 release. Only dates through December 2025 enter the analysis. Archives stay outside this repository.

From the repository root with Python 3.11 or newer run the following commands.

```sh
python -m pip install -e ".[dev]"
inputs="$(mktemp -d)"
for region in Europe Japan Asia_Pacific_ex_Japan
do
  curl -fsSL "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/${region}_3_Factors_CSV.zip" -o "$inputs/$region.zip"
done
python examples/Regions.py "$inputs"
python -m pytest tests/testExposure.py -q
```

The runner checks each archive's SHA-256. Use `--allow-revision` to label a later release separately. Inspect each training cutoff, choice and test month in the returned JSON. The generic `bt_audit.exposure.audit_exposure` function accepts aligned binary exposure columns and a same-period decimal market-minus-cash return series. You must lag your own signals. Only realized position changes incur fees. The nested selection ledger reports gross returns. The selected and frozen summaries include costs.
