"""Build the deterministic, offline bt-audit analyst practice download."""

from datetime import date, timedelta
from decimal import Context, Decimal, localcontext
from io import StringIO, BytesIO
import csv
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo


_PERIODS_PER_YEAR = 252
_WINDOW = 3
_CONCENTRATED = (-10, 5, -17, -3, 11, -14, -8, 4, 88, 74, 91, -19, 7, -10, 4, -16, 9, -5, -12, 2)
_FEES = (-9, 11, 8, -3, 14, -4, 10, 6, -7, 15, 0, 12, -5, 8, 13, -4, 6, 9, -2, 6)
_CLEAN = (-4, 12, 9, 18, 3, 15, 7, -5, 14, 10, 1, 17, 5, 13, -6, 16, 8, 4, 11, 2)
_NAMES = ('01 Concentrated Edge.csv', '02 Fee Drag.csv', '03 Clean Control.csv')
_DATES = (date(2026, 2, 2), date(2026, 4, 6), date(2026, 6, 1))
_FEES_GRID = tuple(map(Decimal, ('0', '4', '8.4', '12')))
_CLEAN_GRID = tuple(map(Decimal, ('0', '5', '10', '15')))
_FEES_TURNOVER = Decimal('0.5')
_CLEAN_TURNOVER = Decimal('0.4')
_OPTIONAL_URL = 'https://echelonterminal.com/prove/start?utm_source=bt-audit&utm_medium=practice&utm_campaign=analyst-lab'


def _weekdays(start, count):
    output = []
    while len(output) < count:
        if start.weekday() < 5:
            output.append(start.isoformat())
        start += timedelta(days=1)
    return output


def _csv(values, dates):
    text = StringIO(newline='')
    rows = csv.writer(text, lineterminator='\n')
    rows.writerow(('date', 'return'))
    rows.writerows((day, format(Decimal(points) / 10_000, '.4f')) for day, points in zip(dates, values, strict=True))
    return text.getvalue()


def _summary(values):
    n = Decimal(len(values))
    average = sum(values) / n
    variance = sum((value - average) ** 2 for value in values) / (n - 1)
    return average, average / variance.sqrt() * Decimal(_PERIODS_PER_YEAR).sqrt()


def _windows(values, dates):
    options = [(sum(values[i:i + _WINDOW]), i) for i in range(len(values) - _WINDOW + 1)]

    def replace(option):
        contribution, start = option
        end = start + _WINDOW
        average, ratio = _summary(values[:start] + (0,) * _WINDOW + values[end:])
        return start + 1, end, dates[start], dates[end - 1], contribution, average, ratio

    strongest = replace(max(options, key=lambda option: option[0]))
    weakest = replace(min(options, key=lambda option: option[0]))
    return strongest, weakest


def _costs(values, turnover, grid):
    average, _ = _summary(values)
    breakeven = average / turnover
    readings = [(cost, *_summary(tuple(Decimal(x) - turnover * cost for x in values))) for cost in grid]
    return breakeven, readings


def _cost_table(readings):
    header = '| Cost (bps per unit turnover) | Net mean (bps per day) | Annualized Sharpe |\n|---:|---:|---:|'
    rows = [f'| {fee:g} | {average:+.2f} | {ratio:+.3f} |' for fee, average, ratio in readings]
    return '\n'.join([header, *rows])


def _exercise_text():
    return f'''# bt-audit analyst practice

Three fictional daily-backtest cases. Each CSV contains 20 illustrative weekday observations.
`return` is a decimal fraction. `0.0010` means +10 basis points (bps). One percent is 100 bps.
No actual strategy, securities, clients, or market data are included.

Use a current checkout with the concentration command available. From that checkout, install the
free MIT-licensed CLI with `python -m pip install -e .`. Then open a terminal in the unzipped
folder. The commands assume 252 observations a year. Append `--json` for the machine-readable report.
If a report is printed, a nonzero exit code can be the overall audit grade. Read each scenario.

## 1. Concentrated edge

A gross active-return history claims a positive mean over its benchmark. Before seeing the solution,
circle the strongest and weakest three-day blocks by the sum of their observed returns. Replace each
block separately with zeros without dropping dates. What happened to the mean and annualized
information ratio? Would you classify the positive mean as concentrated?

```sh
bt-audit "{_NAMES[0]}" --active --periods-per-year 252 --concentration-window 3
```

## 2. Fee drag

These are raw strategy returns before the modeled fee. Assume average turnover of 50% of the book
each day and a constant all-in execution cost per unit traded. Compute the break-even cost. At 4
and 12 bps, calculate net mean and annualized Sharpe. If turnover rises to 75% with everything
else fixed, what is the new break-even? Explain why 12 bps per unit traded is not 12 bps deducted
from the book each day.

```sh
bt-audit "{_NAMES[1]}" --periods-per-year 252 --turnover 0.5 --cost-bps 0,4,8.4,12 --paths 256 --seed 7
bt-audit "{_NAMES[1]}" --periods-per-year 252 --turnover 0.75 --cost-bps 0,4,5.6,12 --paths 256 --seed 7
```

## 3. Clean control

This control spreads gross gains across the history. With 40% daily turnover, check whether the mean
stays positive after neutralizing the strongest three days. In a separate scenario, check whether a
15 bps execution cost leaves the mean positive. Then calculate the mean if both conditions apply
and full modeled costs still accrue on all 20 days. Does passing two separate checks imply passing
both at once?

```sh
bt-audit "{_NAMES[2]}" --periods-per-year 252 --concentration-window 3 --turnover 0.4 --cost-bps 0,5,10,15 --paths 256 --seed 7
```

Open **Answer Key.md** to compare calculations and limitations. This is educational practice.
The outputs do not provide investment advice or ask you to place trades.
'''


def _answer_key(dates):
    concentration, weakest = _windows(_CONCENTRATED, dates[0])
    clean, _ = _windows(_CLEAN, dates[2])
    burst_avg, burst_ratio = _summary(_CONCENTRATED)
    fees_avg, _ = _summary(_FEES)
    clean_avg, clean_ratio = _summary(_CLEAN)
    break_fees, fees_grid = _costs(_FEES, _FEES_TURNOVER, _FEES_GRID)
    higher_turnover = Decimal('0.75')
    high_break, high_grid = _costs(_FEES, higher_turnover, (Decimal('0'), Decimal('4'), Decimal('5.6'), Decimal('12')))
    clean_break, clean_grid = _costs(_CLEAN, _CLEAN_TURNOVER, _CLEAN_GRID)
    both = clean[5] - _CLEAN_TURNOVER * _CLEAN_GRID[-1]

    return f'''# Answer key

All means and block sums below are arithmetic. Compute the annualized ratio as daily mean
divided by daily sample standard deviation, multiplied by √252. Ratios are shown to three
decimals. A zero active return matches the benchmark. A zero raw return is flat that day.

## 1. Concentrated edge

The reported active mean is **{burst_avg:+.2f} bps/day** and the annualized information ratio is **{burst_ratio:+.3f}**.

| Window set to zero | Rows | Dates | Original block sum (bps) | Mean (bps/day) | Information ratio |
|---|---:|---|---:|---:|---:|
| Strongest | {concentration[0]}–{concentration[1]} | {concentration[2]} to {concentration[3]} | {concentration[4]:+d} | {concentration[5]:+.2f} | {concentration[6]:+.3f} |
| Weakest | {weakest[0]}–{weakest[1]} | {weakest[2]} to {weakest[3]} | {weakest[4]:+d} | {weakest[5]:+.2f} | {weakest[6]:+.3f} |

The full sum is {sum(_CONCENTRATED):+d} bps. Remove the strongest block’s {concentration[4]:+d}
bps contribution and divide by 20. The mean turns negative. The sample identifies the weakest
and best blocks after the fact. This is a concentration check on the supplied return history.

## 2. Fee drag

The gross mean is **{fees_avg:+.2f} bps/day**. The daily fee in bps of book value is
`turnover × cost per unit traded`. At 50% turnover and 12 bps per unit the portfolio loses 6
bps/day to modeled execution costs. The break-even cost is **{break_fees:g} bps per unit traded**.

{_cost_table(fees_grid)}

At 75% turnover the break-even cost is **{high_break:g} bps per unit traded**.

{_cost_table(high_grid)}

A flat per-period debit shifts the mean without changing the sample standard deviation.
Real execution costs and turnover can vary with instruments, trading conditions, and liquidity.

## 3. Clean control

The gross mean is **{clean_avg:+.2f} bps/day**, with annualized Sharpe **{clean_ratio:+.3f}**.
The strongest block is rows {clean[0]}–{clean[1]} ({clean[2]} to {clean[3]}).
Its {clean[4]:+d} bps contribution leaves **{clean[5]:+.2f} bps/day** after neutralization
and an annualized Sharpe of **{clean[6]:+.3f}**. The cost-only break-even is
**{clean_break:g} bps per unit traded**.

{_cost_table(clean_grid)}

At 15 bps per unit, 40% turnover costs 6 bps/day. The separate concentration and cost checks
both leave a positive mean. If those fees still accrue after neutralizing the best three days,
the combined mean becomes **{both:+.2f} bps/day**. The CLI reports the checks separately.
The joint result is an explicit additional assumption.

## Limits

The dates are illustrative weekdays, not a verified exchange calendar. These short, hand-built
series teach arithmetic and report interpretation. They do not demonstrate a trading edge,
statistical power, trade availability, execution realism, historical regime coverage, or expected
returns. A new dataset or holdout would need separate validation.
'''


def build_pack() -> bytes:
    """Return a byte-for-byte reproducible ZIP. Building it makes no network requests."""
    series = (_CONCENTRATED, _FEES, _CLEAN)
    dates = tuple(_weekdays(start, len(values)) for start, values in zip(_DATES, series, strict=True))
    with localcontext(Context(prec=40)):
        files = {name: _csv(values, days) for name, values, days in zip(_NAMES, series, dates, strict=True)}
        files['Exercises.md'] = _exercise_text()
        files['Answer Key.md'] = _answer_key(dates)
    files['Optional Modeling Lab.md'] = (
        '# Optional free modeling exercise\n\n'
        'The download above is complete. [Try the Echelon buyout model check]'
        f'({_OPTIONAL_URL}) if you want a separate exercise finding spreadsheet errors in a buyout model. '
        'It is not a backtest.\n\n'
        'Educational use only. This exercise does not provide investment advice. Ages 18+.\n'
    )
    files['LICENSE'] = (Path(__file__).resolve().parents[1] / 'LICENSE').read_text(encoding='utf-8')
    stream = BytesIO()
    with ZipFile(stream, 'w', compression=ZIP_STORED) as archive:
        for name, contents in sorted(files.items()):
            entry = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, contents.encode('utf-8'))
    return stream.getvalue()
