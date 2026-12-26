# Concentration Lab

Open `index.html` directly to compare two return histories. No email is required to use the analyzer, export results or get the MIT source. The browser reads the file in memory. It makes no request with returns or strategies. The only form request, on the optional local server, is for the practice pack.

1. Load the synthetic pair and predict which series needs its best five observations to keep a positive average.
2. Switch between best and worst, or vary the window. Each panel selects its own interval. Daily excess returns are measured against a benchmark that the user already subtracted. Zero is benchmark performance.
3. Save the numbers as JSON. Reproduce them with the two commands in the method section. Other columns may enter the CLI's statistical tests. The concentration scenario depends only on the selected column.
4. To try your own file, use exactly `date,a,b` with 3 to 10,000 ordered calendar dates and two complete columns of daily excess returns in decimal form. Headers are case-insensitive. Dates must be unique YYYY-MM-DD. Use unquoted comma-delimited text, with no thousands separators or percent signs. Maximum file size is 1 MB. Use the CLI to handle other schemas.

The chart uses arithmetic running sums and a common scale. Its mean is the sum divided by the full sample length. Each counterfactual zeros a contiguous window and retains every observation. This selects the dates after seeing the data. It does not simulate a new trading rule. Tiny differences near floating-point zero can round to 0.00 bp.

## Optional download preview

From the checkout root on a POSIX machine with Python 3.11 or newer, run the following. It needs no third-party package for the preview.

```sh
python3 lab/server.py --db "$HOME/.bt-audit-demo/demo.sqlite"
```

Open http://127.0.0.1:8766/ and enter `analyst@example.com` to test the instant ZIP. The server accepts reserved example domains only in this mode. Use a dedicated owner-only directory outside any Git checkout. Stop with Ctrl+C. Inspect aggregate counts locally.

```sh
python3 lab/server.py --db "$HOME/.bt-audit-demo/demo.sqlite" --stats
```

The source also lets you generate the identical practice pack without providing any information.

```sh
python3 -c 'from lab.practice import build_pack; f=open("Backtest practice.zip","xb"); f.write(build_pack()); f.close()'
```

The optional server binds only to loopback. A separate private mode exists for explicitly approved tests and requires its own database. No mailer, analytics pixel, hosted service or public signup is installed. The first request records a normalized email, a form version and an optional update preference in a local SQLite file. The form never requires marketing consent. Repeats do not alter the first preference. These are unverified requests. Do not use them as permission to send messages, verified identities, downloads completed or paying customers. No secrets or records belong in source control.

Before a public service could accept signups it would need an operator-approved purpose, retention and deletion rules, secure hosting, identity confirmation, preference changes, unsubscribe handling and an independent privacy and security review. Do not expose the development server. The public source and offline lab remain available independently.

## Check the implementation

From an editable developer install run `python -m pytest -q`. Node 20+ enables the JavaScript checks in `tests/testLab.py`. Tests compare the browser window choices and mean returns with the Python implementation, validate CSV inputs and exercise the real page and ZIP with reserved addresses. The same-origin and duplicate request tests use disposable local databases only.

## Why a practice pack

A student preparing a research pitch can check whether a return depends on one exceptional stretch, then explain an unfamiliar case. For a future opt-in trial, compare verified pack requests and subsequent completed exercises per eligible visitor at the same age. Record anonymous aggregate counts only after consent and approval. An address, download or page view alone does not establish learning or demand. The current demo collects no traffic or completion telemetry.
