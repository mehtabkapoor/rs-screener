# RS Screener

Finds the strongest NSE stocks by relative strength (RS) and writes the results to Google Sheets. GitHub runs it automatically.

## When it runs

| Time (IST, Mon–Fri) | What happens |
|---|---|
| Every hour, 8:43 AM – 3:43 PM | **Preview**: live prices, nothing is bought or sold on the sheet |
| 5:43 PM | **EOD (final)**: uses closing prices and updates Top10 Portfolio + Holdings |

- Each run does Top 10 → Top 50 → Backtests and takes about 7 minutes.
- GitHub's timer is not exact: a run can start late (sometimes hours) on busy days. **Cell A1 of every tab shows when it actually ran.**
- Run it yourself any time: GitHub → **Actions** → **Run All** → **Run workflow**. Tick *Force EOD* only if the 5:43 PM run never happened.

## What each tab shows

| Sheet tab | What it is |
|---|---|
| Trend Template - Top10 Screener | Today's Top 10 by RS (~180-stock list) |
| Trend Template - Top10 Portfolio | What to buy / sell / hold. **Fill Executed / Execution Price / Qty here after you trade** |
| Trend Template - Top10 Holdings | Your current positions (kept by the code — don’t edit) |
| Trend Template - Top10 Config | Your capital. **Edit Total Capital here** |
| Trend Template - Top50 | Top 50 + charts, ~180-stock list |
| Total Market - Top50 | Top 50 + charts, ~940-stock list |
| Trend Template - Backtest … | How each strategy would have done since the start date |
| Trend Template - Backtest Comparison | All strategies side by side |

## Files

| File | Does |
|---|---|
| `tt_top10_screener.py` | Top 10 portfolio |
| `tt_tm_top50_screener.py` | Both Top 50 tabs |
| `tt_backtests.py` | All backtests |
| `sheet_tabs.py` | Tab names (one place) |
| `universe/trend_template.csv` | ~180-stock list |
| `universe/total_market.csv` | ~940-stock list |
| `.github/workflows/run-all.yml` | The schedule |
| `archive/` | Old versions, not used |

## Changing things

- **Stock list:** edit the CSV in `universe/` (one `symbol` per line, no `.NS`). New IPOs join on their own after ~1 year of prices.
- **Schedule:** edit the `cron` lines in `run-all.yml`. Times are UTC (IST − 5:30). If you change the EOD line, change `EOD_CRON` in `tt_top10_screener.py` to the same text.
- **Secrets** (GitHub → Settings → Secrets): `SHEET_ID`, `GOOGLE_CREDENTIALS`.
