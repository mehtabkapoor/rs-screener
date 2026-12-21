# RS Screener

Finds the strongest NSE stocks by relative strength (RS) and writes the results to Google Sheets. GitHub runs it automatically.

## When it runs

**Once a day, Mon–Fri, at 3:05 PM IST** (before the 3:30 close, so you can act on it the same day).

- It uses live prices and updates everything: Top10 Screener, **Portfolio + Holdings**, both Top50 tabs and the Backtests. Takes about 7 minutes.
- **Why it doesn't miss:** GitHub's timer often fires hours late. So GitHub is woken up early, every 30 minutes from 11:43 AM. The first wake-up waits until exactly 3:05 PM and runs; the rest see that and stop. Wake-ups at 3:13 and 3:43 PM are a backup that runs only if today's run hasn't succeeded.
- **Cell A1 of every tab shows when it actually ran.**
- Run it yourself any time: GitHub → **Actions** → **Run All** → **Run workflow**. That is a preview (Portfolio/Holdings untouched) unless you tick *Force EOD*, which you only need if the 3:05 PM run was missed.
- Market holidays: it still runs, but no fake "today" price is added, so rankings stay the same as the last trading day.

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
- **Run time:** change `today 15:05` in the `gate` job of `run-all.yml` (IST). Keep the wake-up `cron` lines a few hours before it.
- **Secrets** (GitHub → Settings → Secrets): `SHEET_ID`, `GOOGLE_CREDENTIALS`.
