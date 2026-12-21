# RS Screener

Finds the strongest NSE stocks by relative strength (RS) and writes the results to Google Sheets. GitHub runs it automatically.

## When it runs

**Every weekday (Mon–Fri), IST:**

| 9:30 | 10:30 | 11:30 | 12:30 | 1:30 | 2:30 | **3:05** | 3:30 |
|---|---|---|---|---|---|---|---|
| preview | preview | preview | preview | preview | preview | **EOD: updates Portfolio + Holdings** | preview |

- Every run updates all tabs with live prices (Top10 Screener, both Top50 tabs, Backtests) in about 7 minutes. Only the **3:05 PM** run changes Portfolio and Holdings, so your buy/sell list is ready before the 3:30 close.
- **Cell A1 of every tab shows when it actually ran.**
- **Why it doesn't miss:** GitHub's timer often fires hours late, so it is only used to *wake up* the day's run early in the morning (`daily.yml`). That one run stays alive all day and waits for each time itself. Wake-ups every 30 min are a backup: if the day's run died, a new one carries on from the next slot. A slot that already succeeded is never run twice. If the 3:05 PM run fails, the 3:43 PM backup redoes it.
- Run it yourself any time: GitHub → **Actions** → **Run All** → **Run workflow** (a preview; tick *Force EOD* only if the 3:05 PM run was missed).
- Market holidays: runs still happen, but no fake "today" price is added, so rankings stay as on the last trading day.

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
| `.github/workflows/daily.yml` | The daily schedule (times live here) |
| `.github/workflows/run-all.yml` | One full run; also the manual Run button |
| `archive/` | Old versions, not used |

## Changing things

- **Stock list:** edit the CSV in `universe/` (one `symbol` per line, no `.NS`). New IPOs join on their own after ~1 year of prices.
- **Times:** edit the `slot:` values in `daily.yml` (IST). `eod: true` marks the run that updates Portfolio/Holdings.
- **Secrets** (GitHub → Settings → Secrets): `SHEET_ID`, `GOOGLE_CREDENTIALS`.
