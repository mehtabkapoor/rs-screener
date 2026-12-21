"""
RS TOP 50 SCREENER -- INDIVIDUAL RS LINE + PRICE CHARTS
(TWO-UNIVERSE VERSION: runs universe/trend_template.csv and universe/total_market.csv, one sheet tab each)

WHAT THIS DOES (single snapshot, not a backtest)
  1. Downloads price/volume history for the stock universe + benchmark.
  2. Computes a weighted multi-timeframe RS Score (40% 3M + 20% 6M +
     20% 9M + 20% 12M price momentum) for every eligible stock as of
     the latest available trading day.
  3. Ranks all eligible stocks by RS Score, descending (Rank 1 = strongest).
  4. Writes the full ranked table, Rank 1 downward.
  5. For EACH of the Top 50 stocks individually, builds its own
     small data table (last RS_LINE_WINDOW trading days: date, price
     % change) and its own chart. The PRICE series is rebased to 0%
     at day 1 of the RS_LINE_WINDOW display window.
  6. The PRICE line is split into two color-coded series so it renders
     GREEN on any day the stock was ranked in the Top 10 (by RS Score)
     and BLUE on any day it was outside the Top 10. Boundary days
     are duplicated across both price color segments so the line stays
     visually continuous. The actual daily numeric rank is also
     written out as a plain (uncharted) column so the green/blue split
     can be audited against real numbers.
  7. THREE Top 10 RS equal-weight, daily-rebalanced cumulative-return
     equity curves (no costs/slippage modeled) are also built:
       a) last RS_LINE_WINDOW (50) trading days -- RAW equity curve,
          NO SMA overlays, since 20/50/200-day SMAs barely fit (or
          don't fit at all) inside a 50-day window and aren't
          meaningful there;
       b) last EQUITY_1Y_WINDOW (252) trading days -- WITH 20/50/200
          SMA overlays for regime timing over a full year;
       c) the FULL downloaded history (all available trading days,
          naturally bounded by however far back the Top 10 portfolio
          can actually be formed and by benchmark data availability
          -- in practice close to DOWNLOAD_YEARS) -- also WITH
          20/50/200 SMA overlays, for the longest-range regime view.
     The 50-day and 1-year curves are rebased to 0% at day 1 of their
     own display window (can go negative on drawdowns). The FULL
     history curve is deliberately NOT rebased to % -- it is plotted
     as the RAW equity index level (base=100, strictly positive by
     construction, since it's a cumprod of (1+return)) so it is safe
     to view on a log axis. Google Sheets' "Log scale" option is a
     Chart Editor UI-only toggle (Customize > Vertical axis > Log
     scale) -- the Sheets API's BasicChartAxis object has no
     scale-type field at all, so it cannot be set programmatically,
     and since this script deletes + rebuilds every chart on each
     run, any manual toggle would be wiped on the next run anyway.
     A rebased % series would also break under log scale outright
     (log is undefined at/below zero, and rebased % goes negative on
     any drawdown), which is the other reason the full-history curve
     uses the raw index instead. The 50-day and 1-year windows are
     left as rebased %: neither typically spans enough orders of
     magnitude for log scale to add anything over linear, so forcing
     it there would be a manual-toggle chore for no analytical gain.
     The most recent day is labeled with the time of the run since it
     reflects the latest fetched price, not a settled close.

  CHART LAYOUT: all charts (both Top10 equity curve charts + every
  per-stock chart) are anchored together in a single stacked block at
  the very top of the sheet, above all text and data tables. Each
  chart's underlying DATA TABLE stays exactly where it always was
  (equity tables, then each ranked stock's own labeled data block) --
  only the floating chart objects themselves are grouped together.

  CHART RELIABILITY: chart-creation requests are sent to the Sheets
  API in small batches with quota-aware retries. If a batch still
  fails after retries, each chart in that batch is retried
  individually (rather than the whole batch being silently dropped),
  and anything that still can't be added is named explicitly in the
  run log at the end -- so "a few charts missing" is now always
  visible and diagnosable instead of a silent, unlabeled gap.

  RS ACCELERATION OVERLAY (informational only -- does NOT affect
  ranking, entry, or exit logic anywhere in this script):
     Alongside the primary 3-12M blended RS Score (which alone drives
     ranking/Top N selection), each stock also gets a short-window
     RS_ACCEL_WINDOW (20 trading day, ~1 month) RS score and its
     acceleration (today's 20d score minus the 20d score from
     RS_ACCEL_WINDOW days ago). This is deliberately NOT used to rank
     or select stocks: 20-day-only momentum falls inside the
     well-documented short-term reversal window (Jegadeesh 1990), so
     ranking on it directly would systematically chase overextended
     names and shorten holding periods -- the opposite of what past
     tradebook analysis showed works (15-day+ holds net positive,
     sub-14-day holds net negative). Instead these two numbers are
     written as extra, uncharted audit columns on the ranking table
     and on each Top 50 stock's data block, purely so a name's
     short-term thrust or decay can be eyeballed alongside its
     long-term RS rank -- e.g. spotting early distribution in a
     still-top-10 name before it actually falls out of the blended
     rank. Nothing downstream (Top N cut, equity curve, charts'
     series count) reacts to these values.

  TWO-UNIVERSE RUN: the UNIVERSES list in the config runs the whole
  pipeline once per universe file (universe/trend_template.csv, then universe/total_market.csv). Each
  universe is written to its OWN worksheet tab in the same Google
  Sheet, and its own set of CSV files (tagged with the universe tag
  so the two runs never overwrite each other). The benchmark is
  downloaded once and shared. If one universe fails, the other still
  runs, and the failure is listed in the final summary.

This is a screener, not a trading system.
"""

import os
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
import gspread
from sheet_tabs import *  # noqa: F401,F403  (tab names + migrate_tabs)
from google.oauth2.service_account import Credentials


# ============================================================
# CONFIGURATION
# ============================================================

BENCHMARK = "^CRSLDX"
BENCHMARK_FALLBACK = "^NSEI"

# Universes to run, in order. Each entry:
#   file      -> CSV with the symbols (column 'symbol'/'ticker'/'name'/
#                'code', else the first column is used)
#   label     -> display name used in titles/banners
#   worksheet -> Google Sheets tab name for this universe
#   tag       -> short tag used in output CSV filenames
# NOTE: on Linux / GitHub Actions filenames are case-sensitive, so
# "code.csv" and "CODE.csv" are different files.
UNIVERSES = [
    {
        "file": "universe/trend_template.csv",
        "label": "Trend Template",
        "worksheet": TT_TOP50,
        "tag": "TrendTemplate",
    },
    {
        "file": "universe/total_market.csv",
        "label": "Total Market",
        "worksheet": TM_TOP50,
        "tag": "TotalMarket",
    },
]

# Pause between universes (seconds) so the second sheet write doesn't
# land in the same Google Sheets quota window as the first.
UNIVERSE_PAUSE_SECONDS = 20

DOWNLOAD_YEARS = 3  # bumped from 2: RS_12M lookback (252d) + 200-day SMA
                     # warmup + 50-day display window needs ~500+ trading
                     # days of buffer before the equity curve is stable

MIN_PRICE = 20
MIN_AVG_VOLUME = 100_000
VOLUME_LOOKBACK = 20

RS_3M, RS_6M, RS_9M, RS_12M = 63, 126, 189, 252
RS_WEIGHTS = (0.40, 0.20, 0.20, 0.20)

# Short-window RS score + acceleration -- informational/audit only,
# see module docstring. Deliberately NOT part of RS_WEIGHTS / the
# ranking formula, and NOT read anywhere in build_ranking()'s sort.
RS_ACCEL_WINDOW = 20

TOP_N = 100
RS_LINE_WINDOW = 50

# Rank threshold used to color the price line (green inside, blue outside)
TOP10_N = 10

# Chart colors (Google Sheets Color proto: 0-1 floats)
GREEN_COLOR = {"red": 0.20, "green": 0.65, "blue": 0.33}   # in Top 10
BLUE_COLOR = {"red": 0.26, "green": 0.52, "blue": 0.96}    # outside Top 10
SERIES_COLORS = [GREEN_COLOR, BLUE_COLOR]

# RS rank trend line, overlaid on the same per-stock chart as price on
# a secondary (right) axis. Charted as an RS PERCENTILE (IBD-style):
# each day's raw rank is rescaled against that day's full eligible
# universe size so Rank 1 (strongest) = RS_PERCENTILE_BEST and the
# weakest eligible stock that day = RS_PERCENTILE_WORST, linearly in
# between. RISING = strengthening RS, FALLING = weakening RS -- no
# sign-flip needed, unlike raw rank. The true positive rank number is
# still written next to it (uncharted) for audit.
RANK_LINE_COLOR = {"red": 0.55, "green": 0.15, "blue": 0.75}  # purple
RS_PERCENTILE_BEST = 99   # Rank 1 (strongest) maps to this percentile
RS_PERCENTILE_WORST = 1   # weakest eligible stock that day maps to this

# Top 10 RS equal-weight equity curve (regime/timing overlay)
EQUITY_SMA_PERIODS = (20, 50, 200)
EQUITY_1Y_WINDOW = 252  # second equity curve: last ~1 trading year, same metrics/SMAs

# Equity curve is now a bold, highly-saturated color plotted at a much
# heavier line width (see EQUITY_LINE_WIDTH / EQUITY_SERIES_WIDTHS
# below) than the SMAs/RS overlay, and the SMAs + Avg RS line are
# switched to a dashed style -- so the actual "is money being made"
# line reads instantly instead of blending into the regime/overlay
# lines around it.
EQUITY_COLOR = {"red": 0.05, "green": 0.05, "blue": 0.05}        # equity curve (bold black)
EQUITY_SMA20_COLOR = {"red": 0.20, "green": 0.60, "blue": 0.86}  # 20 SMA (blue)
EQUITY_SMA50_COLOR = {"red": 0.95, "green": 0.60, "blue": 0.10}  # 50 SMA (orange)
EQUITY_SMA200_COLOR = {"red": 0.80, "green": 0.10, "blue": 0.10}  # 200 SMA (red - de-risk trigger)
EQUITY_SERIES_COLORS = [
    EQUITY_COLOR, EQUITY_SMA20_COLOR, EQUITY_SMA50_COLOR, EQUITY_SMA200_COLOR
]

# Line widths + styles: the equity curve gets a thick solid line so it
# visually dominates; SMAs get a thinner dashed line so they read as
# "reference/overlay" rather than competing with the equity curve for
# attention. Order matches EQUITY_SERIES_COLORS (equity, sma20, sma50,
# sma200).
EQUITY_LINE_WIDTH = 5
SMA_LINE_WIDTH = 2
EQUITY_SERIES_WIDTHS = [EQUITY_LINE_WIDTH, SMA_LINE_WIDTH, SMA_LINE_WIDTH, SMA_LINE_WIDTH]
EQUITY_SERIES_STYLES = ["SOLID", "MEDIUM_DASHED", "MEDIUM_DASHED", "MEDIUM_DASHED"]

# Avg RS Score of the Top 10 basket, overlaid on both equity curve
# charts on a secondary (right) axis. Unlike the equity curve/SMAs
# (which are all rebased to 0% at day 1 of their own window on the
# 50-day/1-year charts), this is plotted as the RAW RS score (%) of
# that day's Top 10 basket -- it answers a different question ("is
# the leading basket's momentum strengthening or weakening?") from
# the equity curve ("is money actually being made holding it?"), so
# rebasing it would blur that distinction rather than clarify it.
# Kept thin + dashed like the SMAs so it reads as a secondary overlay,
# never competing visually with the bold solid equity curve.
AVG_RS_COLOR = {"red": 0.0, "green": 0.55, "blue": 0.55}  # teal
AVG_RS_LINE_WIDTH = 2
AVG_RS_LINE_STYLE = "MEDIUM_DASHED"

# All charts are stacked together at the top of the sheet, above every
# text/data row. This is the vertical gap (in grid rows) between one
# chart's anchor and the next, so consecutively-anchored charts (each
# rendered at a fixed 400px height) don't visually overlap each other
# at default Google Sheets row height (~21px). 20 rows * ~21px =~ 420px,
# comfortably clearing a 400px-tall chart.
CHART_ROW_SPACING = 20
CHART_ZONE_BUFFER_ROWS = 2  # small gap after the last chart before text starts

# Chart batch-creation tuning. Smaller batches + a pause between them
# reduce the odds of hitting a burst rate limit that kills an entire
# batch of charts at once; batches that still fail get retried chart
# by chart so one bad request can't take a whole batch down with it.
CHART_BATCH_SIZE = 5
CHART_BATCH_PAUSE_SECONDS = 2

SHEET_ID_ENV = "SHEET_ID"
CREDS_ENV = "GOOGLE_CREDENTIALS"

# If the most recent available bar is TODAY and the market is still live,
# yfinance's "Close" for today is a moving intraday price, not a settled
# close -- re-running the script minutes apart can return a different
# live price each time, which reshuffles every stock's RS score (and the
# liquidity filter's avg volume) and changes who's in the Top N.
# STRICT_SETTLED_CLOSE = True would freeze ranking to yesterday's settled
# close for run-to-run reproducibility. Set to False (default) to always
# rank off the latest available price, including today's live intraday
# tick -- you'll see today's move reflected immediately, at the cost of
# the Top N list potentially shifting slightly if you re-run minutes apart.
STRICT_SETTLED_CLOSE = False


# ============================================================
# DATE / SERIES HELPERS
# ============================================================

def normalize_dates(index):
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def normalize_series_index(series):
    s = series.copy()
    s.index = normalize_dates(s.index)
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_tickers(stocks_file):
    if not os.path.exists(stocks_file):
        raise FileNotFoundError(f"Could not find {stocks_file}")

    df = pd.read_csv(stocks_file)

    cols = {str(c).strip().lower(): c for c in df.columns}
    for key in ("symbol", "ticker", "name", "code"):
        if key in cols:
            col = cols[key]
            break
    else:
        col = df.columns[0]   # fallback: first column

    symbols = df[col].dropna().astype(str).str.strip().str.upper().tolist()
    symbols = [s for s in symbols if s and s.lower() != "symbol"]

    output = [s if s.endswith(".NS") else s + ".NS" for s in symbols]
    return list(dict.fromkeys(output))


def clean_price_series(close, max_move=0.30):
    close = normalize_series_index(close)
    bad = close.pct_change().abs() > max_move
    n_bad = int(bad.sum())

    if n_bad == 0:
        return close, 0

    cleaned = close.copy()
    for idx in close.index[bad]:
        pos = cleaned.index.get_loc(idx)
        if pos > 0:
            cleaned.iloc[pos] = cleaned.iloc[pos - 1]

    return cleaned, n_bad


# ============================================================
# BENCHMARK
# ============================================================

def download_benchmark():
    download_start = (
        pd.Timestamp.today() -
        pd.DateOffset(years=DOWNLOAD_YEARS)
    ).strftime("%Y-%m-%d")

    print(f"\nBenchmark download: {download_start} -> LATEST")

    for ticker in (BENCHMARK, BENCHMARK_FALLBACK):
        try:
            data = yf.download(
                ticker,
                start=download_start,
                interval="1d",
                auto_adjust=True,
                progress=False
            )

            if data.empty:
                continue

            close = data["Close"]

            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]

            close = close.dropna().sort_index()

            if close.empty:
                continue

            close, n_bad = clean_price_series(close)

            if n_bad:
                print(f"Benchmark {ticker}: repaired {n_bad} points")

            print(f"Benchmark loaded: {ticker}")
            return close

        except Exception as e:
            print(f"Benchmark {ticker} failed: {e}")

    raise RuntimeError("Could not download benchmark data.")


# ============================================================
# STOCK SIGNAL CALCULATION
# ============================================================

def compute_stock_data(close, volume):
    close = normalize_series_index(close)
    volume = normalize_series_index(volume)

    if len(close) < RS_12M + 20:
        return None

    avg_volume = volume.rolling(VOLUME_LOOKBACK).mean()
    liquid = (
        (close > MIN_PRICE) &
        (avg_volume > MIN_AVG_VOLUME)
    )

    w3, w6, w9, w12 = RS_WEIGHTS

    rs_score = (
        w3 * (close / close.shift(RS_3M) - 1)
        + w6 * (close / close.shift(RS_6M) - 1)
        + w9 * (close / close.shift(RS_9M) - 1)
        + w12 * (close / close.shift(RS_12M) - 1)
    ) * 100

    # Short-window (20d) RS score + its own acceleration, for audit
    # only -- see module docstring. NOT part of rs_score, NOT used
    # anywhere in build_ranking()'s sort key.
    rs_score_20d = (
        close / close.shift(RS_ACCEL_WINDOW) - 1
    ) * 100
    rs_accel_20d = rs_score_20d - rs_score_20d.shift(RS_ACCEL_WINDOW)

    result = pd.DataFrame({
        "price": close,
        "avg_volume": avg_volume,
        "liquid": liquid,
        "rs_score": rs_score,
        "rs_score_20d": rs_score_20d,
        "rs_accel_20d": rs_accel_20d,
    })

    result.index = normalize_dates(result.index)

    return result


def get_row(df, date):
    date = pd.Timestamp(date).normalize()

    if date not in df.index:
        return None

    row = df.loc[date]

    return row.iloc[-1] if isinstance(row, pd.DataFrame) else row


def build_ranking(all_stocks, date):
    ranking = []

    for symbol, df in all_stocks.items():
        row = get_row(df, date)

        if row is None:
            continue

        rs = row["rs_score"]

        if pd.isna(rs) or not bool(row["liquid"]):
            continue

        price = row["price"]

        if pd.isna(price) or float(price) <= 0:
            continue

        avg_vol = row["avg_volume"]

        # Audit-only fields, not used for sorting/eligibility -- see
        # module docstring.
        rs_20d = row.get("rs_score_20d")
        rs_accel = row.get("rs_accel_20d")

        ranking.append((
            symbol,
            float(rs),
            float(price),
            float(avg_vol) if not pd.isna(avg_vol) else 0.0,
            float(rs_20d) if rs_20d is not None and not pd.isna(rs_20d) else np.nan,
            float(rs_accel) if rs_accel is not None and not pd.isna(rs_accel) else np.nan,
        ))

    # Sort key is rs_score ONLY (index 1) -- the primary 3-12M blend.
    # rs_20d / rs_accel ride along as extra columns and never touch
    # ranking order.
    ranking.sort(key=lambda x: x[1], reverse=True)

    return ranking


def compute_daily_rank_maps(all_stocks, trading_days_window, top_n_for_avg_rs=TOP10_N):
    """
    For every date in the window, rank the full eligible universe and
    return {date: {symbol: rank}} (rank 1 = strongest that day). A
    symbol absent from a given day's map was not eligible that day
    (illiquid / below price floor / insufficient history).

    This is the single source of truth used to color-split each
    stock's price line (green inside Top N, blue outside), print the
    raw daily rank next to the data, drive the RS percentile line, and
    drive the Top10 equity curve.

    Also returns a second dict, {date: avg_rs_score}, the mean
    RS Score of that day's Top `top_n_for_avg_rs` basket (NaN if fewer
    than that many stocks were eligible that day) -- computed in the
    same per-day ranking pass rather than re-ranking the universe a
    second time.
    """
    rank_maps = {}
    avg_rs_by_day = {}

    for d in trading_days_window:
        ranking = build_ranking(all_stocks, d)

        rank_maps[d] = {
            sym: i + 1
            for i, row in enumerate(ranking)
            for sym in [row[0]]
        }

        top_slice = ranking[:top_n_for_avg_rs]
        if len(top_slice) == top_n_for_avg_rs:
            avg_rs_by_day[d] = float(
                np.mean([row[1] for row in top_slice])
            )
        else:
            avg_rs_by_day[d] = np.nan

    avg_rs_series = pd.Series(avg_rs_by_day, dtype=float).sort_index()

    return rank_maps, avg_rs_series


def compute_top10_equity_curve(all_stocks, rank_maps, full_calendar, top_n=10):
    """
    Equal-weight, daily-rebalanced cumulative return index for the
    Top N RS-ranked stocks, using each day's rank as of the PRIOR
    trading day (no lookahead). Base = 100 on the first day a full
    Top N portfolio can be formed.

    This is a regime/timing overlay, not a real backtest: no
    transaction costs, slippage, or entry/exit buffers are modeled,
    and a day only counts if a full Top N can be formed from the
    previous day's ranking.
    """
    daily_returns = {}

    for i in range(1, len(full_calendar)):
        prev_day = full_calendar[i - 1]
        day = full_calendar[i]

        prev_ranks = rank_maps.get(prev_day)
        if not prev_ranks:
            continue

        top_syms = [sym for sym, r in prev_ranks.items() if r <= top_n]
        if len(top_syms) < top_n:
            continue

        day_returns = []
        for sym in top_syms:
            df = all_stocks.get(sym)
            if df is None or prev_day not in df.index or day not in df.index:
                continue

            p_prev = df.at[prev_day, "price"]
            p_curr = df.at[day, "price"]

            if pd.isna(p_prev) or pd.isna(p_curr) or p_prev <= 0:
                continue

            day_returns.append(p_curr / p_prev - 1)

        if not day_returns:
            continue

        daily_returns[day] = float(np.mean(day_returns))

    if not daily_returns:
        return pd.Series(dtype=float)

    ret_series = pd.Series(daily_returns).sort_index()
    return 100.0 * (1.0 + ret_series).cumprod()


def build_top10_equity_table(
    equity_index,
    trading_days_window,
    avg_rs_series=None,
    include_sma=True,
    rebase_pct=True
):
    """
    Slice the Top N equity curve (and, when `include_sma` is True, its
    20/50/200 SMA, computed on the FULL curve so the SMAs are properly
    warmed up) down to the display window.

    `rebase_pct=True` (default -- used for the 50-day and 1-year
    windows) rebases everything to 0% at the window's first day.
    Rebasing is a simple division by a positive constant, so it
    preserves exactly where the equity curve crosses each SMA -- it's
    purely a display transform. The resulting series can go negative
    on a drawdown.

    `rebase_pct=False` (used for the full-history window) skips that
    transform entirely and returns the RAW equity index level (and
    raw SMA levels) instead -- strictly positive by construction
    (equity_index is a cumprod of (1+return), so it never hits zero
    short of a -100% day), which makes it safe to view on a log axis.
    Google Sheets' log-scale option is a manual Chart Editor toggle
    that can't be set via the API and doesn't survive this script
    deleting/rebuilding the chart on each run -- see module docstring.
    A rebased % series is NOT log-safe (log is undefined at/below
    zero, and rebased % dips negative on any drawdown), which is why
    the two modes aren't just a cosmetic choice.

    `include_sma=False` skips the SMA columns entirely and returns
    just the raw equity curve (plus the avg RS overlay, if given) --
    used for the 50-day window, where the 20/50/200-day SMAs barely
    fit (or don't fit at all) inside the display window and aren't a
    meaningful regime signal there.

    If `avg_rs_series` is given, its values are sliced to the same
    window and attached as `avg_rs_score_top10` -- the RAW (not
    rebased) mean RS Score of that day's Top N basket, since it's a
    momentum-strength reading, not a return, and rebasing it would
    misrepresent it as one. This column is never affected by
    `rebase_pct`.
    """
    if equity_index.empty:
        return None

    window_equity = equity_index.reindex(trading_days_window)

    if window_equity.dropna().empty:
        return None

    base = window_equity.dropna().iloc[0]
    if pd.isna(base) or base <= 0:
        return None

    def transform(s):
        return (s / base - 1) * 100 if rebase_pct else s

    equity_col_name = "top10_equity_pct" if rebase_pct else "top10_equity_index"

    sma_cols = {}
    if include_sma:
        for period in EQUITY_SMA_PERIODS:
            sma = equity_index.rolling(period).mean().reindex(trading_days_window)
            col_name = f"sma{period}_pct" if rebase_pct else f"sma{period}_index"
            sma_cols[col_name] = transform(sma).round(3).values

    table = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in trading_days_window],
        equity_col_name: transform(window_equity).round(3).values,
        **sma_cols,
    })

    if avg_rs_series is not None:
        table["avg_rs_score_top10"] = (
            avg_rs_series.reindex(trading_days_window).round(2).values
        )

    return table


def split_by_rank(values, flags):
    """
    Split a single series into two parallel series based on a boolean
    flag per point: `in_flag` values go to `top`, everything else goes
    to `other`. At every day the flag flips, the boundary point is
    duplicated into both arrays so the two color segments meet at the
    same x-position instead of leaving a visual gap in the line.
    """
    n = len(values)
    top = [np.nan] * n
    other = [np.nan] * n

    for i in range(n):
        if flags[i]:
            top[i] = values[i]
        else:
            other[i] = values[i]

    for i in range(1, n):
        if flags[i] != flags[i - 1]:
            if flags[i]:
                # entering Top N at i -> extend the green segment back to i-1
                top[i - 1] = values[i - 1]
            else:
                # exiting Top N at i -> extend the blue segment back to i-1
                other[i - 1] = values[i - 1]

    return top, other


# ============================================================
# PRICE
# ============================================================

def build_stock_series(
    all_stocks,
    symbol,
    trading_days_window,
    rank_maps
):
    """
    Returns (dataframe, note). note is None on a clean run, or a short
    string on success noting how many no-trade/circuit days were
    carried forward -- purely informational, not a skip. dataframe is
    only None when the stock is genuinely unplottable (see below).

    No completeness threshold: a stock in upper/lower circuit has
    genuine no-trade days (it's still bought/sold at the circuit
    price pre-open, it just doesn't print a new trade), and a listing
    or data gap is handled the same way real trading desks handle a
    frozen quote -- carry the last available price forward until a
    new trade prints. Leading gaps (e.g. stock listed a few days into
    the window) are back-filled from the first available price so day
    1 of the window is never NaN.

    A stock is only skipped if it has NO valid (positive) price
    anywhere in the window -- i.e. there is nothing to carry forward
    or back, so nothing meaningful can be charted.

    PRICE % is rebased to 0% at day 1 of trading_days_window.

    The daily RS rank is also returned as two columns: `rank_percentile`
    (the CHARTED value -- that day's rank rescaled against that day's
    full eligible-universe size, RS_PERCENTILE_BEST for Rank 1 down to
    RS_PERCENTILE_WORST for the weakest eligible stock that day, so a
    rising line reads as strengthening RS and a falling line reads as
    weakening RS) and `daily_rank` (the raw, uncharted, positive rank
    number for audit against the chart).

    Two further uncharted audit columns are appended: `rs_score_20d`
    and `rs_accel_20d` (today's value only, not a daily series --
    see module docstring). These are for eyeballing short-term
    thrust/decay next to the long-term rank and do not affect the
    chart, the price split, or any ranking/selection logic.
    """
    df = all_stocks[symbol]

    prices_raw = df["price"].reindex(trading_days_window)
    # Treat non-positive prices as missing too, so a bad tick (0 or
    # negative) gets carried over the same way a no-trade day does,
    # rather than corrupting the % change math.
    prices_raw = prices_raw.where(prices_raw > 0)

    n_filled = int(prices_raw.isna().sum())
    prices = prices_raw.ffill().bfill()

    if prices.isna().all():
        return None, "no valid (positive) price data anywhere in the window"

    price_base = prices.iloc[0]
    price_pct = (prices / price_base - 1) * 100

    # Daily rank (None = not eligible that day) and the Top-N flag
    # derived directly from it -- this is what drives the green/blue
    # split, and the raw rank is also written out as its own column
    # so the split can be visually checked against real numbers.
    daily_ranks = [
        rank_maps.get(d, {}).get(symbol)
        for d in trading_days_window
    ]

    flags = [
        (r is not None and r <= TOP10_N)
        for r in daily_ranks
    ]

    top_vals, other_vals = split_by_rank(price_pct.values, flags)

    rank_col = [
        float(r) if r is not None else np.nan
        for r in daily_ranks
    ]

    # Charted RS percentile: that day's rank rescaled against that
    # day's full eligible-universe size (len of that day's rank map),
    # not the fixed TOP_N -- so the scale is honest about how big the
    # actual eligible field was that day. Rank 1 -> RS_PERCENTILE_BEST,
    # weakest eligible stock that day -> RS_PERCENTILE_WORST, linear
    # in between. A universe of 1 (degenerate) maps to BEST.
    universe_sizes = [
        len(rank_maps.get(d, {}))
        for d in trading_days_window
    ]

    def rank_to_percentile(r, n):
        if r is None or n <= 0:
            return np.nan
        if n <= 1:
            return float(RS_PERCENTILE_BEST)
        return RS_PERCENTILE_WORST + (
            RS_PERCENTILE_BEST - RS_PERCENTILE_WORST
        ) * (n - r) / (n - 1)

    pct_col = [
        rank_to_percentile(r, n)
        for r, n in zip(daily_ranks, universe_sizes)
    ]

    result = pd.DataFrame({
        "date": [
            d.strftime("%Y-%m-%d")
            for d in trading_days_window
        ],
        "price_pct_top10": np.round(np.array(top_vals, dtype=float), 3),
        "price_pct_other": np.round(np.array(other_vals, dtype=float), 3),
        "rank_percentile": np.round(np.array(pct_col, dtype=float), 2),
        "daily_rank": rank_col,
    })

    # Audit-only, latest-value columns (not a daily series -- constant
    # down the column) so the short-term thrust/decay reading sits
    # next to the chart data without needing a second chart series.
    latest_row = df.reindex(trading_days_window).iloc[-1]
    result["rs_score_20d"] = round(
        float(latest_row["rs_score_20d"]), 2
    ) if not pd.isna(latest_row.get("rs_score_20d", np.nan)) else np.nan
    result["rs_accel_20d"] = round(
        float(latest_row["rs_accel_20d"]), 2
    ) if not pd.isna(latest_row.get("rs_accel_20d", np.nan)) else np.nan

    fill_note = f"{n_filled} no-trade/bad-tick day(s) carried forward" if n_filled else None

    return result, fill_note


# ============================================================
# GOOGLE SHEETS
# ============================================================

def sanitize_for_sheets(df):
    if df.empty:
        return df

    clean = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return clean.where(pd.notnull(clean), "")


def get_or_create_worksheet(
    sh,
    title,
    rows=1000,
    cols=16
):
    try:
        return sh.worksheet(title)

    except gspread.WorksheetNotFound:
        pass

    try:
        return sh.add_worksheet(
            title=title,
            rows=rows,
            cols=cols
        )

    except gspread.exceptions.APIError as e:
        if "already exists" in str(e):
            return sh.worksheet(title)
        raise


def remove_existing_charts(sh, sheet_id):
    try:
        meta = sh.fetch_sheet_metadata()

        requests = [
            {
                "deleteEmbeddedObject": {
                    "objectId": chart["chartId"]
                }
            }
            for sheet in meta.get("sheets", [])
            if sheet["properties"]["sheetId"] == sheet_id
            for chart in sheet.get("charts", [])
        ]

        if requests:
            sh.batch_update({"requests": requests})
            print(f"Removed {len(requests)} existing chart(s).")

    except Exception as e:
        print(
            "Could not check/remove existing charts "
            f"(non-fatal): {e}"
        )


def make_stock_chart(
    sheet_id,
    title,
    header_row_0idx,
    n_rows,
    anchor_row,
    data_col_start,
    n_series,
    colors,
    series_axes=None,
    series_widths=None,
    series_line_styles=None,
    left_axis_title="% Change from Day 1 (Base = 0)",
    right_axis_title=None
):
    """
    `header_row_0idx`/`n_rows` locate the chart's SOURCE DATA (which
    stays wherever that stock's/equity's labeled data block lives in
    the sheet). `anchor_row` is purely the floating chart object's
    on-screen position and is independent of the data location -- this
    is what lets every chart be stacked together at the top of the
    sheet while each data table stays put further down.

    `series_axes`, if given, is a list of "LEFT_AXIS"/"RIGHT_AXIS" the
    same length as `colors`, letting a series with an unrelated scale
    (e.g. a series with a very different range from the others) get
    its own right
    axis instead of being squashed flat against the left-axis series.
    Defaults to all LEFT_AXIS (previous single-axis behavior) when
    omitted, so existing callers (the equity curve chart) are unaffected.

    `series_widths` / `series_line_styles`, if given, are lists (same
    length as `colors`) of per-series pixel width and Sheets line-style
    string ("SOLID", "MEDIUM_DASHED", etc). Used so a primary series
    (e.g. the equity curve) can be drawn bold/solid while secondary
    overlay series (SMAs, RS trend lines) are drawn thin/dashed and
    don't visually compete with it. Defaults to width=2/SOLID for every
    series when omitted, preserving previous behavior for existing
    callers.
    """
    data_end_row = header_row_0idx + 1 + n_rows

    if series_axes is None:
        series_axes = ["LEFT_AXIS"] * n_series

    if series_widths is None:
        series_widths = [2] * n_series

    if series_line_styles is None:
        series_line_styles = ["SOLID"] * n_series

    uses_right_axis = "RIGHT_AXIS" in series_axes

    def series(col_index, color, target_axis, width, line_style):
        return {
            "series": {
                "sourceRange": {
                    "sources": [{
                        "sheetId": sheet_id,
                        "startRowIndex": header_row_0idx,
                        "endRowIndex": data_end_row,
                        "startColumnIndex": col_index,
                        "endColumnIndex": col_index + 1,
                    }]
                }
            },
            "targetAxis": target_axis,
            "color": color,
            "colorStyle": {"rgbColor": color},
            "lineStyle": {
                "width": width,
                "type": line_style
            },
            "pointStyle": {
                "size": 3 if line_style == "SOLID" else 0,
                "shape": "CIRCLE"
            },
        }

    axis_defs = [
        {
            "position": "BOTTOM_AXIS",
            "title": "Date"
        },
        {
            "position": "LEFT_AXIS",
            "title": left_axis_title
        },
    ]

    if uses_right_axis:
        axis_defs.append({
            "position": "RIGHT_AXIS",
            "title": right_axis_title or "Secondary axis"
        })

    return {
        "addChart": {
            "chart": {
                "spec": {
                    "title": title,
                    "basicChart": {
                        "chartType": "LINE",
                        "legendPosition": "BOTTOM_LEGEND",
                        "axis": axis_defs,
                        "domains": [{
                            "domain": {
                                "sourceRange": {
                                    "sources": [{
                                        "sheetId": sheet_id,
                                        "startRowIndex":
                                            header_row_0idx,
                                        "endRowIndex":
                                            data_end_row,
                                        "startColumnIndex":
                                            data_col_start,
                                        "endColumnIndex":
                                            data_col_start + 1,
                                    }]
                                }
                            }
                        }],
                        "series": [
                            series(
                                data_col_start + 1 + i,
                                colors[i],
                                series_axes[i],
                                series_widths[i],
                                series_line_styles[i]
                            )
                            for i in range(n_series)
                        ],
                    },
                },
                "position": {
                    "overlayPosition": {
                        "anchorCell": {
                            "sheetId": sheet_id,
                            "rowIndex": anchor_row,
                            "columnIndex": 0,
                        },
                        "widthPixels": 850,
                        "heightPixels": 400,
                    }
                },
            }
        }
    }


def call_with_quota_retry(
    fn,
    label,
    max_retries=6,
    initial_wait_seconds=15
):
    for attempt in range(max_retries):
        try:
            return fn()

        except Exception as e:
            is_quota = (
                "429" in str(e)
                or "Quota exceeded" in str(e)
            )

            if not is_quota or attempt == max_retries - 1:
                print(f"{label} failed: {e}")
                raise

            wait = initial_wait_seconds * (2 ** attempt)

            print(
                f"Google quota hit on {label}. "
                f"Waiting {wait}s before retry..."
            )

            time.sleep(wait)


def add_charts_robust(sh, chart_requests, chart_labels, chunk=CHART_BATCH_SIZE):
    """
    Sends addChart requests in small batches with quota-aware retries.
    A batch that still fails after retries is NOT just skipped: each
    chart inside it is retried individually, so one bad/rate-limited
    request can't silently take a whole batch of charts down with it.
    Anything that still can't be added after that is returned by name
    so the run log tells you exactly which charts are missing and why,
    instead of leaving you to notice a gap on the sheet.
    """
    total = len(chart_requests)
    if total == 0:
        return []

    added = 0
    failed = []

    for i in range(0, total, chunk):
        batch = chart_requests[i:i + chunk]
        labels = chart_labels[i:i + chunk]

        try:
            call_with_quota_retry(
                lambda b=batch: sh.batch_update({"requests": b}),
                label=f"chart batch {i + 1}-{i + len(batch)}"
            )
            added += len(batch)
            print(f"Added charts {i + 1}-{i + len(batch)} of {total}")

        except Exception as e:
            print(
                f"Chart batch {i + 1}-{i + len(batch)} failed after "
                f"retries ({e}); retrying charts individually..."
            )

            for req, lbl in zip(batch, labels):
                try:
                    call_with_quota_retry(
                        lambda r=req: sh.batch_update({"requests": [r]}),
                        label=f"chart retry: {lbl}",
                        max_retries=4,
                        initial_wait_seconds=10
                    )
                    added += 1
                    print(f"  Recovered chart: {lbl}")

                except Exception as e2:
                    failed.append(lbl)
                    detail = getattr(e2, "response", None)
                    if detail is not None:
                        try:
                            print(f"  FAILED chart: {lbl} -> {detail.text}")
                        except Exception:
                            print(f"  FAILED chart: {lbl} -> {e2!r}")
                    else:
                        print(f"  FAILED chart: {lbl} -> {e2}")

        time.sleep(CHART_BATCH_PAUSE_SECONDS)

    print(f"\nChart summary: {added}/{total} charts added.")
    if failed:
        print(f"Charts NOT added ({len(failed)}): {failed}")

    return failed


def col_letter(idx0):
    letters = ""
    idx = idx0

    while True:
        letters = (
            chr(ord("A") + idx % 26)
            + letters
        )

        idx = idx // 26 - 1

        if idx < 0:
            break

    return letters


def write_rows_in_chunks(
    ws,
    all_rows,
    chunk_size=1500,
    label="sheet write",
    start_col="A"
):
    total = len(all_rows)

    if total == 0:
        return

    for i in range(0, total, chunk_size):
        chunk = all_rows[i:i + chunk_size]
        row_start = i + 1

        call_with_quota_retry(
            lambda c=chunk, r=row_start:
                ws.update(
                    c,
                    f"{start_col}{r}"
                ),
            label=(
                f"{label} rows "
                f"{i}-{i + len(chunk)}"
            ),
        )

        print(
            f"Wrote {label}: "
            f"{min(i + chunk_size, total)}/{total} rows"
        )


def write_to_sheet(
    ranking_df,
    stock_series_list,
    skipped_symbols,
    as_of_date,
    equity_table_50d=None,
    equity_table_1y=None,
    equity_table_full=None,
    skip_reasons=None,
    universe_label="",
    worksheet_name="Screener - RS Top50",
    csv_tag=""
):
    sheet_id = os.environ.get(SHEET_ID_ENV)
    creds_json = os.environ.get(CREDS_ENV)

    csv_prefix_rank = f"RS_Top50_{csv_tag}_" if csv_tag else "RS_Top50_"
    csv_prefix_eq = f"RS_Top10_{csv_tag}_" if csv_tag else "RS_Top10_"

    if not sheet_id or not creds_json:
        print(
            "Missing SHEET_ID/GOOGLE_CREDENTIALS "
            "-- saving to CSV instead."
        )

        ranking_df.to_csv(
            f"{csv_prefix_rank}Ranking.csv",
            index=False
        )

        if equity_table_50d is not None:
            equity_table_50d.to_csv(
                f"{csv_prefix_eq}Equity_Curve_50d.csv",
                index=False
            )

        if equity_table_1y is not None:
            equity_table_1y.to_csv(
                f"{csv_prefix_eq}Equity_Curve_1y.csv",
                index=False
            )

        if equity_table_full is not None:
            equity_table_full.to_csv(
                f"{csv_prefix_eq}Equity_Curve_full.csv",
                index=False
            )

        for rank, symbol, df in stock_series_list:
            df.to_csv(
                f"{csv_prefix_rank}Stock_{rank:02d}_{symbol}.csv",
                index=False
            )

        return

    creds = Credentials.from_service_account_info(
        json.loads(creds_json),
        scopes=[
            "https://www.googleapis.com/auth/spreadsheets"
        ]
    )

    gc = gspread.authorize(creds)
    sh = gc.open_by_key(sheet_id)
    migrate_tabs(sh)

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M IST"
    )

    DATA_COL_START = 9

    block_height = RS_LINE_WINDOW + 4
    block_height_1y = EQUITY_1Y_WINDOW + 4
    # The full-history curve's length isn't a fixed constant (it's
    # bounded by however much data actually came back), so size its
    # row budget off the real table instead of a config constant.
    block_height_full = (
        len(equity_table_full) + 4
        if equity_table_full is not None else 0
    )

    # Number of chart objects that will be stacked together at the top
    # of the sheet: the three Top10 equity charts (if we have enough
    # history for each) plus one chart per charted stock.
    n_equity_chart_50d = 1 if equity_table_50d is not None else 0
    n_equity_chart_1y = 1 if equity_table_1y is not None else 0
    n_equity_chart_full = 1 if equity_table_full is not None else 0
    total_charts = (
        n_equity_chart_50d
        + n_equity_chart_1y
        + n_equity_chart_full
        + len(stock_series_list)
    )
    charts_zone_rows = (
        1                                # row 1 = "Last updated" timestamp (A1)
        + total_charts * CHART_ROW_SPACING
        + CHART_ZONE_BUFFER_ROWS
    )

    n_rows_needed = (
        charts_zone_rows
        + 3
        + len(ranking_df)
        + 3
        + block_height
        + block_height_1y
        + block_height_full
        + len(stock_series_list) * block_height
        + 20
    )

    n_cols_needed = DATA_COL_START + 6 + 2

    ws = call_with_quota_retry(
        lambda: get_or_create_worksheet(
            sh,
            worksheet_name,
            rows=n_rows_needed,
            cols=n_cols_needed
        ),
        label="get_or_create_worksheet"
    )

    if (
        ws.row_count < n_rows_needed
        or ws.col_count < n_cols_needed
    ):
        call_with_quota_retry(
            lambda: ws.resize(
                rows=max(
                    ws.row_count,
                    n_rows_needed
                ),
                cols=max(
                    ws.col_count,
                    n_cols_needed
                )
            ),
            label="resize"
        )

    call_with_quota_retry(
        lambda: remove_existing_charts(
            sh,
            ws.id
        ),
        label="remove_existing_charts"
    )

    call_with_quota_retry(
        lambda: ws.clear(),
        label="clear"
    )

    rows_left = []
    rows_right = []

    def add_row(left=None, right=None):
        rows_left.append(
            left if left is not None else []
        )

        rows_right.append(
            right if right is not None else []
        )

        return len(rows_left)

    # Reserve a blank zone at the very top of the sheet for the
    # stacked charts. All text/data content below is unchanged in
    # relative order -- it's simply pushed down by this many rows so
    # every chart can float above it as one grouped block.
    # A1 = run timestamp; charts start on row 2 so they don't cover it.
    add_row(left=[f"Last updated: {timestamp}"])
    for _ in range(charts_zone_rows - 1):
        add_row()

    next_chart_anchor_row = 1

    add_row(left=[
        f"RS TOP {TOP_N} SCREENER - {universe_label.upper()} | "
        f"run {timestamp} | "
        f"As of: {as_of_date} | "
        f"RS Formula: 40% 3M + 20% 6M + "
        f"20% 9M + 20% 12M Price Rate-of-Change | "
        f"Charts: Price % (GREEN = in Top {TOP10_N} by RS Score that "
        f"day, BLUE = outside Top {TOP10_N}, rebased to 0% at day 1 "
        f"of the {RS_LINE_WINDOW}-day window), plus a PURPLE RS "
        f"Percentile trend line on the right axis (Rank 1 -> "
        f"{RS_PERCENTILE_BEST}th %ile, weakest eligible stock that "
        f"day -> {RS_PERCENTILE_WORST}th %ile, scaled against that "
        f"day's actual eligible-universe size) so RISING = "
        f"strengthening RS and FALLING = weakening RS | "
        f"All charts are grouped together at the top of this sheet; "
        f"each chart's own data table is still labeled below | "
        f"'daily_rank' column shows the actual positive rank each day "
        f"(not charted) to audit the percentile line and the "
        f"green/blue price split | "
        f"'rs_score_20d'/'rs_accel_20d' columns (ranking table + "
        f"each stock block) are a {RS_ACCEL_WINDOW}-day short-term "
        f"RS reading + its own acceleration, for audit/early-warning "
        f"only -- NOT charted, NOT used anywhere in ranking, Top N "
        f"selection, or entry/exit | "
        f"Top {TOP10_N} RS Equal-Weight Equity Curve included three "
        f"times (daily rebalance, no costs): last {RS_LINE_WINDOW} "
        f"days (raw equity curve, rebased %, no SMA overlays), last "
        f"{EQUITY_1Y_WINDOW} days / 1 year (rebased %, with 20/50/200 "
        f"SMA overlays for regime timing), and the full downloaded "
        f"history / ~{DOWNLOAD_YEARS} years (RAW equity index level, "
        f"NOT rebased -- log-scale-safe; enable Log scale manually in "
        f"Customize > Vertical axis if you want it, since the API "
        f"can't set that and this chart is rebuilt every run -- also "
        f"with 20/50/200 SMA overlays, for the longest-range regime "
        f"view), plus a TEAL Avg RS Score line (right axis, raw/not "
        f"rebased) on all three showing whether the Top {TOP10_N} "
        f"basket's own momentum is strengthening or weakening. The "
        f"equity curve itself is drawn BOLD/SOLID (width "
        f"{EQUITY_LINE_WIDTH}); the SMAs and the teal Avg RS line are "
        f"drawn thin/DASHED so the actual return line never blends "
        f"into the overlays | "
        f"{len(stock_series_list)}/{TOP_N} stocks charted "
        f"({len(skipped_symbols)} truly unplottable: no valid price "
        f"data at all in window; circuit/no-trade days are carried "
        f"forward from last price, not skipped) | "
        f"Price filter > Rs.{MIN_PRICE} | "
        f"Liquidity > {MIN_AVG_VOLUME:,} "
        f"({VOLUME_LOOKBACK}D avg vol)"
    ])

    add_row()
    add_row(
        left=["Ranked Stocks (Rank 1 = Strongest RS)"]
    )

    ranking_clean = sanitize_for_sheets(
        ranking_df
    )

    add_row(
        left=list(ranking_clean.columns)
    )

    for r in ranking_clean.values.tolist():
        add_row(left=r)

    if skipped_symbols:
        skip_reasons = skip_reasons or {}
        detail = "; ".join(
            f"{sym} ({skip_reasons.get(sym, 'unknown reason')})"
            for sym in skipped_symbols
        )
        add_row(
            left=[
                "Skipped (no valid price data at all in window -- "
                "not a completeness/circuit issue, genuinely no data): "
                + detail
            ]
        )

    add_row()
    add_row()

    chart_requests = []
    chart_labels = []

    def add_equity_block(equity_table, window_label, window_days, log_scale_hint=False):
        nonlocal next_chart_anchor_row

        if equity_table is None:
            add_row(left=[
                f"Top {TOP10_N} RS Equity Curve ({window_label}): "
                f"skipped -- not enough history yet for a full "
                f"Top {TOP10_N} portfolio plus "
                f"{max(EQUITY_SMA_PERIODS)}-day SMA warmup."
            ])
            add_row()
            return

        # SMA columns are only present when the table was built with
        # include_sma=True (the 1-year and full-history windows); the
        # 50-day window is built with include_sma=False, so this
        # simply detects which kind of table we were handed and
        # adapts the legend/chart. Column names differ by whether the
        # table is rebased-% (sma{p}_pct) or raw-index (sma{p}_index).
        has_sma = any(
            f"sma{period}_pct" in equity_table.columns
            or f"sma{period}_index" in equity_table.columns
            for period in EQUITY_SMA_PERIODS
        )

        sma_legend = (
            "Black (BOLD) = equity curve, Blue (dashed) = 20 SMA, "
            "Orange (dashed) = 50 SMA, Red (dashed) = 200 SMA -- "
            "equity below the red 200 SMA is the classic cue to "
            "consider de-risking to cash | "
            if has_sma
            else "Black (BOLD) = equity curve (no SMA overlays on this window) | "
        )

        log_note = (
            "Plotted as RAW equity index (base=100, always positive) "
            "instead of rebased %% change, so it's safe to view on a "
            "log axis -- Sheets' Log scale toggle is UI-only (can't "
            "be set via the API) and this chart is rebuilt every run, "
            "so manually check Customize > Vertical axis > Log scale "
            "after each run if you want it. | "
            if log_scale_hint else ""
        )

        add_row(left=[
            f"Top {TOP10_N} RS Equal-Weight Equity Curve "
            f"({window_label}, Daily Rebalance, No Costs) | "
            f"{log_note}"
            f"{sma_legend}"
            "Teal (dashed, right axis) = Avg RS Score of that day's "
            f"Top {TOP10_N} basket, RAW (not rebased) -- rising teal "
            "= the leading basket's momentum is strengthening, "
            "falling teal = it's weakening, independent of whether "
            "the equity curve itself is up or down that day"
        ])

        eq_header_row = add_row(
            right=list(equity_table.columns)
        )

        eq_header_row_0idx = eq_header_row - 1

        eq_table = equity_table.copy()

        last_idx = eq_table.index[-1]
        time_part = timestamp.split(" ", 1)[1] if " " in timestamp else timestamp
        eq_table.loc[last_idx, "date"] = (
            f"{eq_table.loc[last_idx, 'date']} (as of {time_part})"
        )

        eq_clean = sanitize_for_sheets(eq_table)

        for r in eq_clean.values.tolist():
            add_row(right=r)

        add_row()
        add_row()

        has_avg_rs = "avg_rs_score_top10" in eq_table.columns

        if has_sma:
            base_colors = EQUITY_SERIES_COLORS
            base_widths = EQUITY_SERIES_WIDTHS
            base_styles = EQUITY_SERIES_STYLES
            n_base_series = 4
        else:
            base_colors = [EQUITY_COLOR]
            base_widths = [EQUITY_LINE_WIDTH]
            base_styles = ["SOLID"]
            n_base_series = 1

        chart_title = (
            f"Top {TOP10_N} RS Equity Curve vs "
            f"20/50/200 SMA + Avg RS Score ({window_label})"
            if has_sma
            else f"Top {TOP10_N} RS Equity Curve + Avg RS Score ({window_label})"
        )

        left_axis_title = (
            "Equity Index Level (Base = 100) -- enable Log scale manually"
            if log_scale_hint else "% Change from Day 1 (Base = 0)"
        )

        chart_requests.append(
            make_stock_chart(
                ws.id,
                chart_title,
                eq_header_row_0idx,
                len(eq_table),
                anchor_row=next_chart_anchor_row,
                data_col_start=DATA_COL_START,
                n_series=(
                    n_base_series + 1 if has_avg_rs else n_base_series
                ),
                colors=(
                    base_colors + [AVG_RS_COLOR]
                    if has_avg_rs else base_colors
                ),
                series_axes=(
                    ["LEFT_AXIS"] * n_base_series + ["RIGHT_AXIS"]
                    if has_avg_rs else None
                ),
                series_widths=(
                    base_widths + [AVG_RS_LINE_WIDTH]
                    if has_avg_rs else base_widths
                ),
                series_line_styles=(
                    base_styles + [AVG_RS_LINE_STYLE]
                    if has_avg_rs else base_styles
                ),
                left_axis_title=left_axis_title,
                right_axis_title=(
                    f"Avg RS Score of Top {TOP10_N} Basket (%, raw)"
                    if has_avg_rs else None
                ),
            )
        )
        chart_labels.append(f"Equity curve ({window_label})")
        next_chart_anchor_row += CHART_ROW_SPACING

    add_equity_block(
        equity_table_50d,
        f"Last {RS_LINE_WINDOW} Days",
        RS_LINE_WINDOW
    )
    add_equity_block(
        equity_table_1y,
        f"Last {EQUITY_1Y_WINDOW} Days / 1 Year",
        EQUITY_1Y_WINDOW
    )
    add_equity_block(
        equity_table_full,
        f"Full History / ~{DOWNLOAD_YEARS} Years",
        len(equity_table_full) if equity_table_full is not None else 0,
        log_scale_hint=True
    )

    for rank, symbol, df in stock_series_list:
        add_row(
            left=[f"Rank {rank} - {symbol}"]
        )

        header_row = add_row(
            right=list(df.columns)
        )

        header_row_0idx = header_row - 1

        df_clean = sanitize_for_sheets(df)

        for r in df_clean.values.tolist():
            add_row(right=r)

        add_row()
        add_row()

        chart_requests.append(
            make_stock_chart(
                ws.id,
                (
                    f"Rank {rank} - {symbol}: "
                    f"Price % (green=Top{TOP10_N}/blue=outside) + "
                    f"RS Percentile trend (purple, right axis) "
                    f"(Last {RS_LINE_WINDOW} Days)"
                ),
                header_row_0idx,
                len(df),
                anchor_row=next_chart_anchor_row,
                data_col_start=DATA_COL_START,
                n_series=3,
                colors=SERIES_COLORS + [RANK_LINE_COLOR],
                series_axes=["LEFT_AXIS", "LEFT_AXIS", "RIGHT_AXIS"],
                left_axis_title="Price % Change from Day 1 (Base = 0)",
                right_axis_title=(
                    f"RS Percentile ({RS_PERCENTILE_BEST} = strongest / "
                    f"Rank 1, {RS_PERCENTILE_WORST} = weakest eligible "
                    "that day; see daily_rank col for actual rank)"
                ),
            )
        )
        chart_labels.append(f"Rank {rank} - {symbol}")
        next_chart_anchor_row += CHART_ROW_SPACING

    write_rows_in_chunks(
        ws,
        rows_left,
        chunk_size=1500,
        label="screener sheet (left)",
        start_col="A"
    )

    write_rows_in_chunks(
        ws,
        rows_right,
        chunk_size=1500,
        label="screener sheet (data, right)",
        start_col=col_letter(DATA_COL_START)
    )

    failed_charts = add_charts_robust(sh, chart_requests, chart_labels)

    print(
        f"\nScreener results written to "
        f"'{worksheet_name}' tab: "
        f"{len(ranking_df)} ranked stocks, "
        f"{len(chart_requests) - len(failed_charts)}/"
        f"{len(chart_requests)} charts added."
    )

    if failed_charts:
        print(
            "NOTE: the charts above could not be added after retries "
            "-- their data tables are still on the sheet, only the "
            "chart objects are missing. Re-running the script will "
            "attempt them again."
        )


# ============================================================
# ONE UNIVERSE RUN
# ============================================================

def run_universe(universe, bench_close):
    stocks_file = universe["file"]
    universe_label = universe["label"]
    worksheet_name = universe["worksheet"]
    csv_tag = universe["tag"]

    print()
    print("=" * 70)
    print(
        f"RS TOP {TOP_N} SCREENER ({universe_label}) -- "
        "INDIVIDUAL RS LINE + PRICE CHARTS"
    )
    print(f"Universe file  : {stocks_file}")
    print(f"Worksheet tab  : {worksheet_name}")
    print("=" * 70)

    print(
        "RS Formula     : "
        "40% 3M + 20% 6M + 20% 9M + 20% 12M "
        "Price Rate-of-Change"
    )

    print(
        "Ranking        : "
        "Full eligible universe, descending RS Score"
    )

    print(
        f"Output         : Top {TOP_N}, Rank 1 downward"
    )

    print(
        "Per-stock chart: Price % (green=Top"
        f"{TOP10_N}/blue=outside) + RS Percentile trend "
        f"(purple, right axis, {RS_PERCENTILE_WORST}-"
        f"{RS_PERCENTILE_BEST} scale), rebased to 0% at day 1, "
        f"last {RS_LINE_WINDOW} trading days"
    )

    print(
        f"Price filter   : > Rs.{MIN_PRICE}"
    )

    print(
        f"Liquidity      : "
        f"{VOLUME_LOOKBACK}D average volume "
        f"> {MIN_AVG_VOLUME:,}"
    )

    print("=" * 70)

    tickers = load_tickers(stocks_file)

    print(f"\nLoaded {len(tickers)} tickers from {stocks_file}.")

    all_stocks = {}
    total_bad_points = 0

    batch_size = 50

    download_start = (
        pd.Timestamp.today() -
        pd.DateOffset(years=DOWNLOAD_YEARS)
    ).strftime("%Y-%m-%d")

    for start in range(
        0,
        len(tickers),
        batch_size
    ):
        batch = tickers[
            start:start + batch_size
        ]

        print(
            f"\nDownloading "
            f"{start + 1}-"
            f"{start + len(batch)} "
            f"of {len(tickers)}"
        )

        try:
            data = yf.download(
                batch,
                start=download_start,
                interval="1d",
                auto_adjust=True,
                progress=False,
                group_by="ticker",
                threads=True
            )

        except Exception as e:
            print(f"Batch failed: {e}")
            continue

        for symbol in batch:
            try:
                if len(batch) == 1:
                    sdata = data

                else:
                    if not isinstance(
                        data.columns,
                        pd.MultiIndex
                    ):
                        continue

                    if (
                        symbol
                        not in
                        data.columns.get_level_values(0)
                    ):
                        continue

                    sdata = data[symbol]

                if "Close" not in sdata.columns:
                    continue

                close = (
                    sdata["Close"]
                    .dropna()
                    .sort_index()
                )

                if close.empty:
                    continue

                volume = (
                    sdata["Volume"]
                    .reindex(close.index)
                    .fillna(0)
                )

                close, n_bad = clean_price_series(
                    close
                )

                total_bad_points += n_bad

                stock_data = compute_stock_data(
                    close,
                    volume
                )

                if stock_data is None:
                    continue

                all_stocks[
                    symbol.replace(".NS", "")
                ] = stock_data

            except Exception as e:
                print(
                    f"Skipping {symbol}: {e}"
                )

        time.sleep(1)

    print(
        f"\nStocks with usable data: "
        f"{len(all_stocks)}"
    )

    no_data = sorted(
        {t.replace(".NS", "") for t in tickers} - set(all_stocks)
    )
    if no_data:
        print(
            f"No data / <1yr history, skipped ({len(no_data)}) -- new listings fill in automatically; replace only if delisted/renamed. File "
            f"{stocks_file}: {', '.join(no_data)}"
        )

    print(
        f"Repaired data points: "
        f"{total_bad_points}"
    )

    if not all_stocks:
        raise RuntimeError(
            "No usable stock data."
        )

    latest_stock_date = max(
        df.index.max()
        for df in all_stocks.values()
    )

    as_of_date = min(
        pd.Timestamp(
            latest_stock_date
        ).normalize(),
        pd.Timestamp(
            bench_close.index.max()
        ).normalize()
    )

    if STRICT_SETTLED_CLOSE:
        today = pd.Timestamp.today().normalize()

        if as_of_date == today:
            prior_days = bench_close.index[bench_close.index < today]

            if len(prior_days) > 0:
                settled_as_of_date = prior_days.max()
                print(
                    f"\nNOTE: today ({today:%Y-%m-%d}) is still live/"
                    "intraday -- its Close is a moving price, not a "
                    "settled one, so ranking off it would reshuffle "
                    "between re-runs. Ranking off the last SETTLED "
                    f"close instead: {settled_as_of_date:%Y-%m-%d}. "
                    "Set STRICT_SETTLED_CLOSE = False to rank off "
                    "today's live price anyway."
                )
                as_of_date = settled_as_of_date
            else:
                print(
                    "\nWARNING: today is the only available trading "
                    "day and STRICT_SETTLED_CLOSE is on, but there's "
                    "no prior settled day to fall back to -- ranking "
                    "off today's live price anyway."
                )

    print(
        f"\nAs-of date: "
        f"{as_of_date:%Y-%m-%d}"
    )

    ranking = build_ranking(
        all_stocks,
        as_of_date
    )

    print(
        f"Eligible universe: "
        f"{len(ranking)} stocks"
    )

    if not ranking:
        raise RuntimeError(
            "No eligible stocks on the as-of date."
        )

    top_ranking = ranking[:TOP_N]

    ranking_df = pd.DataFrame([
        {
            "rank": i + 1,
            "symbol": sym,
            "rs_score_pct": round(rs, 2),
            "price": round(price, 2),
            "avg_volume_20d": round(avg_vol, 0),
            "rs_score_20d": round(rs_20d, 2) if not pd.isna(rs_20d) else "",
            "rs_accel_20d": round(rs_accel, 2) if not pd.isna(rs_accel) else "",
        }
        for i, (
            sym,
            rs,
            price,
            avg_vol,
            rs_20d,
            rs_accel,
        ) in enumerate(top_ranking)
    ])

    print(
        f"\nTop {len(ranking_df)} RS Stocks "
        "(Rank 1 = Strongest):"
    )

    print(
        ranking_df.to_string(index=False)
    )

    trading_days = bench_close.index[
        bench_close.index <= as_of_date
    ]

    trading_days_window = trading_days[
        -RS_LINE_WINDOW:
    ]

    trading_days_window_1y = trading_days[
        -EQUITY_1Y_WINDOW:
    ]

    if len(trading_days_window) < RS_LINE_WINDOW:
        print(
            f"\nWARNING: only "
            f"{len(trading_days_window)} "
            "trading days of benchmark history "
            "available; chart window shortened."
        )

    if len(trading_days_window_1y) < EQUITY_1Y_WINDOW:
        print(
            f"\nWARNING: only "
            f"{len(trading_days_window_1y)} "
            "trading days of benchmark history "
            "available; 1-year equity window shortened."
        )

    print(
        f"\nComputing daily rank across "
        f"{len(trading_days)} days "
        "(drives price line coloring, RS percentile, audit column, "
        "and both Top10 equity curves + avg RS overlay)..."
    )

    rank_maps, avg_rs_series = compute_daily_rank_maps(
        all_stocks,
        trading_days,
        TOP10_N
    )

    equity_index = compute_top10_equity_curve(
        all_stocks,
        rank_maps,
        trading_days,
        TOP10_N
    )

    # 50-day window: raw equity curve only, rebased %, no SMA overlays
    # (the 20/50/200-day SMAs don't fit meaningfully inside a 50-day
    # display window, and this window is too short for log scale to
    # add anything over linear).
    equity_table_50d = build_top10_equity_table(
        equity_index,
        trading_days_window,
        avg_rs_series,
        include_sma=False,
        rebase_pct=True
    )

    # 1-year window: rebased %, full 20/50/200 SMA overlays retained.
    # Left as rebased % (not log-safe) deliberately -- 252 days rarely
    # spans enough orders of magnitude for log scale to matter, so
    # forcing it here would be a manual-toggle chore for no real gain.
    equity_table_1y = build_top10_equity_table(
        equity_index,
        trading_days_window_1y,
        avg_rs_series,
        include_sma=True,
        rebase_pct=True
    )

    # Full-history window: every trading day the benchmark has, not a
    # trailing slice -- naturally bounded by however far back the
    # Top 10 portfolio can actually be formed (build_top10_equity_table
    # returns None / truncates via equity_index.reindex if there's no
    # data yet for early days), so this comes out close to
    # DOWNLOAD_YEARS without needing a separate window constant.
    # SMA overlays retained. rebase_pct=False: multi-year compounding
    # is exactly where log scale earns its keep (equal % moves get
    # equal visual weight regardless of era), and log scale requires
    # a strictly positive series -- the raw equity index (cumprod
    # base=100) satisfies that where the rebased % series would not.
    equity_table_full = build_top10_equity_table(
        equity_index,
        trading_days,
        avg_rs_series,
        include_sma=True,
        rebase_pct=False
    )

    if equity_table_50d is None:
        print(
            "\nTop10 equity curve (50-day): skipped -- not enough "
            f"history yet for a full Top {TOP10_N} portfolio. "
            "This resolves itself as more days of data accumulate."
        )
    else:
        print(
            f"\nTop10 equity curve (50-day) built: "
            f"{len(equity_index)} days of history, "
            f"{len(equity_table_50d)} days displayed (no SMA overlays)."
        )

    if equity_table_1y is None:
        print(
            "\nTop10 equity curve (1-year): skipped -- not enough "
            f"history yet for a full Top {TOP10_N} portfolio plus "
            f"{max(EQUITY_SMA_PERIODS)}-day SMA warmup over a "
            f"{EQUITY_1Y_WINDOW}-day window. This resolves itself as "
            "more days of data accumulate."
        )
    else:
        print(
            f"Top10 equity curve (1-year) built: "
            f"{len(equity_table_1y)} days displayed."
        )

    if equity_table_full is None:
        print(
            "\nTop10 equity curve (full history): skipped -- not "
            f"enough history yet for a full Top {TOP10_N} portfolio "
            f"plus {max(EQUITY_SMA_PERIODS)}-day SMA warmup. This "
            "resolves itself as more days of data accumulate."
        )
    else:
        print(
            f"Top10 equity curve (full history) built: "
            f"{len(equity_table_full)} days displayed "
            f"(~{len(equity_table_full) / 252:.1f} years). Plotted as "
            "a raw equity index (base=100), not rebased % -- check "
            "Customize > Vertical axis > Log scale on that chart in "
            "Sheets after this run if you want the log view; the API "
            "can't set it and the chart is rebuilt every run."
        )

    stock_series_list = []
    skipped_symbols = []
    skip_reasons = {}
    fill_notes = {}

    for i, (
        sym,
        rs,
        price,
        avg_vol,
        rs_20d,
        rs_accel,
    ) in enumerate(top_ranking):

        rank = i + 1

        series_df, note = build_stock_series(
            all_stocks,
            sym,
            trading_days_window,
            rank_maps
        )

        if series_df is None:
            skipped_symbols.append(sym)
            skip_reasons[sym] = note
            continue

        stock_series_list.append(
            (rank, sym, series_df)
        )

        if note:
            fill_notes[sym] = note

    print(
        f"\nCharted "
        f"{len(stock_series_list)}/"
        f"{len(top_ranking)} stocks "
        f"({len(skipped_symbols)} truly unplottable -- "
        f"no valid price data at all in the window):"
    )
    for sym in skipped_symbols:
        print(f"  {sym}: {skip_reasons.get(sym, 'unknown reason')}")

    if fill_notes:
        print(
            f"\n{len(fill_notes)} stock(s) had no-trade/circuit days "
            "carried forward from the last available price:"
        )
        for sym, note in fill_notes.items():
            print(f"  {sym}: {note}")

    write_to_sheet(
        ranking_df,
        stock_series_list,
        skipped_symbols,
        as_of_date.strftime("%Y-%m-%d"),
        equity_table_50d,
        equity_table_1y,
        equity_table_full,
        skip_reasons,
        universe_label=universe_label,
        worksheet_name=worksheet_name,
        csv_tag=csv_tag
    )

    ranking_df.to_csv(
        f"RS_Top50_{csv_tag}_Ranking.csv",
        index=False
    )

    for rank, symbol, df in stock_series_list:
        df.to_csv(
            f"RS_Top50_{csv_tag}_Stock_{rank:02d}_{symbol}.csv",
            index=False
        )

    print(f"\nCSV files also saved (tag: {csv_tag}).")
    print(f"\nSCREENER COMPLETED SUCCESSFULLY ({universe_label}).")


# ============================================================
# MAIN
# ============================================================

def main():
    # Benchmark is downloaded ONCE and shared by every universe.
    bench_close = download_benchmark()
    bench_close.index = normalize_dates(
        bench_close.index
    )

    results = {}

    for n, universe in enumerate(UNIVERSES):
        label = universe["label"]

        try:
            run_universe(universe, bench_close)
            results[label] = "OK"

        except Exception as e:
            print()
            print("=" * 70)
            print(f"SCREENER FAILED ({label})")
            print("=" * 70)
            print(f"{type(e).__name__}: {e}")
            results[label] = f"FAILED: {type(e).__name__}: {e}"

        if n < len(UNIVERSES) - 1:
            print(
                f"\nPausing {UNIVERSE_PAUSE_SECONDS}s before the next "
                "universe (Sheets quota cool-down)..."
            )
            time.sleep(UNIVERSE_PAUSE_SECONDS)

    print()
    print("=" * 70)
    print("RUN SUMMARY")
    print("=" * 70)
    for u in UNIVERSES:
        print(f"  {u['label']:<15} ({u['file']}): {results.get(u['label'])}")

    if any(v != "OK" for v in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()

    except SystemExit:
        raise

    except Exception as e:
        print()
        print("=" * 70)
        print("SCREENER FAILED")
        print("=" * 70)
        print(
            f"{type(e).__name__}: {e}"
        )
        raise
