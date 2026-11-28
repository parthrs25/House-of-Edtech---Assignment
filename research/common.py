"""Shared data loading, generic cleaning and panel construction (pipeline Stage 0).

Every later stage imports from here, and the final submission `code.py` folds
these functions in. All detectors are generic rules -- no ticker or date is
hard-coded -- so the same code would catch the same kinds of error in any copy
of the file.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PRICE_COLS = ["open", "high", "low", "close"]
NUMERIC_COLS = PRICE_COLS + ["volume", "delivery_pct", "sentiment", "analyst_rev", "retail_flow"]
VENDOR_COLS = ["sentiment", "analyst_rev", "retail_flow"]

TICK_FACTORS = [10.0, 100.0, 0.1, 0.01]   # decimal-shift errors (x10, x100, /10, /100)
TICK_TOL = 0.15                           # |ratio / factor - 1| below this counts as a match
SPLIT_RATIOS = [2, 3, 4, 5, 10]           # k-for-1 splits; reverse splits use 1/k
SPLIT_TOL = 0.05
SPLIT_WINDOW = 5                          # days of prices on each side used to confirm a level shift


@dataclass
class CleanResult:
    df: pd.DataFrame                                  # cleaned long panel, one row per (date, ticker)
    log: pd.DataFrame                                 # one row per action taken
    exit_dates: dict = field(default_factory=dict)    # ticker -> last trading date (delistings)


# --------------------------------------------------------------------------- loading
def load_raw(path: str) -> pd.DataFrame:
    """Read the vendor file. Accepts `date` or the accidental `xdate` header."""
    df = pd.read_csv(path)
    if "date" not in df.columns and "xdate" in df.columns:
        df = df.rename(columns={"xdate": "date"})
    if "date" not in df.columns:
        raise ValueError("no date column found (expected 'date' or 'xdate')")
    df["date"] = pd.to_datetime(df["date"])
    return df


# --------------------------------------------------------------------------- detectors
def _log(rows, step, ticker, date, detail):
    rows.append({"step": step, "ticker": ticker, "date": pd.Timestamp(date).date(), "detail": detail})


def _drop_duplicates(df, rows):
    dup = df.duplicated()
    for _, r in df[dup].iterrows():
        _log(rows, "duplicate_removed", r["ticker"], r["date"], "exact duplicate row dropped")
    df = df[~dup]
    conflict = df.duplicated(["date", "ticker"], keep=False)
    if conflict.any():
        raise ValueError(f"{conflict.sum()} rows share (date, ticker) but differ in content")
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def _match_factor(ratio, factors, tol):
    for k in factors:
        if abs(ratio / k - 1.0) < tol:
            return k
    return None


def _repair_intrabar_ticks(df, rows):
    """A single O/H/L/C value that is ~10x / 100x (or 1/10, 1/100) the other three
    prices of the same bar is a decimal-shift error: divide it back."""
    prices = df[PRICE_COLS].to_numpy(dtype=float, copy=True)
    for i in range(len(df)):
        for j, col in enumerate(PRICE_COLS):
            others = np.delete(prices[i], j)
            ratio = prices[i, j] / np.median(others)
            k = _match_factor(ratio, TICK_FACTORS, TICK_TOL)
            if k is not None:
                old = prices[i, j]
                prices[i, j] = old / k
                _log(rows, "bad_tick_repaired", df.at[i, "ticker"], df.at[i, "date"],
                     f"{col} {old:.2f} -> {prices[i, j]:.3f} (decimal shift x{k:g})")
    df[PRICE_COLS] = prices
    return df


def _repair_whole_bar_spikes(df, rows):
    """A whole bar shifted by a decimal factor for one day: close jumps by ~k and the
    next open/close jumps back by ~1/k. Not present in this file, kept for generality."""
    for tkr, g in df.groupby("ticker"):
        idx = g.index.to_numpy()
        c = g["close"].to_numpy()
        for p in range(1, len(idx) - 1):
            up = _match_factor(c[p] / c[p - 1], TICK_FACTORS, TICK_TOL)
            down = _match_factor(c[p + 1] / c[p], TICK_FACTORS, TICK_TOL)
            if up is not None and down is not None and abs(up * down - 1) < TICK_TOL:
                df.loc[idx[p], PRICE_COLS] = df.loc[idx[p], PRICE_COLS] / up
                _log(rows, "bad_bar_repaired", tkr, df.at[idx[p], "date"], f"whole bar divided by {up:g}")
    return df


def _adjust_splits(df, rows):
    """A split shows as an overnight gap of exactly -(1 - 1/k) that does NOT revert:
    the median price over the following days stays at the new level. Prices before
    the split are divided by k and volume multiplied by k (delivery_pct is a ratio)."""
    ratios = SPLIT_RATIOS + [1.0 / k for k in SPLIT_RATIOS]
    for tkr, g in df.groupby("ticker"):
        idx = g.index.to_numpy()
        o = g["open"].to_numpy()
        c = g["close"].to_numpy()
        for p in range(SPLIT_WINDOW, len(idx) - SPLIT_WINDOW):
            k = _match_factor(c[p - 1] / o[p], ratios, SPLIT_TOL)
            if k is None:
                continue
            level_shift = np.median(c[p - SPLIT_WINDOW:p]) / np.median(c[p:p + SPLIT_WINDOW])
            if _match_factor(level_shift, [k], SPLIT_TOL) is None:
                continue                      # gap reverted -> not a split
            before = idx[:p]
            df.loc[before, PRICE_COLS] = df.loc[before, PRICE_COLS] / k
            df.loc[before, "volume"] = df.loc[before, "volume"] * k
            _log(rows, "split_adjusted", tkr, df.at[idx[p], "date"],
                 f"{k:g}-for-1 split: earlier prices /{k:g}, volume x{k:g}")
    return df


def _find_delistings(df, rows):
    last_day = df["date"].max()
    exits = {}
    for tkr, d in df.groupby("ticker")["date"].max().items():
        if d < last_day:
            exits[tkr] = d
            _log(rows, "delisting_marked", tkr, d, "last row before the panel ends; exit at this close")
    return exits


def clean(df_raw: pd.DataFrame) -> CleanResult:
    """Generic cleaning, in the order fixed in docs/pipeline.md Stage 0."""
    rows: list[dict] = []
    df = _drop_duplicates(df_raw.copy(), rows)
    df = _repair_intrabar_ticks(df, rows)
    df = _repair_whole_bar_spikes(df, rows)
    df = _adjust_splits(df, rows)
    exits = _find_delistings(df, rows)

    bad = df[(df["high"] < df[["open", "close"]].max(axis=1)) | (df["low"] > df[["open", "close"]].min(axis=1))]
    if len(bad):
        raise ValueError(f"{len(bad)} rows still violate OHLC consistency after cleaning")
    log = pd.DataFrame(rows, columns=["step", "ticker", "date", "detail"])
    return CleanResult(df=df, log=log, exit_dates=exits)


# --------------------------------------------------------------------------- panel
def build_panel(df: pd.DataFrame) -> dict:
    """Wide date x ticker matrices plus the derived return series used everywhere.

    r  = close-to-close return     (C_t / C_{t-1} - 1)
    g  = overnight gap             (O_t / C_{t-1} - 1)
    n  = intraday move             (C_t / O_t - 1)        so 1 + r = (1 + g)(1 + n)
    sigma20 = 20-day rolling std of r (strictly using days <= t)
    """
    wide = {c: df.pivot(index="date", columns="ticker", values=c).sort_index() for c in NUMERIC_COLS}
    C, O = wide["close"], wide["open"]
    panel = dict(wide)
    panel["delivery"] = wide["delivery_pct"] / 100.0
    panel["r"] = C / C.shift(1) - 1.0
    panel["g"] = O / C.shift(1) - 1.0
    panel["n"] = C / O - 1.0
    panel["sigma20"] = panel["r"].rolling(20, min_periods=20).std()
    panel["sector"] = df.drop_duplicates("ticker").set_index("ticker")["sector"].sort_index()
    return panel
