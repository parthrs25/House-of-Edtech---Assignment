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
    # holdable[t] = a position may be carried from the close of t to the close of t+1.
    # A ticker whose data stops before the panel ends is sold at its last close, so it is not holdable
    # from that day on (the exit trade itself happens at that close and is charged in Stage 5).
    holdable = C.notna()
    for tkr in C.columns:
        last = C[tkr].last_valid_index()
        if last is not None and last < C.index[-1]:
            holdable.loc[last:, tkr] = False
    panel["holdable"] = holdable
    return panel


# --------------------------------------------------------------------------- point-in-time (Stage 1)
# When each column becomes usable for a trade at the CLOSE of date t.
# lag 0 = known just before the 15:30 close of the same day.
# lag 1 = sentiment for day t is published 07:00 on day t+1, so first usable at the close of t+1.
AVAILABILITY_LAG = {"sentiment": 1}


def tradable(matrix: pd.DataFrame, col: str) -> pd.DataFrame:
    """Re-stamp a raw date x ticker matrix so row t holds what is usable at the close of t."""
    return matrix.shift(AVAILABILITY_LAG.get(col, 0))


def forward_return(r: pd.DataFrame, h: int = 1) -> pd.DataFrame:
    """Row t holds the single-day return of day t+h. A position set at close t earns h = 1."""
    return r.shift(-h)


def base_features(P: dict) -> dict:
    """Tradable (point-in-time) versions of every data column, stamped at the close they can be used.

    Price levels themselves are not signals, so prices enter as returns / bar shape."""
    C, H, L, V = P["close"], P["high"], P["low"], P["volume"]
    rng = (H - L).where(H > L)
    logv = np.log(V)
    feats = {
        "ret_1d (r)": P["r"],
        "overnight gap (g)": P["g"],
        "intraday move (n)": P["n"],
        "close location (CLV)": (2 * C - H - L) / rng,
        "volume vs own 20d avg": logv - logv.shift(1).rolling(20, min_periods=20).mean(),
        "delivery_pct": P["delivery_pct"],
    }
    for c in VENDOR_COLS:
        feats[c] = tradable(P[c], c)
    return feats


# --------------------------------------------------------------------------- statistics
def rank_ic(signal: pd.DataFrame, target: pd.DataFrame, min_n: int = 10) -> pd.Series:
    """Per-date cross-sectional Spearman rank correlation (D15). Returns one value per date."""
    both = signal.notna() & target.notna()
    rs = signal.where(both).rank(axis=1)
    rt = target.where(both).rank(axis=1)
    rs = rs.sub(rs.mean(axis=1), axis=0)
    rt = rt.sub(rt.mean(axis=1), axis=0)
    ic = (rs * rt).sum(axis=1) / np.sqrt((rs ** 2).sum(axis=1) * (rt ** 2).sum(axis=1))
    return ic[both.sum(axis=1) >= min_n].dropna()


def newey_west_t(x, lags: int | None = None) -> float:
    """t-statistic of the mean of a date-level series with Newey-West (Bartlett) HAC errors.
    Default bandwidth floor(4 (T/100)^(2/9)); pass lags >= h-1 for overlapping h-day targets."""
    x = pd.Series(x).dropna().to_numpy(dtype=float)
    T = len(x)
    if lags is None:
        lags = int(np.floor(4 * (T / 100) ** (2 / 9)))
    e = x - x.mean()
    s = e @ e / T
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / T
    if s <= 0:                                   # zero-variance series (e.g. a perfect-foresight test)
        return float(np.sign(x.mean()) * np.inf) if x.mean() != 0 else float("nan")
    return float(x.mean() / np.sqrt(s / T))


def sector_neutral_weights(signal: pd.DataFrame, sector: pd.Series, clip: float = 3.0) -> pd.DataFrame:
    """Stage 4 recipe: winsorise the cross-sectional z-score at +/-clip, z-score again within each
    sector (so every sector nets to zero), then scale to gross exposure 1. Missing -> weight 0."""
    import warnings

    X = signal.to_numpy(dtype=float)
    sec = sector.reindex(signal.columns).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Z = (X - np.nanmean(X, 1, keepdims=True)) / np.nanstd(X, 1, ddof=1, keepdims=True)
        Z = np.clip(Z, -clip, clip)
        out = np.full_like(Z, np.nan)
        for s in pd.unique(sec):
            cols = np.where(sec == s)[0]
            B = Z[:, cols]
            out[:, cols] = (B - np.nanmean(B, 1, keepdims=True)) / np.nanstd(B, 1, ddof=1, keepdims=True)
        gross = np.nansum(np.abs(out), 1, keepdims=True)
        W = np.where(gross > 0, out / gross, 0.0)
    return pd.DataFrame(np.nan_to_num(W), index=signal.index, columns=signal.columns)


def annualised_sharpe(daily: pd.Series) -> float:
    daily = pd.Series(daily).dropna()
    return float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else float("nan")


def xs_residual(y: pd.DataFrame, xs: list[pd.DataFrame]) -> pd.DataFrame:
    """Per-date OLS residual of y on the free signals xs (with intercept): what y knows that they don't."""
    Y = y.to_numpy(dtype=float)
    X = np.stack([x.reindex_like(y).to_numpy(dtype=float) for x in xs], axis=2)
    out = np.full_like(Y, np.nan)
    for t in range(len(Y)):
        ok = np.isfinite(Y[t]) & np.isfinite(X[t]).all(axis=1)
        if ok.sum() < X.shape[2] + 6:
            continue
        A = np.column_stack([np.ones(ok.sum()), X[t][ok]])
        beta, *_ = np.linalg.lstsq(A, Y[t][ok], rcond=None)
        out[t, ok] = Y[t][ok] - A @ beta
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def scramble_after(df: pd.DataFrame, cutoff, seed: int = 20261128) -> pd.DataFrame:
    """Copy of the long panel in which every value dated after `cutoff` is replaced by random but valid
    data, for look-ahead tests. Open, high, low and close are scrambled independently (keeping
    low <= open, close <= high), so even signals built from within-day ratios see the change."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    m = out["date"] > cutoff
    k = int(m.sum())
    base = out.loc[m, "close"].to_numpy() * rng.uniform(0.5, 1.5, k)
    o, c = base * rng.uniform(0.95, 1.05, k), base * rng.uniform(0.95, 1.05, k)
    out.loc[m, "open"], out.loc[m, "close"] = o, c
    out.loc[m, "high"] = np.maximum(o, c) * rng.uniform(1.0, 1.03, k)
    out.loc[m, "low"] = np.minimum(o, c) * rng.uniform(0.97, 1.0, k)
    out.loc[m, "volume"] = (out.loc[m, "volume"] * rng.uniform(0.2, 5, k)).round().astype("int64")
    out.loc[m, "delivery_pct"] = rng.uniform(5, 95, k)
    for col in VENDOR_COLS:
        out.loc[m, col] = rng.standard_normal(k)
    return out
