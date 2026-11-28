"""Stage 4 — the standard portfolio recipe, identical for every alpha (docs/pipeline.md Stage 4).

  target_weights : signal -> winsorised, sector-neutral, dollar-neutral weights with gross exposure 1
  hold           : keep each day's target for h days via overlapping 1/h tranches, close positions in
                   stocks that cannot be held overnight, re-neutralise, gross back to 1
  natural_horizon: choose h* in {1, 3, 5, 10} from IC decay on a learning window only (purged)

No function here uses returns except `natural_horizon`, which only sees returns that are already
complete inside the learning window it is given.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from common import forward_return, newey_west_t, rank_ic, sector_neutral_weights

HORIZONS = (1, 3, 5, 10)
TOLERANCE = 0.10          # same 10% rule as the plateau choice: prefer the cheaper (longer) option


def target_weights(signal: pd.DataFrame, sector: pd.Series) -> pd.DataFrame:
    """Steps 1-3 of the recipe (built and tested in Stage 1 as common.sector_neutral_weights)."""
    return sector_neutral_weights(signal, sector)


def neutralise(w: pd.DataFrame, sector: pd.Series, holdable: pd.DataFrame) -> pd.DataFrame:
    """Zero non-holdable stocks, demean within each sector (=> dollar-neutral too), scale gross to 1."""
    W = w.where(holdable, 0.0).to_numpy(dtype=float, copy=True)
    H = holdable.reindex_like(w).to_numpy()
    sec = sector.reindex(w.columns).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for s in pd.unique(sec):
            cols = np.where(sec == s)[0]
            B, M = W[:, cols], H[:, cols]
            n = M.sum(axis=1, keepdims=True)
            mean = np.where(n > 0, (B * M).sum(axis=1, keepdims=True) / np.maximum(n, 1), 0.0)
            W[:, cols] = np.where(M, B - mean, 0.0)
        gross = np.abs(W).sum(axis=1, keepdims=True)
        W = np.where(gross > 1e-12, W / gross, 0.0)
    return pd.DataFrame(W, index=w.index, columns=w.columns)


def hold(target: pd.DataFrame, h: int, sector: pd.Series, holdable: pd.DataFrame) -> pd.DataFrame:
    """Overlapping 1/h tranches: today's book = average of the last h daily targets. The average of
    sector-neutral books is sector-neutral; netting between tranches is real internal crossing."""
    book = target.rolling(h, min_periods=1).mean() if h > 1 else target
    return neutralise(book, sector, holdable)


def daily_turnover(w: pd.DataFrame) -> pd.Series:
    """Sum of |change in weight| per day, ignoring price drift (Stage 5 adds drift exactly)."""
    return (w - w.shift(1)).abs().sum(axis=1)


def horizon_ic_cache(signal: pd.DataFrame, r: pd.DataFrame) -> dict[int, pd.Series]:
    """Per-date rank IC of the signal against the next-h-day return, for every h in HORIZONS.
    Computed once; `natural_horizon` only ever slices it to a learning window."""
    lr = np.log1p(r)
    out = {}
    for h in HORIZONS:
        fwd = np.expm1(lr.rolling(h).sum().shift(-h))           # return over t+1 .. t+h
        out[h] = rank_ic(signal, fwd)
    return out


def natural_horizon(cache: dict[int, pd.Series], dates: pd.DatetimeIndex, start, end) -> tuple[int, dict]:
    """h* from the learning window [start, end] only. An h-day IC stamped s uses returns up to s+h,
    so only stamps with s + h <= end are used (purge). Rule: among horizons with positive evidence,
    take the longest whose t-stat is within 10% of the best one; with no positive evidence, h* = 1."""
    pos = {d: i for i, d in enumerate(dates)}
    i_end = pos[pd.Timestamp(end)]
    t = {}
    for h, ic in cache.items():
        last_ok = dates[i_end - h] if i_end - h >= 0 else None
        x = ic.loc[pd.Timestamp(start):last_ok] if last_ok is not None else ic.iloc[:0]
        t[h] = newey_west_t(x, lags=max(6, h - 1)) if len(x) > 20 else np.nan
    valid = {h: v for h, v in t.items() if np.isfinite(v) and v > 0}
    if not valid:
        return 1, t
    best = max(valid.values())
    return max(h for h, v in valid.items() if v >= (1 - TOLERANCE) * best), t
