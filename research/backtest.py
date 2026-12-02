"""Stage 5 — the backtest engine and performance metrics (docs/pipeline.md Stage 5).

Accounting, per rupee of capital (the book is gross 1 when fully invested):
  * w[t]      = book set at the close of day t (fraction of capital in each stock, + long / - short)
  * gross[t]  = sum_i w[t-1, i] * r[t, i]                       profit from holding yesterday's book
  * pre[t]    = w[t-1] * (1 + r[t]) / (1 + gross[t])            yesterday's book after prices moved
  * TO[t]     = sum_i |w[t, i] - pre[t, i]|                     rupees bought + sold at the close of t
  * net[t]    = gross[t] - cost * TO[t]                         5 bps per rupee traded
The first day pays to build the book; positions carry over day to day (so switching alphas in the
walk-forward is charged like any trade); nothing is force-sold on the last day. A stock whose data
ends is sold at its last close because Stage 4 sets its weight to 0 there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def run_backtest(weights: pd.DataFrame, r: pd.DataFrame, cost_bps: float = 5.0) -> pd.DataFrame:
    """Daily gross / cost / net returns and turnover for a book of target weights."""
    W = weights.reindex(index=r.index, columns=r.columns).fillna(0.0).to_numpy(dtype=float)
    R = r.to_numpy(dtype=float)
    held_into_missing = (W[:-1] != 0) & np.isnan(R[1:])
    if held_into_missing.any():
        t, i = np.argwhere(held_into_missing)[0]
        raise ValueError(f"position in {r.columns[i]} on {r.index[t].date()} has no next-day return")
    R0 = np.nan_to_num(R)
    gross = np.zeros(len(W))
    gross[1:] = (W[:-1] * R0[1:]).sum(axis=1)
    pre = np.zeros_like(W)
    pre[1:] = W[:-1] * (1.0 + R0[1:]) / (1.0 + gross[1:, None])
    turnover = np.abs(W - pre).sum(axis=1)
    cost = cost_bps / 1e4 * turnover
    return pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": turnover,
                         "long": np.clip(W, 0, None).sum(axis=1), "short": np.clip(W, None, 0).sum(axis=1)},
                        index=r.index)


def sharpe(x: pd.Series) -> float:
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(TRADING_DAYS)) if x.std() > 0 else float("nan")


def drawdown(net: pd.Series) -> tuple[float, int]:
    """Largest fall from a previous peak (fraction) and the longest spell below a peak (days)."""
    wealth = (1 + net).cumprod()
    dd = 1 - wealth / wealth.cummax()
    under = (dd > 0).astype(int).to_numpy()
    longest = run = 0
    for u in under:
        run = run + 1 if u else 0
        longest = max(longest, run)
    return float(dd.max()), int(longest)


def sharpe_ci(x: pd.Series, block: int = 20, n_boot: int = 2000, seed: int = 20261128) -> tuple[float, float]:
    """95% interval for the annualised Sharpe from a circular block bootstrap (keeps day-to-day dependence)."""
    v = pd.Series(x).dropna().to_numpy()
    n = len(v)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    s = v[idx]
    srs = s.mean(axis=1) / s.std(axis=1, ddof=1) * np.sqrt(TRADING_DAYS)
    return float(np.percentile(srs, 2.5)), float(np.percentile(srs, 97.5))


def metrics(bt: pd.DataFrame, start=None, end=None) -> dict:
    """Every number the brief asks for, over [start, end]. Day 1 of the window still pays to build the
    book if the backtest starts there; inside a longer run it simply continues."""
    b = bt.loc[start:end]
    mdd, mdd_days = drawdown(b["net"])
    lo, hi = sharpe_ci(b["net"])
    return {
        "days": len(b),
        "gross Sharpe": sharpe(b["gross"]), "net Sharpe": sharpe(b["net"]),
        "net Sharpe 95% CI": (lo, hi),
        "annual return (net)": b["net"].mean() * TRADING_DAYS,
        "annual volatility": b["net"].std() * np.sqrt(TRADING_DAYS),
        "daily turnover (two-sided)": b["turnover"].mean(),
        "max drawdown": mdd, "longest drawdown (days)": mdd_days,
        "hit rate": float((b["net"] > 0).mean()),
        "break-even cost (bps)": b["gross"].mean() / b["turnover"].mean() * 1e4 if b["turnover"].mean() > 0 else np.nan,
    }


def yearly(bt: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({y: {"gross Sharpe": sharpe(g["gross"]), "net Sharpe": sharpe(g["net"]),
                             "net return": g["net"].sum(), "daily turnover": g["turnover"].mean()}
                         for y, g in bt.groupby(bt.index.year)}).T
