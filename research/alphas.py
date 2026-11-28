"""Pre-registered alpha library — pipeline Stage 3 (definitions frozen in docs/research_notes.md §5).

`build_alphas(P)` returns exactly 22 variants. Every signal is a date x ticker DataFrame:
  * stamped at the close where it can be traded (point-in-time; checked automatically in Stage 3),
  * oriented so that HIGHER = BUY (two-sided ideas are registered once per sign),
  * NaN when a stock is not trading (warm-up, or after STK17's delisting).
Stage 4 turns any of them into sector-neutral, dollar-neutral weights with gross exposure 1.

`build_controls(P)` returns diagnostic comparators (not trials, never traded).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import forward_return, rank_ic, tradable, xs_residual


# --------------------------------------------------------------------------- small building blocks
def sector_demean(X: pd.DataFrame, sector: pd.Series) -> pd.DataFrame:
    """x~ : subtract each day's sector average (the sector-residual of the notes)."""
    means = X.T.groupby(sector.reindex(X.columns)).transform("mean").T
    return X - means


def z_cs(X: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Cross-sectional z-score on each date, winsorised at +/-clip."""
    return X.sub(X.mean(axis=1), axis=0).div(X.std(axis=1), axis=0).clip(-clip, clip)


def z_ts(X: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Own-history z-score: today versus the same stock's previous n days (t-n .. t-1)."""
    past = X.shift(1).rolling(n, min_periods=n)
    return (X - past.mean()) / past.std()


def kday_return(r: pd.DataFrame, k: int) -> pd.DataFrame:
    """Compounded return over the last k days, t-k+1 .. t."""
    return np.expm1(np.log1p(r).rolling(k, min_periods=k).sum())


def causal_ic_gate(signal: pd.DataFrame, r: pd.DataFrame, window: int = 60) -> pd.Series:
    """1 if the signal's mean daily rank IC over the last `window` *completed* days is > 0, else 0.
    IC of the signal stamped s is only known at the close of s+1, so at close t we use s <= t-1."""
    ic = rank_ic(signal, forward_return(r, 1)).reindex(r.index)
    trailing = ic.shift(1).rolling(window, min_periods=window).mean()
    return (trailing > 0).astype(float).where(trailing.notna())


# --------------------------------------------------------------------------- the 22 variants
def build_alphas(P: dict) -> dict[str, pd.DataFrame]:
    sec, r, g, n = P["sector"], P["r"], P["g"], P["n"]
    C, H, L, V = P["close"], P["high"], P["low"], P["volume"]
    delta, sig20 = P["delivery"], P["sigma20"]
    sd = lambda X: sector_demean(X, sec)  # noqa: E731
    A: dict[str, pd.DataFrame] = {}

    # B0 — pre-declared baseline: raw 1-day reversal
    A["B0"] = -r

    # F1 — sector-residual, vol-scaled reversal over k days (Blitz 2024; Stosik & Zaremba 2026)
    for k in (1, 5):
        A[f"F1_k{k}"] = -sd(kday_return(r, k)) / sig20

    # F2 — intraday move (n) and overnight gap (g), each tested in both signs (Lou, Polk & Skouras 2019)
    A["F2a+"], A["F2a-"] = sd(n), -sd(n)
    A["F2b+"], A["F2b-"] = sd(g), -sd(g)

    # F3 — close location in the day's range, faded (end-of-day pressure proxy)
    clv = (2 * C - H - L) / (H - L).where(H > L)
    A["F3"] = -sd(clv)

    # F4 — delivery-conditioned return: high delivery -> continuation, low -> reversal (Llorente et al. 2002)
    rt = sd(r) / sig20
    A["F4a"] = z_cs(delta) * rt          # delivery compared across stocks today
    A["F4b"] = z_ts(delta) * rt          # delivery compared with the stock's own last 20 days

    # F5 — abnormal delivered volume (Gervais et al. 2001; investor identity, Korea 2025)
    logD = np.log(V * delta)
    uD = logD - logD.shift(1).rolling(20, min_periods=20).mean()
    A["F5a"] = z_cs(uD)
    A["F5b"] = z_cs(uD) * np.sign(sd(r))

    # F6 — 60-day trend skipping the last 5 days; F6b weights steady trends (Da, Gurun & Warachka 2014)
    past = r.shift(5)                                      # daily returns t-64 .. t-5 inside the window
    m = np.log1p(past).rolling(60, min_periods=60).sum()   # ln C(t-5) - ln C(t-65)
    sig60 = past.rolling(60, min_periods=60).std()
    A["F6a"] = sd(m) / sig60
    up = (past > 0).astype(float).where(past.notna()).rolling(60, min_periods=60).mean()
    down = (past < 0).astype(float).where(past.notna()).rolling(60, min_periods=60).mean()
    info_discreteness = np.sign(m) * (down - up)          # low = many small steps in the trend's direction
    A["F6b"] = z_cs(A["F6a"]) * (1 - info_discreteness.rank(axis=1, pct=True))

    # V1 — analyst revision drift; V1b switches off when the trailing 60-day IC turns negative
    A["V1a"] = z_cs(sd(P["analyst_rev"]))
    A["V1b"] = A["V1a"].mul(causal_ic_gate(A["V1a"], r), axis=0)

    # V2 — sentiment, always at its legal lag (day t-1's news, usable at the close of t)
    sent = tradable(P["sentiment"], "sentiment")
    A["V2a"] = z_cs(sent)
    A["V2b"] = sd(r).shift(1) * (sent.abs().rank(axis=1, pct=True) - 0.5)   # ride news moves, fade no-news moves
    A["V2c"] = z_cs(xs_residual(sent, [r.shift(1), r]))                     # news not yet reflected in prices

    # V3 — retail flow, both signs, plus fading retail buying on speculative low-delivery days
    rf = z_cs(P["retail_flow"])
    A["V3a+"], A["V3a-"] = rf, -rf
    A["V3b"] = -rf * delta.lt(delta.median(axis=1), axis=0).astype(float).where(delta.notna())

    alive = C.notna()                                      # never hold a stock that is not trading that day
    return {k: v.where(alive) for k, v in A.items()}


def build_controls(P: dict) -> dict[str, pd.DataFrame]:
    """Comparators named in the falsification rules. Diagnostics only — never traded, not trials."""
    sec, r, V, delta = P["sector"], P["r"], P["volume"], P["delivery"]
    logS = np.log(V * (1 - delta))
    uS = logS - logS.shift(1).rolling(20, min_periods=20).mean()
    alive = P["close"].notna()
    return {
        "F5a control (speculative volume)": z_cs(uS).where(alive),
        "V2b control (plain lagged reversal)": (-sector_demean(r, sec).shift(1)).where(alive),
    }
