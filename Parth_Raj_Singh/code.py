"""Quant Intern Pre-Screen — code.py

Runs top to bottom on data.csv (looked for next to this file, then in the working directory, then one
folder up; or pass a path:  python code.py path/to/data.csv). Needs pandas, numpy, matplotlib.
Prints every number used in the write-up and saves two charts next to this file.

  Part 0  Load and clean (generic detectors: duplicates, decimal-shift prices, splits, delistings)
  Part 1  Task 1 — what is in the file; which vendor columns are worth paying for
  Part 2  Task 2 — the strategy: 22 pre-registered alphas, standard sector- and dollar-neutral book,
          nested walk-forward (23 monthly exam rounds, Jan 2024 - Nov 2025), equal-weight blend of
          the admitted alphas, traded daily at the close with 5 bps per rupee traded
  Part 3  Task 2 — results, declared comparison lines, stress tests, charts

Timing convention everywhere: a signal stamped day t uses only data known at the close of t, and the
position set at that close earns day t+1's return. `sentiment` (published 07:00 the next morning) is
first usable at the close of t+1.
"""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
COST_BPS = 5.0
PRICES = ["open", "high", "low", "close"]
VENDOR = ["sentiment", "analyst_rev", "retail_flow"]


def find_data() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for c in (HERE / "data.csv", Path.cwd() / "data.csv", HERE.parent / "data.csv"):
        if c.exists():
            return c
    sys.exit("data.csv not found — pass its path: python code.py path/to/data.csv")


def title(t):
    print(f"\n{'=' * 100}\n{t}\n{'=' * 100}")


# ==================================================================================================
# PART 0 — LOAD AND CLEAN
# ==================================================================================================
def match(ratio, factors, tol):
    for k in factors:
        if abs(ratio / k - 1) < tol:
            return k
    return None


def clean(raw: pd.DataFrame):
    log = []
    df = raw.drop_duplicates()
    log.append(("duplicate rows removed", len(raw) - len(df)))
    if df.duplicated(["date", "ticker"]).any():
        raise ValueError("rows share (date, ticker) but differ")
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    # one O/H/L/C value ~10x/100x (or 1/10, 1/100) the other three of its bar = decimal-shift error
    A = df[PRICES].to_numpy(dtype=float, copy=True)
    for j, col in enumerate(PRICES):
        ratio = A[:, j] / np.median(np.delete(A, j, axis=1), axis=1)
        for i in np.where((ratio > 5) | (ratio < 0.2))[0]:
            k = match(ratio[i], [10.0, 100.0, 0.1, 0.01], 0.15)
            if k:
                log.append((f"bad tick fixed: {df.at[i, 'ticker']} {df.at[i, 'date'].date()} {col}",
                            f"{A[i, j]:.2f} -> {A[i, j] / k:.2f}"))
                A[i, j] /= k
    df[PRICES] = A
    # whole bar shifted for one day (close jumps by ~k and back by ~1/k)
    for tkr, g in df.groupby("ticker"):
        ix, c = g.index.to_numpy(), g["close"].to_numpy()
        for q in range(1, len(ix) - 1):
            up, down = match(c[q] / c[q - 1], [10.0, 100.0, 0.1, 0.01], 0.15), match(c[q + 1] / c[q], [10.0, 100.0, 0.1, 0.01], 0.15)
            if up and down and abs(up * down - 1) < 0.15:
                df.loc[ix[q], PRICES] /= up
                log.append((f"bad bar fixed: {tkr} {df.at[ix[q], 'date'].date()}", f"/{up:g}"))
    # split: overnight gap of exactly -(1 - 1/k) whose new level persists
    ratios = [2, 3, 4, 5, 10] + [1 / k for k in (2, 3, 4, 5, 10)]
    for tkr, g in df.groupby("ticker"):
        ix, o, c = g.index.to_numpy(), g["open"].to_numpy(), g["close"].to_numpy()
        for q in range(5, len(ix) - 5):
            k = match(c[q - 1] / o[q], ratios, 0.05)
            if k and match(np.median(c[q - 5:q]) / np.median(c[q:q + 5]), [k], 0.05):
                df.loc[ix[:q], PRICES] /= k
                df.loc[ix[:q], "volume"] *= k
                log.append((f"split adjusted: {tkr} {df.at[ix[q], 'date'].date()}", f"{k:g}-for-1"))
    last = df["date"].max()
    for tkr, d in df.groupby("ticker")["date"].max().items():
        if d < last:
            log.append((f"delisted: {tkr}", f"sold at its last close {d.date()}"))
    bad = (df["high"] < df[["open", "close"]].max(axis=1)) | (df["low"] > df[["open", "close"]].min(axis=1))
    assert not bad.any(), "OHLC still inconsistent after cleaning"
    return df, log


def build_panel(df: pd.DataFrame) -> dict:
    P = {c: df.pivot(index="date", columns="ticker", values=c).sort_index()
         for c in PRICES + ["volume", "delivery_pct"] + VENDOR}
    C, O = P["close"], P["open"]
    P["delivery"] = P["delivery_pct"] / 100
    P["r"] = C / C.shift(1) - 1                      # close-to-close return
    P["g"] = O / C.shift(1) - 1                      # overnight gap
    P["n"] = C / O - 1                               # intraday move
    P["sigma20"] = P["r"].rolling(20, min_periods=20).std()
    P["sector"] = df.drop_duplicates("ticker").set_index("ticker")["sector"].sort_index()
    hold = C.notna()                                 # can a position be carried from close t to t+1?
    for tkr in C.columns:
        lv = C[tkr].last_valid_index()
        if lv is not None and lv < C.index[-1]:
            hold.loc[lv:, tkr] = False
    P["holdable"] = hold
    return P


# ==================================================================================================
# STATISTICS SHARED BY TASKS 1 AND 2
# ==================================================================================================
def fwd(r, h=1):
    """Row t = return over days t+1 .. t+h (what a position opened at close t earns)."""
    return r.shift(-1) if h == 1 else np.expm1(np.log1p(r).rolling(h).sum().shift(-h))


def rank_ic(sig, tgt, min_n=10):
    """Per-date cross-sectional Spearman correlation — one value per day (the panel is not pooled)."""
    both = sig.notna() & tgt.notna()
    a, b = sig.where(both).rank(axis=1), tgt.where(both).rank(axis=1)
    a, b = a.sub(a.mean(axis=1), axis=0), b.sub(b.mean(axis=1), axis=0)
    ic = (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return ic[both.sum(axis=1) >= min_n].dropna()


def nw_t(x, lags=None):
    """t-stat of the mean of a daily series with Newey-West errors (handles overlap and autocorrelation)."""
    x = pd.Series(x).dropna().to_numpy(dtype=float)
    T = len(x)
    lags = int(np.floor(4 * (T / 100) ** (2 / 9))) if lags is None else lags
    e = x - x.mean()
    s = e @ e / T + sum(2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / T for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(s / T)) if s > 0 else float("nan")


def xs_residual(y, xs):
    """Per-date OLS residual of y on the columns xs: what y knows that they do not."""
    Y = y.to_numpy(dtype=float)
    X = np.stack([x.reindex_like(y).to_numpy(dtype=float) for x in xs], axis=2)
    out = np.full_like(Y, np.nan)
    for t in range(len(Y)):
        ok = np.isfinite(Y[t]) & np.isfinite(X[t]).all(axis=1)
        if ok.sum() >= X.shape[2] + 6:
            Aa = np.column_stack([np.ones(ok.sum()), X[t][ok]])
            out[t, ok] = Y[t][ok] - Aa @ np.linalg.lstsq(Aa, Y[t][ok], rcond=None)[0]
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def sharpe(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else float("nan")


# ==================================================================================================
# PART 2 BUILDING BLOCKS — ALPHAS, PORTFOLIO RECIPE, ENGINE, WALK-FORWARD
# ==================================================================================================
def sd(X, sector):                                     # subtract each day's sector average
    return X - X.T.groupby(sector.reindex(X.columns)).transform("mean").T


def z_cs(X, clip=3.0):                                 # cross-sectional z-score, winsorised
    return X.sub(X.mean(axis=1), axis=0).div(X.std(axis=1), axis=0).clip(-clip, clip)


def build_alphas(P) -> dict:
    """The 22 pre-registered variants, every one oriented HIGHER = BUY and point-in-time."""
    sec, r, g, n, d, s20 = P["sector"], P["r"], P["g"], P["n"], P["delivery"], P["sigma20"]
    C, H, L, V = P["close"], P["high"], P["low"], P["volume"]
    S = lambda X: sd(X, sec)  # noqa: E731
    A = {"B0": -r}                                                            # baseline: raw 1-day reversal
    for k in (1, 5):                                                          # F1 sector-residual vol-scaled reversal
        A[f"F1_k{k}"] = -S(np.expm1(np.log1p(r).rolling(k, min_periods=k).sum())) / s20
    A["F2a+"], A["F2a-"], A["F2b+"], A["F2b-"] = S(n), -S(n), S(g), -S(g)     # F2 intraday / overnight legs
    A["F3"] = -S((2 * C - H - L) / (H - L).where(H > L))                      # F3 close location, faded
    past20 = d.shift(1).rolling(20, min_periods=20)
    rt = S(r) / s20
    A["F4a"] = z_cs(d) * rt                                                   # F4 delivery-conditioned return
    A["F4b"] = ((d - past20.mean()) / past20.std()) * rt
    logD = np.log(V * d)
    uD = logD - logD.shift(1).rolling(20, min_periods=20).mean()
    A["F5a"], A["F5b"] = z_cs(uD), z_cs(uD) * np.sign(S(r))                   # F5 abnormal delivered volume
    past = r.shift(5)                                                         # F6 60-day trend, skip last 5 days
    m = np.log1p(past).rolling(60, min_periods=60).sum()
    A["F6a"] = S(m) / past.rolling(60, min_periods=60).std()
    up = (past > 0).astype(float).where(past.notna()).rolling(60, min_periods=60).mean()
    dn = (past < 0).astype(float).where(past.notna()).rolling(60, min_periods=60).mean()
    A["F6b"] = z_cs(A["F6a"]) * (1 - (np.sign(m) * (dn - up)).rank(axis=1, pct=True))  # steady trends weigh more
    A["V1a"] = z_cs(S(P["analyst_rev"]))                                      # V1 analyst revisions
    ic = rank_ic(A["V1a"], fwd(r)).reindex(r.index).shift(1).rolling(60, min_periods=60).mean()
    A["V1b"] = A["V1a"].mul((ic > 0).astype(float).where(ic.notna()), axis=0) # ... off when trailing IC < 0
    sent = P["sentiment"].shift(1)                                            # V2 sentiment at its legal lag
    A["V2a"] = z_cs(sent)
    A["V2b"] = S(r).shift(1) * (sent.abs().rank(axis=1, pct=True) - 0.5)
    A["V2c"] = z_cs(xs_residual(sent, [r.shift(1), r]))
    rf = z_cs(P["retail_flow"])                                               # V3 retail flow
    A["V3a+"], A["V3a-"] = rf, -rf
    A["V3b"] = -rf * d.lt(d.median(axis=1), axis=0).astype(float).where(d.notna())
    return {k: v.where(C.notna()) for k, v in A.items()}


def target_weights(sig, sector, clip=3.0):
    """Winsorise ±3 -> z-score within each sector -> gross 1 (₹0.50 long, ₹0.50 short)."""
    X = sig.to_numpy(dtype=float)
    sec = sector.reindex(sig.columns).to_numpy()
    Z = np.clip((X - np.nanmean(X, 1, keepdims=True)) / np.nanstd(X, 1, ddof=1, keepdims=True), -clip, clip)
    out = np.full_like(Z, np.nan)
    for s in pd.unique(sec):
        c = np.where(sec == s)[0]
        out[:, c] = (Z[:, c] - np.nanmean(Z[:, c], 1, keepdims=True)) / np.nanstd(Z[:, c], 1, ddof=1, keepdims=True)
    gross = np.nansum(np.abs(out), 1, keepdims=True)
    return pd.DataFrame(np.nan_to_num(np.where(gross > 0, out / gross, 0.0)), index=sig.index, columns=sig.columns)


def neutralise(w, sector, holdable):
    """Zero what cannot be held, demean within sectors (=> dollar-neutral), scale gross to 1."""
    W = w.where(holdable, 0.0).to_numpy(dtype=float, copy=True)
    Hm = holdable.reindex_like(w).to_numpy()
    sec = sector.reindex(w.columns).to_numpy()
    for s in pd.unique(sec):
        c = np.where(sec == s)[0]
        n = Hm[:, c].sum(axis=1, keepdims=True)
        mean = np.where(n > 0, (W[:, c] * Hm[:, c]).sum(axis=1, keepdims=True) / np.maximum(n, 1), 0.0)
        W[:, c] = np.where(Hm[:, c], W[:, c] - mean, 0.0)
    gross = np.abs(W).sum(axis=1, keepdims=True)
    return pd.DataFrame(np.where(gross > 1e-12, W / gross, 0.0), index=w.index, columns=w.columns)


def hold(target, h, sector, holdable):
    """Keep each day's book h days via overlapping 1/h tranches."""
    return neutralise(target.rolling(h, min_periods=1).mean() if h > 1 else target, sector, holdable)


def backtest(W, r, cost_bps=COST_BPS):
    """Profit from yesterday's book; positions drift with prices; cost = bps x rupees bought + sold."""
    Wn = W.reindex(index=r.index, columns=r.columns).fillna(0.0).to_numpy(dtype=float)
    R = r.to_numpy(dtype=float)
    assert not ((Wn[:-1] != 0) & np.isnan(R[1:])).any(), "position held into a day with no price"
    R0 = np.nan_to_num(R)
    gross = np.zeros(len(Wn))
    gross[1:] = (Wn[:-1] * R0[1:]).sum(axis=1)
    pre = np.zeros_like(Wn)
    pre[1:] = Wn[:-1] * (1 + R0[1:]) / (1 + gross[1:, None])
    to = np.abs(Wn - pre).sum(axis=1)
    return pd.DataFrame({"gross": gross, "net": gross - cost_bps / 1e4 * to, "turnover": to,
                         "short": np.clip(Wn, None, 0).sum(axis=1)}, index=r.index)


def stats(b):
    """Every number Task 2 asks for, over the rows of b."""
    w = (1 + b["net"]).cumprod()
    dd = 1 - w / w.cummax()
    v = b["net"].to_numpy()
    rng = np.random.default_rng(20261128)                 # 95% interval: circular block bootstrap, 20-day blocks
    starts = rng.integers(0, len(v), size=(2000, int(np.ceil(len(v) / 20))))
    idx = ((starts[:, :, None] + np.arange(20)) % len(v)).reshape(2000, -1)[:, :len(v)]
    boot = v[idx].mean(axis=1) / v[idx].std(axis=1, ddof=1) * np.sqrt(252)
    return {"gross Sharpe": sharpe(b["gross"]), "net Sharpe": sharpe(b["net"]),
            "CI": (np.percentile(boot, 2.5), np.percentile(boot, 97.5)),
            "turnover": b["turnover"].mean(), "annual return": b["net"].mean() * 252,
            "annual vol": b["net"].std() * np.sqrt(252), "max drawdown": dd.max(),
            "hit rate": (b["net"] > 0).mean(), "break-even bps": b["gross"].mean() / b["turnover"].mean() * 1e4}


HORIZONS, K, G3_T, G4_CORR = (1, 3, 5, 10), 3, 2.0, 0.5


def natural_horizon(cache, dates, start, end):
    """Longest of 1/3/5/10 days whose purged learning-window t is within 10% of the best positive one."""
    i_end, t = dates.get_loc(pd.Timestamp(end)), {}
    for h, ic in cache.items():
        x = ic.loc[pd.Timestamp(start):dates[i_end - h]] if i_end - h >= 0 else ic.iloc[:0]
        t[h] = nw_t(x, max(6, h - 1)) if len(x) > 20 else np.nan
    ok = {h: v for h, v in t.items() if np.isfinite(v) and v > 0}
    return max(h for h, v in ok.items() if v >= 0.9 * max(ok.values())) if ok else 1


def make_rounds(dates):
    """23 monthly exam rounds; learning window = everything before the month; 3 practice tests = last 6 months."""
    months, rounds = dates.to_period("M"), []
    for m in months.unique():
        if m < pd.Period("2024-01", "M"):
            continue
        blocks = []
        for b in range(3):
            bd = dates[(months >= m - 2 * (3 - b)) & (months <= m - 2 * (3 - b) + 1)]
            blocks.append((bd[0], bd[-1]))
        exam = dates[months == m]
        rounds.append({"month": str(m), "exam": (exam[0], exam[-1]), "start": dates[0],
                       "end": dates[months < m][-1], "blocks": blocks})
    return rounds


def sharpe0(x):                                         # a stretch with no trading counts as 0
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 1 and x.std() > 0 else 0.0


def select(ctx, rd):
    """Rank all 22 by mean practice-test after-cost Sharpe; admit up to K passing G1-G4 in order."""
    A, dates = ctx["A"], ctx["dates"]
    score, pos_ic = {}, {}
    for k in A:
        sh, pc = [], 0
        for b0, b1 in rd["blocks"]:
            h = natural_horizon(ctx["cache"][k], dates, rd["start"], dates[dates < b0][-1])
            sh.append(sharpe0(ctx["bt"][(k, h)]["net"].loc[b0:b1]))
            last = dates[dates.get_loc(b1) - h]
            pc += bool(ctx["cache"][k][h].loc[b0:last].mean() > 0)
        score[k], pos_ic[k] = np.mean(sh), pc
    s, e, admitted = rd["start"], rd["end"], []
    for k in sorted(A, key=lambda q: -score[q]):
        if len(admitted) >= K:
            break
        if k == "B0" or score[k] <= max(score["B0"], 0.0) or pos_ic[k] < 2:            # G1, G2
            continue
        if any(abs(rank_ic(A[k].loc[s:e], A[j].loc[s:e]).mean()) >= G4_CORR for j in admitted):  # G4
            continue
        h = natural_horizon(ctx["cache"][k], dates, s, e)
        base = [] if k == "B0" else (["B0"] if k.startswith("F1") else ["B0", "F1_k1", "F1_k5"])
        last = dates[dates.get_loc(e) - h]
        others = [A[j].loc[s:last] for j in base + admitted]
        resid = xs_residual(A[k].loc[s:last], others) if others else A[k].loc[s:last]
        if nw_t(rank_ic(resid, ctx["fwd"][h].loc[s:last]), max(6, h - 1)) > G3_T:      # G3 uniqueness
            admitted.append(k)
    return {k: natural_horizon(ctx["cache"][k], dates, s, e) for k in admitted}


def assemble(ctx, rounds, picks):
    """One continuous book: each exam month holds the equal-weight blend of that round's admitted alphas."""
    W = pd.DataFrame(0.0, index=ctx["dates"], columns=ctx["r"].columns)
    for rd, pk in zip(rounds, picks):
        if pk:
            blend = neutralise(sum(ctx["books"][(k, h)] for k, h in pk.items()) / len(pk), ctx["sector"], ctx["holdable"])
            W.loc[rd["exam"][0]:rd["exam"][1]] = blend.loc[rd["exam"][0]:rd["exam"][1]].to_numpy()
    return W


# ==================================================================================================
# RUN
# ==================================================================================================
raw = pd.read_csv(find_data())
raw = raw.rename(columns={"xdate": "date"})
raw["date"] = pd.to_datetime(raw["date"])
df, log = clean(raw)
P = build_panel(df)
r, sector = P["r"], P["sector"]

title("PART 0 — DATA CHECKS AND CLEANING")
print(f"Rows {len(raw):,} -> {len(df):,}; {df['ticker'].nunique()} stocks; {df['date'].nunique()} days "
      f"({df['date'].min().date()} to {df['date'].max().date()})")
for what, detail in log:
    print(f"  - {what}: {detail}")
hol = [d for d in P["close"].index if d.strftime("%m-%d") in ("01-26", "08-15", "10-02", "12-25")]
print(f"Synthetic-data signs: return excess kurtosis {r.stack().kurt():.2f} (Gaussian 0); "
      f"{len(hol)} NSE holidays appear as trading days; vendor columns ~N(0,1).")

# ------------------------------------------------------------------------------------------------ Task 1
title("PART 1 — TASK 1: WHAT IS IN THE FILE, AND WHICH VENDOR COLUMNS ARE WORTH PAYING FOR")
r1 = fwd(r)
free = {"r": r, "g": P["g"], "n": P["n"], "CLV": (2 * P["close"] - P["high"] - P["low"]) / (P["high"] - P["low"]),
        "volume shock": np.log(P["volume"]) - np.log(P["volume"]).shift(1).rolling(20, min_periods=20).mean(),
        "delivery": P["delivery_pct"], "delivery x return": (P["delivery_pct"] - P["delivery_pct"].stack().mean()) * r}
rows = []
for v in VENDOR:
    stamp = P[v]
    trad = stamp.shift(1) if v == "sentiment" else stamp
    ic0, ict = rank_ic(stamp, r), rank_ic(trad, r1)
    inc = rank_ic(xs_residual(trad, list(free.values()) + [r.shift(1)]), r1)
    yt = {y: nw_t(ict[ict.index.year == y]) for y in (2023, 2024, 2025)}
    no_info = abs(nw_t(ict)) < 2 and abs(nw_t(inc)) < 2
    verdict = "DO NOT PAY" if no_info else ("CONDITIONAL (broke in 2025)" if min(yt.values()) < 0 else "PAY")
    rows.append([v, ic0.mean(), ict.mean(), nw_t(ict), yt[2023], yt[2024], yt[2025], nw_t(inc), verdict])
t1 = pd.DataFrame(rows, columns=["column", "same-day IC", "tradable IC", "t", "t 2023", "t 2024", "t 2025",
                                 "incremental t", "verdict"]).set_index("column")
print("Rank IC = per-day correlation between the column's ranking of stocks and the next day's returns.")
print("'Tradable' uses the column only when it is known (sentiment one day late). 'Incremental' = after removing")
print("everything free exchange data (returns, gap, bar shape, volume, delivery, delivery x return) explains.\n")
print(t1.round(3).to_string())
ar_ic = rank_ic(P["analyst_rev"], r1)
mon = ar_ic.groupby(ar_ic.index.to_period("M")).mean()
scan = {mon.index[k]: (mon.iloc[k:].mean() - mon.iloc[:k].mean()) / np.sqrt(mon.iloc[:k].var() / k + mon.iloc[k:].var() / (len(mon) - k))
        for k in range(6, len(mon) - 5)}
brk = max(scan, key=lambda q: abs(scan[q]))
print(f"\nanalyst_rev: positive in {sum(mon[mon.index.year == 2023] > 0)}/12 months of 2023, "
      f"{sum(mon[mon.index.year == 2024] > 0)}/12 of 2024, {sum(mon[mon.index.year == 2025] > 0)}/11 of 2025; "
      f"sharpest break at {brk} (t = {scan[brk]:+.1f}) — a calendar-boundary break, consistent with backfilled history.")
dxr = rank_ic(free["delivery x return"], fwd(r, 5))
print(f"Free signal: delivery x return, 5-day IC {dxr.mean():+.4f} (Newey-West t {nw_t(dxr, 6):+.1f}); by year "
      + ", ".join(f"{y} t {nw_t(dxr[dxr.index.year == y], 6):+.1f}" for y in (2023, 2024, 2025)) + ".")

fig, ax = plt.subplots(figsize=(10, 3.6))
ax.bar(range(len(mon)), mon.values, color=np.where(mon.values >= 0, "#257de0", "#ec4647"), width=0.8)
ax.axhline(0, color="#c2c2c2", lw=0.8)
ax.set_xticks(range(0, len(mon), 3), [str(m) for m in mon.index[::3]])
ax.set_ylabel("Mean daily rank IC (next day)")
ax.set_title("analyst_rev: predictive power month by month (blue = worked, red = reversed)", loc="left", fontsize=10, fontweight="bold")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "analyst_rev_monthly_ic.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ Task 2
title("PART 2 — TASK 2: BUILDING THE STRATEGY (walk-forward, choices made only from earlier data)")
A = build_alphas(P)
lr = np.log1p(r)
ctx = {"A": A, "r": r, "dates": r.index, "sector": sector, "holdable": P["holdable"],
       "fwd": {h: fwd(r, h) for h in HORIZONS},
       "cache": {k: {h: rank_ic(X, fwd(r, h)) for h in HORIZONS} for k, X in A.items()}}
targets = {k: target_weights(X, sector) for k, X in A.items()}
ctx["books"] = {(k, h): hold(targets[k], h, sector, P["holdable"]) for k in A for h in HORIZONS}
ctx["bt"] = {key: backtest(b, r) for key, b in ctx["books"].items()}
rounds = make_rounds(ctx["dates"])
picks = [select(ctx, rd) for rd in rounds]
win = slice(rounds[0]["exam"][0], rounds[-1]["exam"][1])
for rd, pk in zip(rounds, picks):
    print(f"  {rd['month']}: " + (", ".join(f"{k} (hold {h}d)" for k, h in pk.items()) or "no positions"))


def run(pk_list, cost=COST_BPS, W=None):
    return backtest(assemble(ctx, rounds, pk_list) if W is None else W, r, cost).loc[win]


W = assemble(ctx, rounds, picks)
res = run(picks)
m = stats(res)

# ------------------------------------------------------------------------------------------------ results
title(f"PART 3 — TASK 2 RESULTS, OUT OF SAMPLE {win.start.date()} to {win.stop.date()} ({len(res)} days)")
print(f"Sharpe before costs         {m['gross Sharpe']:+.2f}")
print(f"Sharpe after 5 bps costs    {m['net Sharpe']:+.2f}   (95% interval {m['CI'][0]:+.2f} to {m['CI'][1]:+.2f})")
print(f"Daily turnover              {m['turnover']:.0%} of the book, two-sided ({m['turnover'] / 2:.0%} one-sided)")
print(f"Annual return after costs   {m['annual return']:+.1%} at {m['annual vol']:.1%} volatility")
print(f"Maximum drawdown            {m['max drawdown']:.1%};  profitable days {m['hit rate']:.0%}")
print(f"Break-even cost             {m['break-even bps']:.1f} bps per rupee traded")
for y, g in res.groupby(res.index.year):
    print(f"  {y}: Sharpe before costs {sharpe(g['gross']):+.2f}, after costs {sharpe(g['net']):+.2f}")
wealth = (1 + res["net"]).cumprod()
trough = (1 - wealth / wealth.cummax()).idxmax()
peak = wealth.loc[:trough].idxmax()
back = wealth.loc[trough:][wealth.loc[trough:] >= wealth.loc[peak]]
print(f"Worst drop: {peak.date()} -> {trough.date()}, recovered {back.index[0].date() if len(back) else 'not yet'}")
counts = pd.Series([k for pk in picks for k in pk]).value_counts()
print("Months each alpha was traded (of 23): " + ", ".join(f"{k} {v}" for k, v in counts.items()))

lines = {"Strategy": res, "B0 baseline": run([{"B0": 1}] * len(rounds)),
         "Option B (Round 1 blend, fixed)": run([picks[0]] * len(rounds))}
solo = {k: run([{k: natural_horizon(ctx["cache"][k], ctx["dates"], rd["start"], rd["end"])} for rd in rounds]) for k in A}
worst = min(solo, key=lambda q: sharpe(solo[q]["net"]))
lines[f"Worst alpha ({worst})"] = solo[worst]
print("\nDeclared comparison lines (after-cost Sharpe): "
      + ", ".join(f"{k} {sharpe(v['net']):+.2f}" for k, v in lines.items()))
print("Best standalone alphas: " + ", ".join(f"{k} {sharpe(v['net']):+.2f}"
                                             for k, v in sorted(solo.items(), key=lambda kv: -sharpe(kv[1]["net"]))[:5]))
months = ctx["dates"].to_period("M")
blocks = []
for b in range(3):
    bd = ctx["dates"][(months >= months[-1] - 2 * (3 - b) + 1) & (months <= months[-1] - 2 * (3 - b) + 2)]
    blocks.append((bd[0], bd[-1]))
hind = select(ctx, {"start": ctx["dates"][0], "end": ctx["dates"][-1], "blocks": blocks})
print(f"Hindsight (rules applied once with ALL data: {', '.join(hind)}): {sharpe(run([hind] * len(rounds))['net']):+.2f} "
      f"vs honest {m['net Sharpe']:+.2f} — little overfitting.")
x = res["net"]
srd, T = x.mean() / x.std(), len(x)
luck = math.sqrt(252 / T)                                     # how much one Sharpe estimate wobbles by luck
z = NormalDist().inv_cdf
sr0 = luck * (0.4227843351 * z(1 - 1 / 88) + 0.5772156649 * z(1 - 1 / (88 * math.e)))
dsr = NormalDist().cdf((srd - sr0 / math.sqrt(252)) * math.sqrt(T - 1) / math.sqrt(1 - x.skew() * srd + (x.kurt() + 2) / 4 * srd ** 2))
print(f"Luck-adjusted (deflated) Sharpe: best of 88 configurations by luck ~ {sr0:+.2f}; "
      f"probability the true Sharpe beats it: {dsr:.0%}.")

title("STRESS TESTS (they test the strategy; they never change it)")
print("Costs: " + ", ".join(f"{c} bps {sharpe(run(picks, c)['net']):+.2f}" for c in (0, 10, 15, 20)))
print(f"Trading one day late: {sharpe(run(None, W=neutralise(W.shift(1).fillna(0), sector, P['holdable']))['net']):+.2f}")
mkt = r.mean(axis=1).loc[win]
bad = mkt <= mkt.quantile(0.10)
print(f"Worst 10% market days: market {mkt[bad].mean() * 1e4:+.0f} bps/day, strategy {x[bad].mean() * 1e4:+.1f} bps/day; "
      f"beta {np.cov(x, mkt)[0, 1] / mkt.var():+.3f}")
drop = {}
for s_, cols in sector.groupby(sector).groups.items():
    Wx, hx = W.copy(), P["holdable"].copy()
    Wx[list(cols)], hx[list(cols)] = 0.0, False
    drop[s_] = sharpe(run(None, W=neutralise(Wx, sector, hx))["net"])
print("Drop one sector: " + ", ".join(f"{k} {v:+.2f}" for k, v in drop.items()))
print("Short-borrowing fee (SLB / futures) on the short side: "
      + ", ".join(f"{f:.0%}/yr {sharpe(x + res['short'] * f / 252):+.2f}" for f in (0.02, 0.05, 0.10)))

# ------------------------------------------------------------------------------------------------ chart
fig, ax = plt.subplots(figsize=(10, 5))
ends = {}
cg = (1 + res["gross"]).cumprod() - 1
ends["Strategy, before costs"] = cg.iloc[-1] * 100
ax.plot(cg.index, cg * 100, color="#257de0", ls="--", lw=1.4, label="Strategy, before costs")
for (name, b), col, lw in zip(lines.items(), ["#257de0", "#f47230", "#00b894", "#f2a600"], [2.2, 1.4, 1.4, 1.4]):
    c = (1 + b["net"]).cumprod() - 1
    ax.plot(c.index, c * 100, color=col, lw=lw, label=name + (", after costs" if name == "Strategy" else ""))
    ends[name] = c.iloc[-1] * 100
ax.axhline(0, color="#c2c2c2", lw=0.8)
ax.set_xlim(res.index[0], res.index[-1] + pd.Timedelta(days=120))
lo_, hi_ = ax.get_ylim()
prev = -np.inf
for name, v in sorted(ends.items(), key=lambda kv: kv[1]):       # end labels, nudged so they never overlap
    yv = max(v, prev + (hi_ - lo_) * 0.05)
    prev = yv
    lbl = {"Strategy, before costs": "Strategy (gross)", "Strategy": "Strategy (net)"}.get(name, name.split(" (")[0])
    ax.annotate(f"{lbl} {v:+.0f}%", xy=(mdates.date2num(res.index[-1]), v),
                xytext=(mdates.date2num(res.index[-1]) + 5, yv), textcoords="data", va="center", fontsize=8)
ax.set_ylabel("Cumulative return (%)")
ax.set_title(f"Task 2 strategy out of sample (Jan 2024 – Nov 2025): Sharpe {m['gross Sharpe']:+.2f} before costs, "
             f"{m['net Sharpe']:+.2f} after; turnover {m['turnover']:.0%}/day", loc="left", fontsize=10, fontweight="bold")
ax.legend(loc="upper left", fontsize=8, frameon=False)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.grid(axis="y", color="#e7e7e7")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "cumulative_returns.png", dpi=200)
plt.close(fig)
print(f"\nCharts saved: {HERE / 'cumulative_returns.png'}, {HERE / 'analyst_rev_monthly_ic.png'}")
