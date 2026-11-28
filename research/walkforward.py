"""Stages 6-7 — the nested expanding-window walk-forward (docs/pipeline.md §1.1, Stages 6-7).

Outer loop: 23 monthly exam rounds, Jan 2024 -> Nov 2025. Inner loop: three 2-month practice tests
inside each round's learning window. Every choice in a round uses only data dated before its exam month.

Efficiency without look-ahead: every alpha's book is built once for each holding period and run
through the engine once. A day's profit depends only on information up to that day, so a practice
test simply slices those daily results; Stage 6's test 6 re-checks this by scrambling the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import run_backtest
from common import newey_west_t, rank_ic, xs_residual
from portfolio import HORIZONS, hold, horizon_ic_cache, natural_horizon, neutralise, target_weights

# ----------------------------------------------------------------------------- frozen settings (§1.1)
FIRST_EXAM = "2024-01"
PRACTICE_BLOCKS, BLOCK_MONTHS = 3, 2
K = 3                         # alphas admitted per round
G3_MIN_T = 2.0                # uniqueness: residual IC t-stat on the learning window
G4_MAX_CORR = 0.5             # redundancy: |signal correlation| with already-admitted alphas
REVERSAL_BASE = ["B0", "F1_k1", "F1_k5"]


def make_rounds(dates: pd.DatetimeIndex) -> list[dict]:
    """Exam month, learning window and the three practice blocks (oldest first) for every round."""
    months = dates.to_period("M")
    rounds = []
    for m in months.unique():
        if m < pd.Period(FIRST_EXAM, "M"):
            continue
        exam, learn = dates[months == m], dates[months < m]
        blocks = []
        for b in range(PRACTICE_BLOCKS):
            lo = m - BLOCK_MONTHS * (PRACTICE_BLOCKS - b)
            bd = dates[(months >= lo) & (months <= lo + BLOCK_MONTHS - 1)]
            blocks.append((bd[0], bd[-1]))
        rounds.append({"exam_month": str(m), "exam_start": exam[0], "exam_end": exam[-1],
                       "learn_start": dates[0], "learn_end": learn[-1], "blocks": blocks})
    return rounds


def precompute(P: dict, A: dict) -> dict:
    """Causal ingredients shared by all rounds: IC caches, forward returns, and every alpha's book and
    daily engine results for each holding period."""
    r, sec, hd = P["r"], P["sector"], P["holdable"]
    lr = np.log1p(r)
    pre = {"A": A, "r": r, "dates": r.index, "sector": sec, "holdable": hd,
           "cache": {k: horizon_ic_cache(X, r) for k, X in A.items()},
           "fwd": {h: np.expm1(lr.rolling(h).sum().shift(-h)) for h in HORIZONS}}
    targets = {k: target_weights(X, sec) for k, X in A.items()}
    pre["books"] = {(k, h): hold(targets[k], h, sec, hd) for k in A for h in HORIZONS}
    pre["bt"] = {key: run_backtest(b, r) for key, b in pre["books"].items()}
    return pre


def _sharpe0(x: pd.Series) -> float:
    """Annualised Sharpe, but a stretch with no trading (e.g. V1b's gate off) counts as 0, not 'skip'."""
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 1 and x.std() > 0 else 0.0


def _purged_end(dates: pd.DatetimeIndex, end, h: int):
    """Last stamp whose h-day forward return is complete on or before `end`."""
    i = dates.get_loc(pd.Timestamp(end)) - h
    return dates[i] if i >= 0 else None


def practice_scores(pre: dict, k: str, rnd: dict) -> list[dict]:
    """For each practice block: h* from the data before the block, the alpha's net Sharpe on the block,
    and its mean IC on the block at h* (stamps whose returns fall inside the block only)."""
    dates, out = pre["dates"], []
    for b0, b1 in rnd["blocks"]:
        before = dates[dates < b0][-1]
        h, _ = natural_horizon(pre["cache"][k], dates, rnd["learn_start"], before)
        net = pre["bt"][(k, h)]["net"].loc[b0:b1]
        last = _purged_end(dates, b1, h)
        ic = pre["cache"][k][h].loc[b0:last].mean() if last is not None and last >= b0 else np.nan
        out.append({"block": f"{b0:%b %Y}–{b1:%b %Y}", "h": h, "sharpe": _sharpe0(net), "ic": ic})
    return out


def uniqueness_t(pre: dict, k: str, others: list[str], rnd: dict, h: int) -> float:
    """G3: Newey-West t of the IC of what is left of alpha k after removing, each day, the reversal base
    and already-admitted alphas — learning window only, purged at horizon h."""
    s, e = rnd["learn_start"], rnd["learn_end"]
    last = _purged_end(pre["dates"], e, h)
    y = pre["A"][k].loc[s:last]
    resid = xs_residual(y, [pre["A"][j].loc[s:last] for j in others]) if others else y
    ic = rank_ic(resid, pre["fwd"][h].loc[s:last])
    return newey_west_t(ic, lags=max(6, h - 1))


def reversal_base_for(k: str) -> list[str]:
    if k == "B0":
        return []
    if k.startswith("F1"):
        return ["B0"]
    return REVERSAL_BASE


def select(pre: dict, rnd: dict) -> dict:
    """Stage 6 for one round: score all alphas on the practice tests, rank by mean practice net Sharpe,
    admit up to K that pass G1-G4 in rank order. Fully automatic — no human choice inside the loop."""
    A, dates = pre["A"], pre["dates"]
    scores = {k: practice_scores(pre, k, rnd) for k in A}
    mean = {k: float(np.mean([b["sharpe"] for b in v])) for k, v in scores.items()}
    order = sorted(A, key=lambda k: -mean[k])
    s, e = rnd["learn_start"], rnd["learn_end"]
    admitted, log = [], []
    for k in order:
        row = {"alpha": k, "practice Sharpe": mean[k],
               "blocks positive IC": sum(bool(b["ic"] > 0) for b in scores[k])}
        h_final, _ = natural_horizon(pre["cache"][k], dates, s, e)
        row["h* (full window)"] = h_final
        if len(admitted) >= K:
            row["decision"] = "not reached (top 3 already filled)"
            log.append(row)
            continue
        if k == "B0" or mean[k] <= max(mean["B0"], 0.0):      # G1: beat B0 AND make money after costs
            row["decision"] = ("fails G1 (practice Sharpe not above both B0 and 0)" if k != "B0"
                               else "baseline (benchmark, not a candidate)")
            log.append(row)
            continue
        if row["blocks positive IC"] < 2:
            row["decision"] = "fails G2 (positive IC in fewer than 2 of 3 practice tests)"
            log.append(row)
            continue
        corr = {j: abs(rank_ic(A[k].loc[s:e], A[j].loc[s:e]).mean()) for j in admitted}
        if any(c >= G4_MAX_CORR for c in corr.values()):
            row["decision"] = f"fails G4 (too similar to {max(corr, key=corr.get)}: correlation {max(corr.values()):.2f})"
            log.append(row)
            continue
        t3 = uniqueness_t(pre, k, reversal_base_for(k) + admitted, rnd, h_final)
        row["G3 t"] = t3
        if not t3 > G3_MIN_T:
            row["decision"] = f"fails G3 (unique part t = {t3:+.2f}, needs > {G3_MIN_T:.0f})"
            log.append(row)
            continue
        row["decision"] = "**admitted**"
        admitted.append(k)
        log.append(row)
    return {"round": rnd["exam_month"], "admitted": admitted,
            "h": {k: natural_horizon(pre["cache"][k], dates, s, e)[0] for k in admitted},
            "log": pd.DataFrame(log).set_index("alpha"), "scores": scores}


# ----------------------------------------------------------------------------- Stage 7: combine & assemble
def combine(pre: dict, picks: dict[str, int]) -> pd.DataFrame:
    """Equal-weight average of the admitted alphas' books, each held for its own h*, then re-neutralised
    to sector- and dollar-neutral with gross 1. Opposite trades between alphas cancel before trading.
    No admitted alpha -> an empty book (no positions)."""
    if not picks:
        return pd.DataFrame(0.0, index=pre["dates"], columns=pre["r"].columns)
    book = sum(pre["books"][(k, h)] for k, h in picks.items()) / len(picks)
    return neutralise(book, pre["sector"], pre["holdable"])


def assemble(pre: dict, rounds: list[dict], picks_by_round: list[dict[str, int]]) -> pd.DataFrame:
    """Stitch the monthly choices into ONE book: during each exam month, hold that round's combined book.
    The engine then charges every change, including switches between months (positions carry over)."""
    W = pd.DataFrame(0.0, index=pre["dates"], columns=pre["r"].columns)
    for rnd, picks in zip(rounds, picks_by_round):
        exam = slice(rnd["exam_start"], rnd["exam_end"])
        W.loc[exam] = combine(pre, picks).loc[exam].to_numpy()
    return W


def ledger_rows(sel: dict) -> list[dict]:
    """Trial ledger (D14): every alpha x practice test the round considered, with the round's decision."""
    rows = []
    for k, blocks in sel["scores"].items():
        decision = sel["log"].loc[k, "decision"] if k in sel["log"].index else ""
        for b in blocks:
            rows.append({"round": sel["round"], "alpha": k, "practice test": b["block"], "holding days": b["h"],
                         "practice net Sharpe": b["sharpe"], "practice IC": b["ic"], "decision": decision})
    return rows
