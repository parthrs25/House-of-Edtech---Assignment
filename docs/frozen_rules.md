# Frozen Rule Set — Task 2 Strategy

> **Status: PROPOSED — awaiting approval.** Once approved, the commit that marks it FROZEN is the timestamp proving the rules existed before any exam-month result. After the 23-round run, nothing in sections 1–10 may change; any change is a new entry in `research/trial_ledger.csv`, counts toward the deflated Sharpe, and is reported in the write-up (D18).
> Details and reasons: `docs/pipeline.md` and `docs/research_notes.md` (D-numbers below).

## 1. Data and timing
- Generic cleaning before anything else: drop exact duplicates, repair decimal-shift prices, adjust splits, sell delisted stocks at their last close (`research/common.py`; D2, D22).
- A position set at the close of day *t* earns day *t+1*'s return. Close-time columns are usable at the close of *t*; `sentiment` only from the close of *t+1* (D10).
- Every rupee bought or sold costs 5 bps (the brief).

## 2. Alpha library
- Exactly the 22 pre-registered variants in `research/alphas.py` (B0, F1–F6, V1–V3). No additions (D28).

## 3. Portfolio recipe (identical for every alpha)
- Winsorise the cross-sectional z-score at ±3 → z-score within each sector → scale to gross 1 (₹0.50 long, ₹0.50 short).
- Hold each day's book for *h* days with overlapping 1/*h* tranches; close anything not holdable; re-neutralise; gross back to 1 (`research/portfolio.py`; D29).

## 4. Holding period *h\**
- Chosen from {1, 3, 5, 10} days on the relevant learning data only, using only stamps whose returns are complete inside it (purge): the longest horizon whose Newey–West t is within 10% of the best positive one; no positive evidence → 1 day.

## 5. Validation — nested expanding-window walk-forward
- 23 monthly exam rounds, January 2024 → November 2025 (490 trading days).
- Learning window: 2 January 2023 → the day before the exam month (first round: 12 months).
- Practice tests: the last 6 months of the learning window, as three 2-month blocks; each block's *h\** is chosen from the data before it.

## 6. Selection in each round (`research/walkforward.py`, `select`)
- Practice score = mean of the alpha's net Sharpe on the 3 practice tests; a test with no trading counts as 0.
- Rank by practice score; walk down the ranking; admit up to **K = 3** alphas that pass all gates:
  - **G1:** practice score above B0's **and above 0** (B0 is the benchmark, never a candidate) (D32).
  - **G2:** positive IC in at least 2 of the 3 practice tests.
  - **G3:** after removing, each day, the reversal base (B0, F1_k1, F1_k5 — B0 only for F1; none for B0) and already-admitted alphas, the remainder predicts on the learning window with Newey–West t > 2.
  - **G4:** absolute signal correlation with every already-admitted alpha below 0.5.
- Ties are broken by registry order. Fewer than 3 pass → trade those; none pass → no positions that month.
- Each admitted alpha is held for its *h\** chosen on the full learning window.

## 7. Combining (`combine`, `assemble`) (D33)
- Equal-weight average of the admitted alphas' books, each at its own *h\**, re-neutralised (sector- and dollar-neutral, gross 1). No extra cost-control layer, no fitted weights.
- One continuous book: positions carry over between months; every change, including switching alphas, pays 5 bps.

## 8. Engine (`research/backtest.py`; D30)
- Profit per ₹1 of capital from yesterday's book; drifted pre-trade weights; two-sided turnover; costs on the day traded; day 1 pays to build the book.

## 9. Official strategy
- **Option A — monthly re-selection** (sections 1–8), traded daily at the close.

## 10. Declared comparison lines (same 490 days, same engine)
1. **B0 baseline** — raw 1-day reversal, held 1 day (D6).
2. **Worst alpha** — each of the 22 run on its own through the same walk-forward (its own *h\** each round); the lowest out-of-sample net Sharpe is shown as a floor (D6).
3. **Option B — fixed blend** — Round 1's picks (V1a held 1 day + F4b held 5 days, chosen on 2023 data only), never changed.

## 11. What will be reported (Task 2)
- Gross and net Sharpe with a 95% interval, daily turnover (two-sided), annual return and volatility, maximum drawdown and its length, hit rate, break-even cost, and a 2024 / 2025 table.
- A cumulative-return chart of the 490 exam days: Option A gross and net, plus the three comparison lines.
- The "who got picked" table for all 23 rounds, the in-sample vs out-of-sample gap, and a deflated Sharpe using `research/trial_ledger.csv`.

## 12. Stress tests (Stage 8 — evaluation only, they cannot change the strategy)
- Costs 0–25 bps and break-even; one-day execution delay; worst market days and high-volatility days (these three go in the write-up); tail-risk profile; concentration and sensitivity checks. Proposal P2 (short-borrowing fee) is decided at Stage 8.
