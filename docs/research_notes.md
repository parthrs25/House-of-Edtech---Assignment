# Quantitative Strategy Research Notes — Literature, Decision Log & Project Pipeline

> **Purpose:** The project's single record of *what we know* (literature + data forensics), *what we decided*, *why*, and *how we will build it*. Everything maps to `data.csv` (40 anonymised Indian equities, 750 trading days, closing-price execution, 5 bps cost per rupee traded).
> **Version:** v2 (2026-11-27). v1 = the original draft; `git log -p docs/research_notes.md` shows every change.
> **Role:** reference **and pre-registration** document. The alpha hypotheses in §5 are written down *before* any backtest is run, so the later selection of "top alphas" is auditable.
> **Submission note:** internal working reference; it will **not** go in the final `<Full_Name>.zip` (which takes only `writeup.pdf`, `code.py`, `ai_log.pdf`).
> **Reading order:** §0 decision log → §1 constraints & data traps → §2 literature → §3 corrections to v1 → §5 alpha library → §6 pipeline.

---

## 0. Decision & Change Log

| ID | Date | Decision / change | Why | Status |
|---|---|---|---|---|
| D1 | 2026-11-27 | v1 notes are treated as a reference, not a to-do list. Alpha ideas were re-derived from an independent literature search (§2). | Avoid anchoring on one pre-formed plan; v1 contained citation and theory errors (§3). | Done |
| D2 | 2026-11-27 | Mandatory data-cleaning rules adopted (§1.2): dedupe, STK18 split-adjust, STK11 bad-tick repair, STK17 delisting exit, restore the `date` header (see Q1). | Two corrupted price events create fake −50% / +930% / −90% returns that contaminate every return-based signal. | Adopted |
| D3 | 2026-11-27 | All preliminary statistics in v1 (ICs, correlations, drift) are marked **stale — recompute after cleaning**. | The STK18 split day is a −50% "move" on 26% delivery — exactly the low-delivery bucket the delivery×return idea relies on. | **Done** — drift (Stage 0), same-day vs tradable ICs (Stage 1), delivery × return and analyst_rev by year (Stage 2) |
| D4 | 2026-11-27 | Citation fixes: withdrawn paper removed, wrong title corrected, unverified references flagged (§3, §9). | Every citation in the write-up must survive interview scrutiny. | Done |
| D5 | 2026-11-27 | Cost-control theory corrected: proportional costs (our 5 bps) → **no-trade band** is the theoretically matched tool. Partial rebalancing (Gârleanu–Pedersen) is the *quadratic*-cost solution and is kept only as a comparator. Smoothing, bands and partial rebalancing are tested as **alternatives, not stacked**. | Classic proportional-cost theory; GP (2013) assumptions; arXiv 2411.07949. | Adopted |
| D6 | 2026-11-27 | Baseline = **pre-declared** raw 1-day reversal (B0) as the official benchmark. The **worst** of the 22 alphas (by out-of-sample net Sharpe) is also shown, as a reference floor only. | B0 is fixed in advance, so improvements are not inflated by picking the floor after the fact; the worst alpha adds context. (O1, user decision) | Adopted |
| D7 | 2026-11-27 | Validation = **nested, expanding-window walk-forward** over the whole sample (§6.1), replacing the earlier "locked 2025 holdout" proposal. Outer loop: monthly test folds, Jan 2024 → Nov 2025 (23 folds, 490 out-of-sample days). Inner loop: time-ordered validation blocks inside each training window, used for all selection and tuning. | User proposal (O2). It evaluates the *whole selection procedure* out of sample over ~2 years instead of one 228-day window, and respects time order. A locked 2025 holdout would not be pristine anyway: v1 already computed 2025 statistics. | Adopted |
| D8 | 2026-11-27 | Only the top-K (K = 3) alphas from the dev tournament are optimised; all others are reported but frozen. | Project requirement; also limits degrees of freedom. | Adopted |
| D9 | 2026-11-27 | Signal-combination default = **equal weight** of standardised signals; fitted (IC) weights allowed only if shrunk ≥ 50% toward equal. | With short histories, equal weight beats fitted weights out of sample. | Adopted |
| D10 | 2026-11-27 | `sentiment` is never used at its same-day value. It is tested (i) at its legal lag, (ii) as a news/no-news conditioner of reversal, (iii) as a price-orthogonal residual. | Its same-day correlation is a timing illusion; Chan (2003) / Tetlock give a legitimate channel. | Adopted |
| D11 | 2026-11-27 | The 2025 `analyst_rev` break is tested for a **backfill** explanation alongside decay/crowding. | Backfilled history is the most common failure mode of vendor trial data, and it changes the "would you pay?" answer. | Adopted |
| D12 | 2026-11-27 | `retail_flow` is tested in both signs and as a conditioner before being called noise. | Post-2021 literature finds retail flow either dead or contrarian. | Adopted |
| D13 | 2026-11-27 | Dropped: strategy-level volatility timing, ML/RL signal weighting (e.g. PPO), changepoint models. MAX/lottery = low priority. | T = 750, N = 40 is far too little data; vol-managed portfolios fail OOS; break-date CIs span decades. | Adopted |
| D14 | 2026-11-27 | Every backtest run is appended to a trial ledger; the final strategy reports a deflated Sharpe ratio using the ledger's trial count. | Multiple-testing control and audit trail. | Adopted |
| D15 | 2026-11-27 | Treat the file as an **unbalanced long panel** keyed by (`date`, `ticker`). Primary statistic = **per-date cross-sectional rank IC**; inference on the 744-day IC series (Fama–MacBeth style, Newey–West for overlapping horizons). Pooled-row correlations and t = IC·√N are never used. Clean *before* any cross-sectional operation. | One bad cell contaminates both its stock's time series and its day's cross-section. Pooled Pearson doubles on raw data (0.067 vs 0.031 clean) while per-date rank IC barely moves (0.0298 vs 0.0295). Rows on the same date are not independent. (§1.3) | Proposed |
| D16 | 2026-11-27 | Working assumption: the panel is **synthetic, with deliberately planted data errors** (one of each type). Data hygiene is reported as a Task 1 finding, and the "real money" verdict carries a synthetic-data caveat. | Gaussian returns (excess kurtosis 0.16–0.17), only 3 of 29,749 stock-days with an absolute return above 8%, vendor columns exactly N(0,1), perfectly balanced 8 stocks per sector. (§1.3) | Proposed |
| D17 | 2026-11-27 | Walk-forward warm-up = **12 months** (first test month Jan 2024), not 2 months. | The strongest signal's per-date rank IC has daily std 0.156, so its t-stat after 2 / 6 / 12 months of training is 1.2 / 2.1 / 3.0. Shorter warm-ups select alphas on noise. | Adopted (approved 2026-11-28) |
| D18 | 2026-11-27 | Walk-forward settings (warm-up, fold length, inner blocks, purge, K = 3, gates) are **frozen before the first run**. Any later change is a new ledger entry and counts toward the deflated Sharpe. | Nested CV removes selection bias *inside* the loop, but not researcher choices *outside* it (e.g. re-running with a different warm-up until the result looks good). | Adopted |
| D19 | 2026-11-27 | Scope = **all 20** pre-registered variants (O3). Tournament ranking = **net Sharpe at each alpha's natural horizon** $h^*$ (O4), scored on inner-validation blocks. | User decisions. V1–V3 are needed for the Task 1 verdict anyway; the natural horizon is fair to slow signals. | Adopted |
| D20 | 2026-11-28 | The step-by-step operational plan lives in `docs/pipeline.md` (the user's pipeline, updated after review). This file keeps the evidence and the decisions. | One place for "how", one for "why". | Adopted |
| D21 | 2026-11-28 | If fewer than 3 alphas pass the gates in a round, trade only those that pass; if none pass, hold no positions that month. Plateau choice is a fixed rule: the simplest setting within 10% of the best practice-test score. | The walk-forward loop must be fully defined before its first run (D18); no human judgment inside the loop. | Proposed — confirm at Checkpoint 6 |
| D22 | 2026-11-28 | The `xdate` header was an accidental local edit by the user, not a vendor-data problem; header restored to `date`. | Correct the record (Q1). | Done |
| D23 | 2026-11-28 | Proposal P1 resolved. **Added before any test:** trend alphas F6a/F6b (scope 20 → 22 trials); Stage 0 context charts (sector trends, market volatility over time, weekly view); Stage 2 sentiment "jumpiness" check. **Rejected:** calendar patterns. | F6 fills the only gap in the library (no longer-horizon trend bet), trades slowly (cheap under 5 bps), and should diversify the reversal family. Calendar effects cancel in a dollar-neutral book, and the synthetic calendar has none. Writing F6 down before testing keeps the answer sheet closed. | Adopted |
| D24 | 2026-11-28 | Stage 2 provisional Task 1 verdicts: `sentiment` **do not pay** (timing illusion, no tradable or risk information); `retail_flow` **do not pay** (noise; its sign flips between years); `analyst_rev` **conditional** (strong 2023–24, break exactly at Jan 2025, no live evidence). Final verdicts after the vendor alphas (V1b, V2b/V2c, V3b) are scored in the walk-forward rounds. | Full-sample description only; the alpha tests are still to come. | Adopted (approved at Checkpoint 2) |
| D25 | 2026-11-28 | Standing rule from the user: at every stage, look for improvements that make results more trustworthy or the code simpler — never ones that add complexity. | Keep the project lean (the brief rewards reasoning, not length) while still fixing weaknesses as they are found. | Adopted |
| D26 | 2026-11-28 | Stage 3 implementation: one alpha registry (`research/alphas.py`); every signal masked to the days its stock trades; one shared look-ahead helper (`common.scramble_after`) used by Stages 1 and 3, scrambling open/high/low/close independently. | The first version of the look-ahead test scaled each day's four prices by the same factor, so signals built from within-day ratios (F2a, F3) never saw the scrambled future and could not have been caught leaking. Without the trading mask, F6 would have produced STK17 signals for 5 days after its exit. | Adopted |
| D27 | 2026-11-28 | The 22 variants are really about 10 distinct ideas: B0, F1_k1, F2a− and F3 are one reversal family (signal correlation 0.8–1.0); F6a/F6b 0.95; V1a/V1b identical when the gate is on; F4a/F4b 0.68; V2a with V2b/V2c 0.5–0.7. | Gate G4 (correlation < 0.5) therefore admits at most one member of each family per round — no rule change needed; recorded so the "who got picked" table is read correctly. | Noted |
| D28 | 2026-11-28 | **Alpha library frozen at 22.** New alpha ideas go to a "future research" list or Task 3, and are not tested on this file. | Stages 1–2 have already shown which columns predict on the full sample; an alpha designed now would be shaped by those results (look-ahead bias at the research level). Every data column is already covered by at least one pre-registered idea. | Adopted |
| D29 | 2026-11-28 | Stage 4 recipe rules: (a) positions are closed at a delisted stock's last close (`holdable` flag); (b) $h^*$ = the longest of {1, 3, 5, 10} days whose learning-window t is within 10% of the best positive one, with a purge so no return beyond the window is used; (c) books are rescaled to gross 1 after tranche averaging, so turnover is reported per rupee invested. | (a) A position set at a final close would otherwise need a next-day price that does not exist. (b) Same 10% rule as the plateau choice; prefers the cheaper option. (c) Comparable books across alphas. Correction: earlier chat said a 5-day hold means "about 5× less trading" — per rupee invested it is about half; Sharpe and break-even are unaffected. | Adopted |
| D30 | 2026-11-28 | Engine accounting: profit per ₹1 of capital = Σ yesterday's weight × today's return; positions drift with prices and are re-expressed per ₹1 of current capital before trading; turnover is two-sided (buys + sells) and costs 5 bps per rupee on the day traded; day 1 pays to build the book; positions carry over (switching alphas is charged); no forced sale on the last day; any book holding a stock into a day with no price is refused. | Exact, simple and matches the brief ("every rupee bought or sold costs 5 bps"). Verified against a slow step-by-step reference to 1e-18. | Adopted |
| D31 | 2026-11-28 | Short-borrowing-fee stress test (proposal P2) deferred to Stage 8. | User decision: stress tests are decided together in their own stage. | Done at Stage 8 (D35) |
| D32 | 2026-11-28 | Stage 6 rule refinements before any run: (a) **G1 = practice Sharpe above B0's and above 0**; (b) a practice test in which an alpha does not trade (V1b gate off) counts as Sharpe 0, not as missing; (c) equal practice scores are broken by registry order; (d) the 23-round run is launched once, after Stage 7. | (a) B0 scores about −3 in practice because daily trading is costly, so "beat B0" alone would let money-losing alphas through. (b) Otherwise an alpha could skip its bad months. (d) Running the loop before all rules exist and then adjusting would be selection on the answer sheet (D18). | Adopted (approved at the Stage 6 review) |
| D33 | 2026-11-28 | Task 2 framing and Stage 7: (a) the official strategy is **Option A, monthly re-selection** — one strategy (one book, one P&L) traded daily, with the choice of alphas made monthly; (b) Stage 7 simplified to an equal-weight blend of the admitted alphas, each at its own holding period, with no extra cost-control bake-off and no fitted weights; (c) comparison lines declared before the run: B0, the worst alpha, and **Option B** (Round 1's fixed blend V1a + F4b, chosen on 2023 only); (d) full rule set frozen in `docs/frozen_rules.md`; (e) trial ledger created. | (a) Matches "build one daily long-short strategy" while keeping the honest walk-forward. (b) Fewer choices made on noisy practice tests, shorter code. (c) Declaring the lines first rules out cherry-picking. Re-picking alphas daily was considered and rejected: the inputs barely change day to day, so it would mostly add switching costs and luck. | Adopted (user approval 2026-11-28; `docs/frozen_rules.md` FROZEN 2026-11-28) |
| D34 | 2026-11-28 | **The 23-round run, executed once under the frozen rules (freeze commit `6679c94`).** Out of sample, Jan 2024 → Nov 2025 (490 days): after-cost Sharpe **+2.20** (95% CI +0.96 to +3.55), before costs +3.36, daily turnover 51% (two-sided), +12.1% a year after costs at 5.5% volatility, maximum drawdown 3.2%, break-even cost 14.5 bps. 2024 +3.37, 2025 +0.97. `analyst_rev` (V1a) was picked in every month up to Feb 2025 and then dropped; delivery × return (F4a/F4b) carried 2025. Comparisons: B0 −2.17, Option B (fixed blend) +2.32 with no meaningful difference from the strategy (t = 0.01), worst alpha F2a+ −4.49; hindsight selection +2.31 (a small in-sample gap). **Correction:** the luck-adjusted (deflated) Sharpe first used the spread of the 88 configurations' own Sharpes as the luck spread (bar +3.90, DSR 1%); that spread mostly reflects real cost differences, not luck. Corrected with Stage 1's measured luck spread (±0.75 over 490 days; theory 0.72): bar +1.86, **DSR 68%**. Strategy and results untouched. | Record of the run; the correction affects an evaluation statistic only. | Adopted |
| D35 | 2026-11-28 | **Stress tests on the frozen strategy (nothing changed).** Costs: after-cost Sharpe +1.04 at 10 bps, −0.12 at 15 bps, break-even 14.5 bps (2.9× the brief). One-day delay: +2.42 (slightly better — the core signal pays off over days 2–10; also evidence of no hidden look-ahead). Market: beta +0.017, still positive on the worst 10% of market days. Tail: worst day −0.94%, VaR95 0.52%, maximum drawdown 3.2%. Concentration: +1.76 to +2.26 dropping any sector, +1.99 without the best stock (which contributed 3.1% of 36% gross profit). Neighbouring settings (K, G3, G4): +2.16 to +2.46, a flat plateau. Short-borrowing fee: +2.02 / +1.75 / +1.29 at 2% / 5% / 10% a year. After the run the user asked whether the results should be "made nicer"; the decision was **no post-hoc changes** — any change designed after seeing the exam months would be look-ahead, and there is no unseen data left to test it. | Evaluation only; supports the Task 2 "real money" answer. | Adopted |
| D36 | 2026-11-28 | `Parth_Raj_Singh/code.py` is the single source of the write-up's numbers: one self-contained file (pandas, numpy, matplotlib) that rebuilds the cleaning, 22 alphas, recipe, engine, walk-forward, results, stress tests and both charts in about 9 seconds, reproducing the research pipeline exactly (same 23 monthly picks, Sharpe +3.36 / +2.20, turnover 51%). The one difference: its luck-adjusted Sharpe uses the textbook luck spread √(252/T) = 0.72 instead of Stage 1's simulated 0.75, giving **72%** instead of 68%. A results table from another source shared by the user was compared but **not used**; numbers in the write-up come only from `code.py`. | One file the graders can run; one consistent set of numbers. | Adopted |
| D37 | 2026-11-28 | Deliverables packaged as `Parth_Raj_Singh.zip`: `code.py` (prints every number in the write-up), `writeup.pdf` (2 pages, conclusions first, one cumulative-return chart), `ai_log.pdf` (under half a page; lists Claude Code and Antigravity). **Task 3 = power demand:** Grid-India daily demand and generation by fuel plus IEX spot prices, first tested against Coal India's monthly dispatch release, then a winners-minus-losers ripple (power sellers and the exchange, AC makers vs power-hungry factories). | Chosen by the user because it mirrors the strategy's long-short logic; given a dated company event to test against, like the VAHAN option. | Done |

---

## 1. Dataset & Execution Constraints

### 1.1 Constraints (from `Assignment_Brief.pdf`)

| Constraint | Specification | Design implication |
|---|---|---|
| **Universe & span** | 40 anonymised stocks, 5 sectors × 8, `2023-01-02` → `2025-11-14` (750 trading days) | Small N and short T → **high overfitting risk**. Few parameters, economically motivated, fixed in advance. |
| **Execution** | Buy/sell at the close (15:30), long or short, only with information known at that moment | A position set at close *t* earns the close-to-close return *t → t+1*. `sentiment` (published 07:00 on *t+1*) can first be traded at close *t+1*, so its earliest return is close(*t+1*) → close(*t+2*). |
| **Transaction cost** | 5 bps per rupee bought or sold | Turnover is first-order. Trading 100% of the gross book per day ($\sum_i \lvert \Delta w_i \rvert = 1$) costs 5 bps/day ≈ 12.6%/yr of gross. |
| **Market drift** | Strong positive drift: +0.111%/day equal-weight, 36 of 40 stocks up — **confirmed on cleaned data** (Stage 0, 2026-11-28) | Enforce **dollar neutrality** and **sector neutrality** so market/sector beta is never mistaken for alpha. |
| **Effort & format** | ~60 min expected; 2-page write-up; code must run top-to-bottom on `data.csv` | Exploration may be broad, but `code.py` and `writeup.pdf` must stay lean. Conclusions first. |

### 1.2 Data-quality findings & cleaning rules (NEW in v2)

Scan performed 2026-11-27 on the raw file (29,831 rows).

| # | Issue | Evidence | Cleaning rule |
|---|---|---|---|
| Q1 | The repo copy's header read `xdate` — an **accidental local edit**, not a vendor problem (corrected 2026-11-28) | The vendor's original header is `date` | Header restored to `date` in the repo; code accepts either name. |
| Q2 | **42 exact duplicate rows** (28 tickers affected; e.g. STK19 has 754 rows for 750 dates) | `df.duplicated().sum() == 42` | Drop exact duplicates; assert `(date, ticker)` is unique afterwards. |
| Q3 | **STK11 bad tick, 2025-01-14**: close = 6907.42 while O/H/L = 672.49 / 692.42 / 670.86 | Close lies outside [low, high]; implied return +930% then −90% next day; 6907.42 / 10 = 690.74 fits the bar | Repair close to 690.74 (÷10). Generic rule: flag any close outside [low, high]. |
| Q4 | **STK18 unadjusted 1:2 split, 2024-02-01**: prev close 6666.68 → open 3337.87 (ratio 1.997); volume roughly doubles afterwards | Gap ≈ −50% with no reversal | Divide O/H/L/C before 2024-02-01 by 2, multiply volume by 2 (`delivery_pct` is a ratio, so unchanged). Generic rule: flag overnight gaps ≈ −(1 − 1/k), k ∈ {2, 3, 4, 5, 10}, that do not revert. |
| Q5 | **STK17 delisted** — last row 2025-01-23 (540 rows) | Ticker ends early | Exit at the last close (2025-01-23), paying exit cost; weight 0 afterwards. Caveat: the true delisting price is unknown. |
| Q6 | 1 OHLC violation | Same row as Q3 | Fixed by Q3. |
| — | Checked and clean | No other absolute return > 10%, no other absolute gap > 10%, no high = low bars, no zero volume; 7 unchanged closes (benign) | — |

**Cleaning order:** Q1 → Q2 → Q3 → Q4 → compute returns → Q5 inside the backtest.

### 1.3 Panel structure — what it explains and what it does not (NEW, 2026-11-27)

`data.csv` is a **long-format, unbalanced panel**: 40 tickers × 750 dates, keyed by (`date`, `ticker`), with one ticker (STK17) ending early.

**Which data problems are panel-related?**

| Problem | Panel-related? | Comment |
|---|---|---|
| Q2 duplicates | Partly | A key violation typical of assembling a long panel (appends/merges). The panel key makes it detectable. |
| Q5 STK17 ends early | Yes | An *unbalanced* panel. The cause is a delisting event, which brings survivorship handling. |
| Q4 STK18 split | No | A corporate action. It would exist in a single-stock series too. |
| Q3 STK11 bad tick | No | A single-cell entry error (close × 10, O/H/L fine). |
| Q1 `xdate` header | No | An accidental local edit, not part of the vendor file. |

**Why the panel structure matters anyway:**
1. **Two-way contamination.** A bad cell poisons its stock's *time series* (returns, 20-day vol and rolling stats for weeks) **and** that day's *cross-section*. Example: STK11's fake +930% would inflate the PHARMA sector mean that day by ~+116%, corrupting the sector-residual return of all 7 PHARMA peers.
2. **Pooled statistics are outlier-driven.** For the delivery×return interaction against the 5-day forward return:

   | Statistic | Raw data | Cleaned data |
   |---|---|---|
   | Pooled Pearson r | +0.067 | +0.031 |
   | Per-date rank IC | +0.0298 | +0.0295 |

   Two bad cells doubled the pooled number; the per-date rank IC is unaffected.
3. **Rows are not independent.** The 40 stocks on a date share shocks, so the effective sample is ~744 dates, not ~29,500 rows. v1's t-stats are consistent with t = IC·√(pooled N) (0.037 × √29,200 ≈ 6.3; `analyst_rev` 2024: 0.048 × √~10,000 ≈ 4.8). The correct date-level test for the delivery×return interaction (cleaned) is **NW t = +5.2** — the finding survives, but the method changes for every signal (D15).

**Synthetic-data fingerprints (D16):**
- Pooled daily-return excess kurtosis is 0.16 (Gaussian = 0; real NSE stocks are strongly fat-tailed).
- Only 3 stock-days have an absolute return above 8%, out of 29,749 (corrected in Stage 0; an earlier count used a subset of days).
- `sentiment`, `analyst_rev` and `retail_flow` are each mean ≈ 0, std ≈ 1, skew ≈ 0, excess kurtosis ≈ 0.
- Exactly 8 stocks per sector.
- Overnight gaps carry only ~2% of daily return variance (std 0.30% vs 1.99% intraday) — far less than real stocks (Stage 0).
- The calendar is every weekday, **including NSE holidays** (26 Jan, 15 Aug and 25 Dec are all present).
- Every error type appears exactly once, against otherwise pristine data.

Conclusion: the errors look **deliberately planted** to test data hygiene, not like by-products of the panel format.

---

## 2. Literature Synthesis & Translation to `data.csv`

Every theme lists: the **evidence** (year and venue), what it **means for our data**, the **alphas** it motivates (IDs refer to §5), and our **confidence**.

### Theme A — Short-term reversal: only the *industry-adjusted* version still works
- **Evidence**
  - **Blitz, van der Grient & Honarvar (2024, *Journal of Portfolio Management*)**, "Reversing the Trend of Short-Term Reversal": the generic reversal premium has faded. Industry-relative and residual versions beat the generic one on risk-adjusted terms (1985–2022). Stand-alone reversal carries high trading costs; combining it with other short-term factors helps.
  - **Stosik & Zaremba (2026, *Economics Letters*; SSRN)**, 64 countries: conventional reversal earns ≈ 0. The **industry-adjusted** version earns ≈ 0.53%/month (Sharpe 0.74) and survives trading costs. Industry components mask firm-specific shocks.
  - **NY Fed Staff Report 513**: standard reversal is hurt by industry momentum; within-industry reversal outperforms. **EFMA 2024** ("Short-Term Return Reversals and Underreaction to Industry Information"): one underreaction friction produces both industry momentum *and* within-industry reversal.
  - **India**: a Nifty-50 study (Agarwal, SSRN, 2010–2025) finds 1-week reversal **loses money after realistic Indian costs**, and its volatility-regime dependence does not replicate in 2020–25. An informal 45-stock NSE backtest (GitHub) reports raw-reversal net Sharpe ≈ −0.06 at 10 bps.
- **For `data.csv`:** raw reversal is the natural **pre-declared baseline (B0)**. Sector-residual and vol-scaled reversal (F1) is the literature-endorsed improvement. With only 5 sectors, a *between*-sector momentum bet would be too concentrated, so we stay sector-neutral.
- **Alphas:** B0, F1. **Confidence:** high that F1 beats B0 gross; low that either survives costs without turnover control.

### Theme B — Overnight vs intraday returns & end-of-day pressure (NEW in v2 — uses the `open` column)
- **Evidence**
  - **Lou, Polk & Skouras (2019, *Journal of Financial Economics*)**, "A Tug of War": cross-sectional strategy profits split cleanly into overnight and intraday components, typically of **opposite sign**. Momentum profits accrue overnight. Stocks with high intraday returns subsequently have high intraday but *low overnight* returns. The authors' interpretation is different investor clienteles trading in each session.
  - **Lou, Polk & Skouras (2024 draft)**, "The Day Destroys the Night, Night Extends the Day": at the aggregate level, past overnight returns negatively forecast intraday returns.
  - **Baltussen, Da & Soebhag (2024/25; 2nd prize, Quantpedia Awards 2025)**, "End-of-Day Reversal": individual stocks show sharp cross-sectional reversals in the **last 30 minutes** of trading. The effect is mostly positive price pressure on intraday losers, driven by retail attention buying and short-seller risk management at the close.
- **For `data.csv`:** decompose $1 + r_t = (1 + g_t)(1 + n_t)$ into the overnight gap $g_t$ and the intraday move $n_t$, and test each as its own signal (F2) rather than lumping them into $r_t$. We have no intraday bars, so end-of-day pressure is proxied by the **close-location value** (F3). *That proxy is our own hypothesis — no paper tests CLV directly.*
- **Alphas:** F2, F3. **Confidence:** medium (F2), speculative (F3).

### Theme C — Volume, delivery & *who* is trading (v1 Theme A, revised and extended)
- **Evidence**
  - **Llorente, Michaely, Saar & Wang (2002, *Review of Financial Studies*)**: volume from hedging/liquidity trades → returns **reverse**; volume from informed/speculative trades → returns **continue**. No 2023–25 re-test was found.
  - **Gervais, Kaniel & Mingelgrin (2001, *Journal of Finance*)**, the high-volume return premium: unusually high volume over a day or week → appreciation over the next month (visibility). Recent confirmation: Warsaw 2002–2023 (*Managerial Economics*, 2025). **Korea 2020–24 (working paper, 2025)**: the *identity* of traders matters — institutions' highest-conviction buying predicts large gains, while retail's predicts ≈ 0 or negative returns.
  - **Barber, Lee, Liu & Odean (Taiwan day-trading studies)**: an **analogy** for reading low `delivery_pct` as a high share of intraday speculation. They study trader skill, not stock-level predictability.
  - **NSE `delivery_pct` specifically:** two targeted searches found **no peer-reviewed study**, only practitioner heuristics (e.g. ">50% delivery healthy for large caps, >60% strong institutional interest") and one informal GitHub test (p = 0.13, not significant). v1's "NSE Deliverable Volume Studies (2023–2025)" is therefore re-classified as practitioner lore (§3).
- **For `data.csv`:** `delivery_pct` is free exchange data, known just before the close.
  - **(a)** The delivery-conditioned return idea (F4) has strong theory (Llorente) but **no academic test in India** — a genuine research gap, and our most "unique" angle.
  - **(b)** New: split volume into **delivered quantity** $D = V\delta$ and **speculative quantity** $S = V(1-\delta)$, and test whether only *delivered*-volume shocks carry the high-volume premium (F5).
- **v1 preliminary numbers** (low-delivery `corr(r_t, r_{t+1..5})` = −0.050; high-delivery = +0.019; interaction 5-day IC = +0.037, t = 6.32, stable across years). **Recomputed in Stage 2 (2026-11-28):** the pooled bucket correlations reproduce exactly (−0.050 / +0.019); the proper per-date 5-day IC is **+0.0295, Newey–West t = +5.27**, strongest at 5–10 days, and positive in every year (t = 3.9 / 2.4 / 3.1). The effect is real but weaker than v1 reported. At 1 day it is only t = 1.5, so a daily-rebalanced version loses money after costs (net Sharpe −1.85) — it needs the slower holding that the walk-forward cost controls provide.
- **Alphas:** F4, F5. **Confidence:** medium-high (F4, pending recompute), medium (F5).

### Theme D — News sentiment: the timing illusion and a legitimate use (v1 Theme E part 1, extended)
- **Evidence**
  - **Glasserman & Lin (2023/24)** on GPT sentiment and **"Chronologically Consistent LLMs" (arXiv 2502.21206, 2025)**: the dominant bias is timestamp misalignment (the return window must start *after* the text is available). News predictability **declines steeply within ~2 days** — most of the value is priced almost immediately.
  - **Chan (2003, *Journal of Financial Economics*)**, "Stock price reaction to news and no-news": moves **with** public news **drift** (especially bad news); extreme moves **without** news **reverse**. **Tetlock (NBER)**: 10-day reversals of daily returns are 38% weaker on news days.
- **For `data.csv`:** the vendor's same-day correlation of `sentiment` with returns (v1: +0.71) is a look-ahead illusion, because the score is published at 07:00 *the next day*. But at the close of *t+1* we legitimately know whether day *t*'s move came with news. That enables:
  - V2b — fade only *no-news* moves, ride *news* moves;
  - V2c — use the part of sentiment **not already explained by price** as a post-news-drift signal.
  
  This is the fair test of the vendor's claim.
- **Recomputed on cleaned data (Stage 1, 2026-11-28):** same-day IC **+0.682**, tradable IC (h = 2) **−0.007**, t = −1.08. The timing illusion is confirmed.
- **Alphas:** V2a (direct, legal lag — expected ≈ 0), V2b, V2c. **Confidence:** low-medium.

### Theme E — Retail flow (v1 Theme E part 2, revised)
- **Evidence:** Boehmer, Jones, Zhang & Zhang (2021, *Journal of Finance*) showed that retail order imbalance predicted returns. A **2024 arXiv replication** (2403.17095) finds it no longer predicts weekly returns for large caps, and the long-short strategy is no longer profitable. Other work finds predictability disappearing after 2016. Korea 2025: retail high-conviction buying → ≈ 0 or negative future returns. India: order imbalance (all traders, not retail) predicts short-horizon returns (Finance Research Letters, 2021).
- **For `data.csv`:** v1 called `retail_flow` "pure noise" (lag-1 autocorrelation 0.000, zero IC). Before concluding, test **both signs**, multiple horizons, and as a conditioner (retail buying on low-delivery days = speculative froth → fade).
- **Alphas:** V3a (±), V3b. **Confidence:** low (expected noise; the test is for completeness and for the Task 1 verdict).

### Theme F — Alpha decay, vendor due diligence & `analyst_rev` (v1 Theme C, revised)
- **Evidence**
  - **McLean & Pontiff (2016, *Journal of Finance*)**: the average published predictor's long-short return shrinks ~58% post-publication.
  - **"Predicting Factor Decay" (arXiv 2611.03668)**: its online regime detector **does not replicate out of sample**; the 90% CI for break dates spans ~20 years. Statistical break detection on 3 years of data is hopeless.
  - **Practitioner due-diligence guides (2024–25)**: **backfilled history is the single most common killer of alternative-data backtests**. Vendors' trial histories may be restated or constructed after the fact; only data delivered live is truly point-in-time.
  - v1 cited "Not All Factors Crowd Equally" — **withdrawn by its author** (§3). Its (withdrawn) message, that crowding signals help risk management more than alpha, should not be relied on.
- **For `data.csv`:** v1 found `analyst_rev` strong in 2023–24 and negative in 2025 (yearly t+1 ICs +0.034 / +0.048 / −0.012 — *stale, recompute*). There are two competing explanations:
  - **(a) Decay or crowding** — the alpha was real and got arbitraged away.
  - **(b) Backfill** — the pre-2025 history was built after the fact, and 2025 is the first genuinely live period.
  
  Diagnostics (Stage 2, §6):
  - Is the break abrupt at a calendar boundary (vendor-process change) or gradual (crowding)?
  - Do the score's own statistics (lag-1 autocorrelation, dispersion, correlation with *past* returns) change across the break?
  
  For trading, a simple, pre-declared causal gate (trailing 60-day IC > 0) replaces heavy ML or regime models.
- **Stage 2 forensics (2026-11-28):** monthly IC positive in 12/12 months of 2023, 10/12 of 2024 and 3/11 of 2025. A break scan over every monthly split point puts the sharpest change at **January 2025** (t = −5.3), with no downward trend inside 2023–24. The score's own statistics (spread, persistence 0.89 vs 0.88, size of daily changes) are unchanged in 2025, but its links to **both past and future** returns vanish together (past 5-day +0.073 → −0.005; next day +0.045 → −0.009). An abrupt break at a calendar boundary with unchanged internal statistics fits a **vendor-process change or backfilled history** better than gradual crowding. Task 1: **conditional** — pay only for live, timestamped delivery that shows the link again.
- **Alphas:** V1a, V1b. **Confidence:** high that it worked in dev; the *explanation* drives the Task 1 verdict.

### Theme G — Cost-aware portfolio construction (v1 Theme D, corrected)
- **Evidence**
  - **Gârleanu & Pedersen (2013, *Journal of Finance*)**: aim in front of the target and trade only *partway* toward it. Slower-decaying signals get more weight. **The closed form assumes quadratic (market-impact) costs.**
  - **Portfolio choice with proportional costs (arXiv 1207.7330, "A User's Guide")**: with proportional costs the optimal policy is a **no-trade region**, which is wide even for small costs.
  - **arXiv 2411.07949 (Nov 2024)**: when the trading signal is autocorrelated, it is more effective to remove the autocorrelation and rely on the **no-trade zone alone** — i.e. do not stack smoothing and bands.
  - **Jensen, Kelly, Malamud & Pedersen**, "Machine Learning and the Implementable Efficient Frontier" (*RFS*, in press per SFI; SSRN rev. 2024): forecast-first strategies often have **negative returns net of costs**. Costs belong in the portfolio objective, and strategies should be judged on net return per unit of risk.
  - **arXiv 2412.11575**, "Cost-aware Portfolios in a Large Universe of Assets" (title corrected from v1): proportional plus quadratic costs inside mean-variance.
- **Rules for our engine** (v1's accounting retained; it was correct):
  1. **Drifted-weight turnover.** At close $t$, yesterday's weights have drifted: $w^{\text{pre}}_{i,t} = w_{i,t-1}(1 + r_{i,t})$ (dollar-book drift; renormalise if the book is held at gross 1). Turnover $\text{TO}_t = \sum_i \lvert w_{i,t} - w^{\text{pre}}_{i,t} \rvert$, cost $= 0.0005 \times \text{TO}_t$. The STK17 exit is charged.
  2. **Cost-control candidates, tested as alternatives** (D5):
     - (i) **no-trade band**: keep $w^{\text{pre}}$ unless $\lvert w^{\text{target}} - w^{\text{pre}} \rvert > \tau$ — the primary tool for linear costs;
     - (ii) **partial rebalancing**: $w_t = (1-\lambda) w^{\text{pre}}_t + \lambda w^{\text{target}}_t$ — the GP heuristic;
     - (iii) **horizon matching via overlapping tranches** (hold for $h$ days, rebalance $1/h$ of the book daily).
     
     After any of these, re-impose dollar and sector neutrality.
  3. **Internal crossing:** combining signals *before* constructing the portfolio lets opposing trades net out. This is arithmetic, so no citation is needed (v1's Kuliga & Shnurnikov reference is unverified).
- **Confidence:** high (these are construction mechanics, not alpha claims).

### Theme H — Signal combination & overfitting guardrails (NEW in v2)
- **Combination evidence:** equal weighting, or fitted weights shrunk toward equal, beats fitted weights when histories are short. A simulation study had equal weight win the true information ratio in 19 of 20 worlds, and in a formulaic-alpha ablation a shrinkage combiner at best tied equal weight. A correlation-aware rule admits a new signal only if its IC exceeds (its correlation with the book) × (the book's IC).
- **Overfitting evidence:**
  - Deflated Sharpe Ratio — corrects for selection, number of trials and non-normality (Bailey & López de Prado, *JPM* 2014).
  - Probability of Backtest Overfitting via CSCV (Bailey, Borwein, López de Prado & Zhu, *J. Computational Finance* 2017).
  - Factor-zoo t > 3 hurdle (Harvey, Liu & Zhu, *RFS* 2016).
  - Replication crisis largely *not* present for well-specified factors (Jensen, Kelly & Pedersen, *JF* 2023).
  - "Null Zoo" simulations: return autocorrelation inflates false positives of naive tests.
  - **arXiv 2603.20319**: *implementation* risk (backtest-engine bugs) is a separate source of error from statistical overfitting, so the engine itself must be unit-tested.
- **For `data.csv`:** equal-weight combination (D9), a trial ledger plus deflated Sharpe (D14), nested walk-forward validation (D7), engine unit tests (Stage 5), and parameter-plateau checks instead of peak-picking.

### Theme I — Lower priority / rejected (NEW in v2)
- **MAX / lottery & idiosyncratic volatility:** confirmed in India ("Lottery factor and stock returns: Evidence from India", ScienceDirect 2024; data to 2021), with conflicting results on whether MAX subsumes the IVOL effect. These are slow monthly-type signals, and with N = 40 and T = 750 we have little power to detect them. **Optional** at most.
- **Volatility-managed portfolios:** do not outperform OOS for single strategies (Cederburg et al., *JFE* 2020); they work only in a multifactor conditional setting (DeMiguel, Martín-Utrera & Uppal, *JF* 2024). **Rejected** for strategy-level timing; cross-sectional vol scaling inside a signal is fine.
- **RL/ML weighting** (e.g. PPO, arXiv 2509.01393) and **changepoint models**: **rejected** — far too many parameters for 750 days (D13).

### Theme J — Indian implementation reality (NEW in v2; extends v1 guardrail 4)
- Shorting cash equities overnight in India requires **SLB** (Securities Lending & Borrowing). The market is shallow, only F&O-eligible stocks qualify, and mutual funds cannot short. SEBI set up a working group to review short selling and SLB in Nov 2025, and reports describe plans to roughly double the eligible list. SLB lending fees rose sharply in 2025-26 (₹697 cr vs ₹425 cr).
- **Implication:** the short leg would in practice be implemented through **single-stock futures** (basis, roll cost, lot sizes) or SLB (borrow fee, recall risk). Both are costs beyond the 5 bps in the brief, and feed the "would you put real money on it?" answer.

### Theme K — Trends that continue: momentum and "Frog in the Pan" (NEW, 2026-11-28)
- **Evidence**
  - **Da, Gurun & Warachka (2014, *Review of Financial Studies* 27(7))**, "Frog in the Pan: Continuous Information and Momentum": investors under-react to information that arrives in many small pieces. Momentum is +5.94% for stocks whose past return came continuously, versus −2.07% for stocks with similar past returns that came in a few large jumps. Their measure is information discreteness, $\text{ID} = \operatorname{sign}(\text{past return}) \cdot (\%\text{neg days} - \%\text{pos days})$.
  - **India:** older NSE studies document momentum profits; the Nifty-50 study (Agarwal, SSRN, 2010–2025) finds the momentum-vs-reversal gap does not replicate in 2020–25. Evidence is mixed.
  - Post-publication decay (McLean & Pontiff 2016) applies to momentum as to any published factor.
- **For `data.csv`:** with only 3 years, use a 60-day look-back (not the usual 12 months) and skip the most recent 5 days. A trend signal changes slowly, so it trades little and is cheap under 5 bps, and it tends to diversify the reversal family. User proposal P1 ("always growing" trends; "+2% every week") maps directly onto F6a and F6b.
- **Alphas:** F6a, F6b. **Confidence:** low–medium — the data looks synthetic, and the generator may not have planted any price trend.

---

## 3. Corrections to v1 (audit trail)

| # | v1 statement | Correction | Basis |
|---|---|---|---|
| C1 | Theme C cites *"Not All Factors Crowd Equally"* (arXiv/SSRN 2025) | **Withdrawn** by its author (arXiv 2512.11913 v2, 27 Dec 2025). Removed from the evidence base. | arXiv listing |
| C2 | Theme D cites arXiv 2412.11575 as *"Cost-and-Turnover-Aware Portfolios in a Large Universe of Assets"* | Actual title: **"Cost-aware Portfolios in a Large Universe of Assets"**. | arXiv listing |
| C3 | Partial rebalancing described as "the closed-form solution to quadratic/proportional trading costs" | GP's closed form is for **quadratic** costs. Under **proportional** costs (our 5 bps) the optimum is a **no-trade region**. | GP 2013; arXiv 1207.7330 |
| C4 | EMA smoothing + partial rebalancing + deadband proposed together | For autocorrelated signals, a no-trade zone alone is more effective. The three are tested **as alternatives** (D5). | arXiv 2411.07949 |
| C5 | Preliminary statistics (delivery×return IC +0.037 / t = 6.32; low/high-delivery autocorrelations; raw-reversal ICs −0.014 / −0.020; `analyst_rev` yearly ICs; `sentiment` IC +0.710 same-day / −0.007 at *t+2*; drift +0.11%/day) | Computed before cleaning (STK18 split, STK11 tick, duplicates) → **stale until recomputed** (D3). | §1.2 |
| C6 | "NSE Deliverable Volume Studies (2023–2025)" presented as literature | No peer-reviewed study found; re-classified as **practitioner heuristics**. The delivery idea rests on Llorente et al. (2002) theory plus our own tests. | Two targeted searches |
| C7 | `retail_flow` declared "pure noise" | Premature: test both signs, multiple horizons and as a conditioner first (D12). | BJZZ replications; Korea 2025 |
| C8 | `sentiment` declared "zero tradable alpha" | Correct *as a direct signal* (pending recompute), but misses the news/no-news conditioning and the price-orthogonal residual channels (D10). | Chan 2003; Tetlock |
| C9 | `analyst_rev` 2025 break attributed to crowding/regime shift only | **Backfill** is an equally plausible explanation and must be tested (D11). | Alt-data due-diligence literature |
| C10 | Rolling-IC weighting "e.g. 60d–120d lookback, tested for sensitivity across nearby windows" | Window **fixed a priori at 60 days** (gate, not weight). 40/120 are reported as sensitivity only, never selected. | Anti-overfitting (D13, D14) |
| C11 | Unverified references (not found or not checked in the 2026-11-27 search): *"AI-Driven Alpha Decay…"* (arXiv 2026); Kuliga & Shnurnikov (arXiv 2412.03305); Lee (Dec 2025) *"Return-Decay Residuals and Tail-Risk Forecasting"*; Du et al. (2025/26) *"ML Enhanced Multi-Factor… Bias Correction"*; *"Downside Risk Reduction Using Regime-Switching Signals"* (2024); *"On the Effect of Alpha Decay and Transaction Costs on the Multi-period Optimal Trading Strategy"* (Feb 2025) | **Do not cite in the write-up until verified.** | §9 |
| C12 | t-stats such as "IC = +0.037 (t = +6.32)" and the `analyst_rev` yearly t-stats | These match t = IC·√(pooled rows), which treats the 40 stocks on a date as independent. Replaced by date-level inference (per-date rank IC, Newey–West). For delivery×return the corrected t is +5.2 on cleaned data, so the conclusion holds. | §1.3, D15 |

---

## 4. Notation (used in §5)

- $O_{i,t}, H_{i,t}, L_{i,t}, C_{i,t}$: split-adjusted, cleaned prices; $V_{i,t}$: split-adjusted volume; $\delta_{i,t}$ = `delivery_pct`/100.
- $r_{i,t} = C_{i,t}/C_{i,t-1} - 1$ (close-to-close); $g_{i,t} = O_{i,t}/C_{i,t-1} - 1$ (overnight gap); $n_{i,t} = C_{i,t}/O_{i,t} - 1$ (intraday move).
- **Sector residual:** $\tilde x_{i,t} = x_{i,t} - \frac{1}{\lvert s(i) \rvert}\sum_{j \in s(i)} x_{j,t}$.
- $\hat\sigma_{i,t}$: 20-day close-to-close volatility (Parkinson range volatility as a robustness check). $\hat\sigma^{(60)}_{i,t}$: daily-return volatility over the F6 window $t-64 \dots t-5$; %pos / %neg: share of up / down days in that window.
- $z_{cs}(\cdot)$: cross-sectional z-score on date $t$, winsorised at ±3. $z_{ts}(\cdot)$: own-history z-score versus the trailing 20 days $t-20 \dots t-1$.
- **Timing:** a signal stamped $t$ uses only information available at close $t$; the position is set at close $t$ and earns $r_{i,t+1}$. `sentiment` for day $t$ is first usable at close $t+1$.

---

## 5. Alpha Library — Pre-registered Hypotheses

Each alpha has **one economic hypothesis**, **parameters fixed in advance**, and a **falsification criterion**. Variants are listed explicitly; each one counts as a trial in the ledger (D14).

### Baseline
- **B0 — Raw 1-day reversal.** $s_{i,t} = -r_{i,t}$. No parameters.
  - *Hypothesis:* liquidity-provision reversal.
  - *Prior:* weakly positive gross, negative net (Theme A, India evidence).
  - *Role:* **pre-declared baseline** (D6).

### Free exchange data (OHLCV + delivery)
- **F1 — Sector-residual, vol-scaled reversal.** $s_{i,t} = -\tilde r^{(k)}_{i,t} / \hat\sigma_{i,t}$, where $\tilde r^{(k)}$ is the $k$-day sector-residual return; $k \in \{1, 5\}$ (2 variants).
  - *Hypothesis:* removing sector moves isolates the idiosyncratic liquidity shock (Blitz 2024; Stosik & Zaremba 2026).
  - *Falsified if:* dev gross IC is not above B0.
- **F2 — Overnight vs intraday legs.**
  - F2a: $s = -\tilde n_{i,t}$ (fade the intraday move).
  - F2b: $s = -\tilde g_{i,t}$ (fade the overnight gap).
  - The sign of each leg is tested two-sided, so this counts as 4 trials.
  - *Hypothesis:* the two legs come from different clienteles with different (possibly opposite) predictive signs, and lumping them in $r_t$ dilutes both (Lou, Polk & Skouras 2019).
  - *Falsified if:* neither leg beats B0's IC, or the two legs carry the same sign and size of IC (the split adds no information).
- **F3 — Close-location (end-of-day pressure).** $\text{CLV}_{i,t} = (2C - H - L)/(H - L)$; $s = -\widetilde{\text{CLV}}_{i,t}$.
  - *Hypothesis:* closing near the high marks end-of-day buying pressure that reverses (the Baltussen–Da–Soebhag mechanism, proxied).
  - *Falsified if:* IC ≈ 0, or the residual IC after regressing out F2a is ≈ 0 (CLV is just the intraday move in disguise).
- **F4 — Delivery-conditioned return.**
  - F4a (cross-sectional): $s = z_{cs}(\delta_{i,t}) \cdot \tilde r_{i,t}/\hat\sigma_{i,t}$.
  - F4b (own-history): $s = z_{ts}(\delta_{i,t}) \cdot \tilde r_{i,t}/\hat\sigma_{i,t}$.
  - *Hypothesis:* low-delivery (speculative/hedging) moves reverse; high-delivery (conviction) moves continue (Llorente et al. 2002). F4b measures *abnormal* conviction relative to the stock's own norm, since structural delivery levels differ by stock.
  - *Falsified if:* the residual IC after regressing out F1 is ≈ 0 (it is reversal in disguise).
- **F5 — Abnormal delivered vs speculative volume.** $D_{i,t} = V_{i,t}\delta_{i,t}$ and $S_{i,t} = V_{i,t}(1-\delta_{i,t})$; shocks $u^D_{i,t} = \ln D_{i,t} - \overline{\ln D}_{i,t-20..t-1}$, and likewise $u^S$.
  - F5a: $s = z_{cs}(u^D_{i,t})$ (the visibility/conviction premium).
  - F5b: $s = z_{cs}(u^D_{i,t}) \cdot \operatorname{sign}(\tilde r_{i,t})$ (directional).
  - Control (a diagnostic, not a candidate): the same signals built from $u^S$.
  - *Hypothesis:* only conviction (delivered) volume carries the high-volume premium (Gervais et al. 2001; Korea 2025).
  - *Falsified if:* $u^S$ predicts as well as $u^D$, in which case the delivery split adds nothing beyond raw volume.

- **F6 — Trend continuation (momentum) and steady trends.** $m_{i,t} = \ln C_{i,t-5} - \ln C_{i,t-65}$, the 60-day log return ending 5 days ago (skipping the last week keeps F6 separate from the 1–5-day reversal family).
  - F6a: $s = \tilde m_{i,t} / \hat\sigma^{(60)}_{i,t}$ (sector-residual, risk-scaled trend).
  - F6b: $s = z_{cs}(s^{F6a}_{i,t}) \cdot \big(1 - \text{rank}_{cs}(\text{ID}_{i,t})\big)$, where information discreteness $\text{ID}_{i,t} = \operatorname{sign}(m_{i,t}) \cdot (\%\text{neg}_{i,t} - \%\text{pos}_{i,t})$ over the same window. Low ID means the move came in many small steps, so steady trends get full weight and jumpy ones get almost none.
  - *Hypothesis:* intermediate-horizon momentum; and investors under-react to information that arrives gradually (Da, Gurun & Warachka 2014, "Frog in the Pan").
  - *Falsified if:* F6a IC ≤ 0 (no trend effect in this data), or F6b does not beat F6a (steadiness adds nothing).
  - Added 2026-11-28 **before any test** (D23).

### Vendor columns
- **V1 — Analyst revision.**
  - V1a: $s = z_{cs}(\widetilde{\text{analyst\_rev}}_{i,t})$ (sector-neutral level).
  - V1b: V1a × $\mathbb{1}[\overline{\text{IC}}_{t,60} > 0]$, where $\overline{\text{IC}}_{t,60}$ is the mean daily rank-IC of the V1a signal at $d-1$ versus the return at $d$, over $d = t-59 \dots t$ (fully known at close $t$). The window is fixed at 60.
  - *Hypothesis:* revision drift (slow information diffusion).
  - *Task 1 question:* decay versus backfill (Theme F).
- **V2 — Sentiment (always at its legal lag).**
  - V2a: $s_{i,t+1} = z_{cs}(\text{sent}_{i,t})$ — expected ≈ 0; this confirms the timing illusion.
  - V2b: $s_{i,t+1} = \tilde r_{i,t} \cdot \big(\text{rank}_{cs}(\lvert\text{sent}_{i,t}\rvert) - \tfrac12\big)$ — ride news-driven moves, fade no-news moves (Chan 2003). **Control:** the same-timing lagged reversal $-\tilde r_{i,t}$ held from $t+1$. The vendor's incremental value is V2b minus the control.
  - V2c: $s_{i,t+1} = z_{cs}(e_{i,t})$, where $e_{i,t}$ is the residual of a daily cross-sectional regression of $\text{sent}_{i,t}$ on $r_{i,t}$ and $r_{i,t+1}$ (both known at close $t+1$). The hypothesis is that news content not yet in prices predicts post-news drift.
  - *Falsified if:* V2b does not beat its control and V2c IC ≈ 0.
- **V3 — Retail flow.**
  - V3a: $s = \pm z_{cs}(\text{retail\_flow}_{i,t})$ (two-sided, 2 trials).
  - V3b: $s = -z_{cs}(\text{retail\_flow}_{i,t}) \cdot \mathbb{1}[\delta_{i,t} < \text{median}_{cs}]$ — fade retail buying on speculative, low-delivery days.
  - *Falsified if:* absolute IC stays within the shuffled-signal noise band at all horizons.

**Trial count (pre-registered):** B0 1 + F1 2 + F2 4 + F3 1 + F4 2 + F5 2 + F6 2 + V1 2 + V2 3 + V3 3 = **22** (F6 added 2026-11-28, D23). All later optimisation trials are added to the ledger.

**Why these are "unique":**
1. F4 and F5 exploit NSE-specific delivery data with no published academic test.
2. F2 and F3 apply overnight/intraday decomposition, rarely applied to Indian large caps.
3. V2b and V2c extract vendor value only through point-in-time-legal channels.
4. The uniqueness gate (G3/G4, §6) guarantees admitted alphas are not reversal in disguise.

---

## 6. Project Pipeline (proposed)

```
Stage 0  Ingest & clean ─► Stage 1  Point-in-time layer ─► Stage 2  Signal audit (Task 1, descriptive)
Stage 3  Alpha library (§5) ─► Stage 4  Standard construction ─► Stage 5  Backtest engine (unit-tested)
┌─ Outer walk-forward loop: 23 monthly folds, Jan 2024 → Nov 2025 (§6.1) ─────────────┐
│  Stage 6  Tournament + uniqueness gates ─► Stage 7  Optimise top-3   (inner CV only) │
│  ─► trade the next month out of sample; positions carry over between folds          │
└──────────────────────────────────────────────────────────────────────────────────────┘
Stage 8  Stitched out-of-sample evaluation + robustness ─► Stage 9  Verdict & deliverables
```

### 6.1 Validation design — nested expanding-window walk-forward (D7, D17, D18)

| Setting | Value | Reason |
|---|---|---|
| Outer folds | Monthly test blocks, Jan 2024 → Nov 2025 = **23 folds, 490 trading days** | Re-selection is monthly; the 23 test months are stitched into one out-of-sample series, and only that series is reported. |
| Outer training window | **Expanding**, from 2023-01-02 to the end of the previous month; initial length 12 months (D17) | Enough data to detect an IC of ~0.03 at t ≈ 3. |
| Inner validation | The last 6 months of each training window, split into **3 time-ordered 2-month blocks**; each block is scored using only data before it | Recent blocks make selection adaptive: a decaying alpha (e.g. `analyst_rev` in 2025) is dropped within months, even though the expanding window still contains its good history. |
| Inner split type | Train → validation only. The outer test month plays the "test" role. | A third inner split would leave blocks too small to rank anything. |
| Purge | Drop the last $h^*$ days of any training or inner-train segment whose forward-return label overlaps the next segment | Prevents label leakage from multi-day horizons. Features are already point-in-time, so no further embargo is needed. |
| Chosen inside each fold | Top-3 alphas (Stage 6 gates), $h^*$ per alpha, cost control (Stage 7a), combination (Stage 7b) | All selection and tuning sees only data available before the test month. |
| P&L simulation | **One continuous backtest**: positions carry across fold boundaries, and switching alphas is charged 5 bps like any trade | Re-selection churn is a real cost. |
| Standalone runs | Each of the 22 alphas also runs alone through the same loop (its own $h^*$ chosen per fold) | Gives B0's and the worst alpha's out-of-sample curves on the same window (D6). |

**Fold $k$, test month $m_k$:**
```
training window  = 2023-01-02 … end of month m_k − 1        (expanding)
inner block 1    : score on months −6…−5 using data before them
inner block 2    : score on months −4…−3 using data before them
inner block 3    : score on months −2…−1 using data before them
                   (each boundary purged by h* days)
select / tune    : top-3 alphas, h*, cost control, combination  ← mean inner-validation net Sharpe
refit            : chosen settings re-estimated on the full training window
trade            : month m_k out of sample; positions roll into month m_k+1
```

**What the "one strategy" for Task 2 is:** the *procedure* — monthly re-selection under fixed rules. The reported Sharpe, turnover and cumulative chart are the stitched out-of-sample results. The live version is the same procedure refit on all data to 2025-11-14.

**Stage 0 — Ingest & clean.** Apply §1.2 rules Q1–Q5 using *generic detectors* (not hard-coded dates), and print a cleaning report of what changed. Output: date × ticker matrices for every field.

**Stage 1 — Point-in-time layer.**
- Availability table: all columns are lag 0 at close $t$, except `sentiment`, which is lag 1.
- Target: $r_{t+1}$, plus $r_{t+1..t+h}$ for diagnostics.
- **Leakage tests:**
  - (a) a perfect-foresight signal ($s = r_{t+1}$) must give an absurd Sharpe, proving the engine is wired correctly;
  - (b) every feature's *same-day* IC is printed next to its legal-lag IC, exposing timing illusions;
  - (c) a shuffled-cross-section null (≥ 200 permutations) gives the empirical noise band for IC and Sharpe.

**Stage 2 — Signal audit (the Task 1 evidence).**
- For each raw column and derived feature:
  - rank-IC at horizons $h \in \{0, 1, 2, 5, 10, 20\}$, computed **per date**, with inference on the date-level IC series (Newey–West t-stats; never pooled rows — D15);
  - IC by year and by sector;
  - lag-1 autocorrelation (a proxy for turnover);
  - IC decay curve → half-life → natural holding horizon $h^*$;
  - quintile spreads (8 stocks per quintile).
- **Vendor scorecard:** standalone IC; *incremental* IC over the free-data alphas (cross-sectionally residualise the vendor signal on F-signals); stability by year; break-even cost.
- **Backfill tests for `analyst_rev`:** abrupt versus gradual break (monthly IC); pre-2025 vs 2025 lag-1 autocorrelation, dispersion and correlation with *past* 5- and 20-day returns.
- **Output:** a "pay / don't pay / pay only with conditions" table per vendor column.

- Stage 2 is **descriptive** (it answers Task 1). Its full-sample statistics never feed alpha selection, which happens only inside the walk-forward loop.

**Stage 3 — Alpha library.** Compute all 22 pre-registered variants (§5) over the full sample. Every signal is causal, so this leaks nothing. Signals are *scored* only inside the walk-forward loop.

**Stage 4 — Standard construction (identical for every alpha, for a fair tournament).**
- Signal → winsorise ±3 → **sector-neutral** z-score → $w_{i,t} = z_{i,t} / \sum_j \lvert z_{j,t} \rvert$, which is dollar-neutral and sector-neutral with gross exposure 1.
- Each alpha is held at its natural horizon $h^* \in \{1, 3, 5, 10\}$, estimated from IC decay **within each training window**, via overlapping $1/h^*$ tranches. This is fair to slow signals without free per-alpha tuning.

**Stage 5 — Backtest engine.**
- Mechanics: drifted weights, turnover, 5 bps cost, STK17 delisting exit (Theme G accounting).
- **Metrics:**
  - annualised gross and net Sharpe;
  - mean daily turnover $\sum \lvert \Delta w \rvert$, defined explicitly in the write-up;
  - annualised return and volatility, max drawdown, hit rate;
  - yearly table;
  - **break-even cost** = mean gross daily return / mean daily turnover × 10⁴ bps;
  - block-bootstrap Sharpe CI.
- **Unit tests:** the perfect-foresight test; a random signal gives Sharpe ≈ 0; constant weights generate only drift turnover; costs scale linearly with the bps input; the delisting exit is charged once.

**Stage 6 — Tournament + uniqueness gates (inside each outer fold).**
- Rank by **net** Sharpe under Stage 4 construction, averaged over the 3 inner-validation blocks (D19). Admit the top **K = 3** that pass all gates:
  - **G1** — beats B0 net Sharpe on inner validation;
  - **G2** — positive IC in at least 2 of the 3 inner-validation blocks (2-month blocks are noisy: a true IC of 0.03 is positive in a block only ~89% of the time);
  - **G3** (uniqueness) — the residual IC after cross-sectionally regressing out B0/F1 and the already-admitted alphas has t > 2;
  - **G4** — signal correlation with admitted alphas < 0.5.
- Every run is logged to `research/trial_ledger.csv`.

**Stage 7 — Optimise the top-3 only (inside each outer fold, inner CV only).**
- **7a, cost control per alpha:** compare the no-trade band ($\tau$, 3-point grid), partial rebalancing ($\lambda \in \{1, 0.5, 0.25\}$) and horizon tranches — as alternatives, not stacked. Choose the **simplest option on a plateau** (neighbours within ~10% of the best), not the peak.
- **7b, combination:** equal-weight the standardised admitted signals (the default), versus IC weights shrunk 50% toward equal. Combine at signal level so trades cross internally, then apply the chosen cost control to the combined book.
- **7c, vendor gate:** V1b's causal gate if V1 is admitted.
- All configurations go into the ledger.

**Stage 8 — Stitched out-of-sample evaluation (Jan 2024 → Nov 2025) + robustness.**
- Out-of-sample net and gross Sharpe, turnover and drawdown, compared with B0 and the worst alpha on the same window.
- **Selection-frequency table:** how many of the 23 folds selected each alpha, and when alphas entered or left (e.g. whether `analyst_rev` drops out in 2025).
- In-sample vs out-of-sample gap: the same procedure's full-sample in-sample Sharpe next to its out-of-sample Sharpe, as an overfitting gauge.
- Out-of-sample results by year (2024, 2025).
- Cost sensitivity at 0 / 5 / 10 / 20 bps; break-even cost.
- Parameter-neighbour table; drop-one-sector; excluding STK17.
- Block-bootstrap Sharpe CI; **deflated Sharpe** with N = the ledger's trial count.

**Stage 9 — Verdict & deliverables.**
- **"Real money?" checklist:**
  - the out-of-sample Sharpe CI excludes 0;
  - break-even cost > 2× the assumed 5 bps;
  - the short leg is implementable (SLB or single-stock futures, Theme J);
  - capacity;
  - decay risk;
  - the synthetic/vendor-data caveat.
- **Deliverables:**
  - `writeup.pdf` — ≤ 2 pages, conclusions first, one cumulative-return chart of the stitched out-of-sample period (gross and net, with B0 and the worst alpha overlaid);
  - `code.py` — Stages 0–8 condensed, runs top to bottom on `data.csv`;
  - `ai_log.pdf` — ≤ ½ page.

**Repository layout** (full version in `docs/pipeline.md` §3)
```
Assignment_Brief.pdf, data.csv
docs/pipeline.md                ← step-by-step operational plan
docs/research_notes.md          ← this file (decisions, evidence, pre-registration)
docs/ai_log_draft.md            ← running AI prompt/change log
research/                       ← exploratory scripts + trial_ledger.csv (not submitted)
<Full_Name>/                    ← code.py, writeup.pdf, ai_log.pdf
```

---

## 7. Anti-Overfitting & Research Guardrails (updated from v1 §4)

1. **No look-ahead:** every transformation (z-scores, vol, EMA, rolling IC, sentiment residuals) uses information ≤ close $t$. `sentiment` is used only from close $t+1$. Leakage tests run automatically (Stage 1).
2. **Pre-registration:** hypotheses, parameters and falsification criteria are fixed in §5 *before* backtesting. Any new idea gets a new ID and a dated entry in §0.
3. **Low degrees of freedom:** no ML/RL black boxes, no exhaustive grids. Parameters come from the literature or from the dev IC-decay curve, and are checked for a plateau rather than a spike.
4. **Nested walk-forward + ledger:** all selection and tuning happen inside the loop on past data only. The loop settings are frozen before the first run (D18). Every trial is logged, and a deflated Sharpe is reported for the final choice.
5. **Engine correctness is tested separately** from statistical significance (arXiv 2603.20319).
6. **Honest "real money" criteria:** 40-stock breadth; vendor decay or backfill; SLB/futures shorting costs and recall risk beyond 5 bps; synthetic-data caveats.

---

## 8. Open Decisions

| ID | Question | Proposal | Status |
|---|---|---|---|
| O1 | Baseline definition | B0 official + worst alpha as a reference floor — D6 | Resolved 2026-11-27 |
| O2 | Validation design | Nested expanding-window walk-forward — D7, §6.1 | Resolved 2026-11-27 |
| O3 | Scope | All 20 variants — D19; extended to 22 by D23 | Resolved 2026-11-27 |
| O4 | Tournament ranking metric | Net Sharpe at the natural horizon $h^*$ — D19 | Resolved 2026-11-27 |
| O5 | Walk-forward parameters | 12-month warm-up (D17), monthly folds, 3 × 2-month inner blocks, purge $h^*$ days, expanding window | Resolved 2026-11-28 — frozen in `docs/pipeline.md` §1.1 |
| O6 | User proposal P1 (extra analyses) | See `docs/pipeline.md` §4 | Resolved 2026-11-28 — D23 |

---

## 9. References

### Verified in the 2026-11-27 literature search
- Blitz, van der Grient & Honarvar — Reversing the Trend of Short-Term Reversal, *JPM* 2024: https://www.pm-research.com/content/iijpracapp/early/2025/02/04/pa2025pa647
- Stosik & Zaremba — Short-term reversal persists globally—if properly measured (2026): https://www.sciencedirect.com/science/article/pii/S0165176526003095 · https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6630998
- NY Fed SR 513 — Decomposing Short-Term Return Reversal: https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr513.pdf
- EFMA 2024 — Short-Term Return Reversals and Underreaction to Industry Information: http://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2024-Lisbon/papers/underreaction_STReversal.pdf
- Agarwal — Momentum vs Mean-Reversion Across Volatility Regimes, Nifty 50 2010–2025 (SSRN): https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7704338
- Informal NSE reversal/momentum backtest (GitHub, low weight): https://github.com/abhinav77071/nse-reversal-momentum
- Lou, Polk & Skouras — A Tug of War, *JFE* 2019: https://www.sciencedirect.com/science/article/abs/pii/S0304405X19300650
- Lou, Polk & Skouras — The Day Destroys the Night (2024 draft): https://personal.lse.ac.uk/polk/research/LPS_ClientelePerspectiveOnEquityPremium_20240717.pdf
- Baltussen, Da & Soebhag — End-of-Day Reversal: https://www3.nd.edu/~zda/EOD.pdf · Quantpedia Awards 2025: https://www.eur.nl/en/ese/news/end-day-reversal-pattern-second-place-quantpedia-awards-2025
- Llorente, Michaely, Saar & Wang — Dynamic Volume-Return Relation, *RFS* 2002: https://web.mit.edu/~wangj/www/pap/LlorenteMichaelySaarWang02.pdf
- Gervais, Kaniel & Mingelgrin — The High-Volume Return Premium: https://rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2014/04/9901.pdf
- High-volume return premium, Warsaw 2025: https://journals.agh.edu.pl/manage/article/download/7831/3300/37077
- Korea investor identity vs intensity (working paper, 2025): https://www.researchgate.net/publication/398766180_Sources_and_Nonlinearity_of_High_Volume_Return_Premium_An_Empirical_Study_on_the_Differential_Effects_of_Investor_Identity_versus_Trading_Intensity_2020-2024
- Barber, Lee, Liu & Odean — The Cross-Section of Speculator Skill: https://escholarship.org/uc/item/7k75v0qx
- Delivery-volume GitHub test (informal): https://github.com/prathmeshgupta/nse-delivery-volume-dynamics · practitioner guide: https://spikedesk.com/blog/delivery-percentage-guide
- Glasserman & Lin — Look-Ahead Bias in GPT Sentiment: https://arxiv.org/pdf/2309.17322
- Chronologically Consistent LLMs (2025): https://arxiv.org/html/2502.21206
- Chan — Stock price reaction to news and no-news, *JFE* 2003: https://econpapers.repec.org/RePEc:eee:jfinec:v:70:y:2003:i:2:p:223-260
- Tetlock — news vs non-news days (NBER): https://projects.nber.org/confer/2009/MMf09/Tetlock.pdf
- Revisiting Boehmer et al. (2021), arXiv 2024: https://arxiv.org/html/2403.17095v1
- Retail Trading and the Disappearance of Stock Return Predictability: https://www.eief.it/eief/images/Moneta.pdf
- Order imbalance in India, *FRL* 2021: https://www.sciencedirect.com/science/article/abs/pii/S1544612320316779
- McLean & Pontiff — Does Academic Research Destroy Stock Return Predictability?, *JF* 2016: https://gwern.net/doc/economics/2016-mclean.pdf
- Predicting Factor Decay (arXiv 2611.03668): https://arxiv.org/html/2611.03668
- *Withdrawn:* Not All Factors Crowd Equally (arXiv 2512.11913): https://arxiv.org/abs/2512.11913v2
- Alternative-data due diligence (practitioner): https://precisionfederal.com/insights/evaluating-alternative-data · https://www.institutionalinvestor.com/article/2bw307dz431tofhcblvy8/innovation/unlocking-alpha-with-alt-data
- Lottery factor and stock returns: Evidence from India (2024): https://www.sciencedirect.com/science/article/pii/S2214845024000267
- Da, Gurun & Warachka — Frog in the Pan: Continuous Information and Momentum, *RFS* 2014 (verified 2026-11-28): https://econpapers.repec.org/RePEc:oup:rfinst:v:27:y:2014:i:7:p:2171-2218. · pre-publication version: https://digitalcommons.chapman.edu/business_articles/115
- Volatility-managed portfolios critique: https://alphaarchitect.com/does-portfolio-timing-based-on-volatility-signals-outperform-buy-and-hold/ · DeMiguel et al., *JF* 2024: https://econpapers.repec.org/RePEc:bla:jfinan:v:79:y:2024:i:6:p:3859-3891
- Gârleanu & Pedersen — Dynamic Trading with Predictable Returns and Transaction Costs: https://www.nber.org/papers/w15205
- Portfolio Choice with Transaction Costs: a User's Guide: https://arxiv.org/pdf/1207.7330
- Optimal Two-Parameter Portfolio Management Strategy with Transaction Costs (arXiv 2411.07949): https://arxiv.org/pdf/2411.07949
- Cost-aware Portfolios in a Large Universe of Assets (arXiv 2412.11575): https://arxiv.org/abs/2412.11575
- FR-LUX (arXiv 2510.02986): https://arxiv.org/pdf/2510.02986
- Jensen, Kelly, Malamud & Pedersen — Machine Learning and the Implementable Efficient Frontier: https://papers.ssrn.com/abstract=4187217
- Signal combination (practitioner): https://quantmemo.com/concepts/signal-combination-methods · https://riskhub.org/blogs/combining-alpha-signals-with-risk-models
- Adaptive Alpha Weighting with PPO (arXiv 2509.01393; considered and rejected): https://arxiv.org/pdf/2509.01393
- Null Zoo (GitHub): https://github.com/arhancanli/null-zoo
- Implementation Risk in Portfolio Backtesting (arXiv 2603.20319): https://arxiv.org/pdf/2603.20319
- SEBI short-selling/SLB review: https://www.business-standard.com/markets/news/sebi-to-review-short-selling-slb-frameworks-tuhin-kanta-pandey-125110700679_1.html · SLB market depth: https://www.securitiesfinancetimes.com/countryfocus/country.php?country_id=191

### Cited from standard knowledge (not re-fetched in this search)
- Bailey & López de Prado (2014), The Deflated Sharpe Ratio, *JPM* 40(5).
- Bailey, Borwein, López de Prado & Zhu (2017), The Probability of Backtest Overfitting, *J. Computational Finance* 20(4).
- Harvey, Liu & Zhu (2016), …and the Cross-Section of Expected Returns, *RFS* 29(1).
- Jensen, Kelly & Pedersen (2023), Is There a Replication Crisis in Finance?, *JF* 78(5).
- Cederburg, O'Doherty, Wang & Yan (2020), On the Performance of Volatility-Managed Portfolios, *JFE*.
- Boehmer, Jones, Zhang & Zhang (2021), Tracking Retail Investor Activity, *JF*.

### Unverified — do not cite until checked (see C11)
- *AI-Driven Alpha Decay: Algorithmic Homogenization, Reflexive Signal Erosion…* (arXiv 2026)
- Kuliga & Shnurnikov (2024), *Turnover of Investment Portfolio via Covariance Matrix of Returns* (arXiv 2412.03305)
- Lee (Dec 2025), *Return-Decay Residuals and Tail-Risk Forecasting*
- Du et al. (2025/26), *Machine Learning Enhanced Multi-Factor Quantitative Trading with Bias Correction*
- *Downside Risk Reduction Using Regime-Switching Signals* (arXiv 2024)
- *On the Effect of Alpha Decay and Transaction Costs on the Multi-period Optimal Trading Strategy* (arXiv, Feb 2025)
