# Quant Intern Pre-Screen — Official Project Pipeline (Final Blueprint)

> **Purpose:** Single operational reference for building, validating, and packaging the quantitative analysis and daily long-short strategy on `data.csv` (40 anonymised Indian equities, 750 trading days, closing-price execution, 5 bps cost per rupee traded).
> **Companion document:** `docs/research_notes.md` — literature, evidence, and the decision log (the D-numbers referenced below).
> **Workflow Rule:** Execute **one stage at a time**, pausing after each stage for review and approval before proceeding. Every high-impact prompt or adjustment is logged in `docs/ai_log_draft.md`.
> **Improvement Rule (2026-11-28):** at every stage, look for improvements that make results more trustworthy or the code simpler — **never ones that add complexity** (D25).
> **Submission Rule:** Only `writeup.pdf` (≤ 2 pages), `code.py`, and `ai_log.pdf` (≤ 0.5 page) go into `<Full_Name>/` and `<Full_Name>.zip`. This document, `docs/`, and `research/` stay outside the submission zip.
> **Last updated:** 2026-11-28.

---

## 1. Core Methodological Standards (Locked Across All Stages)

| Pillar | Adopted Standard |
|---|---|
| **Panel Inference** | Treat `data.csv` as an unbalanced `(date, ticker)` panel. Primary alpha metric = **per-date cross-sectional Spearman rank IC**; inference on the date-level IC time series using **Newey–West HAC $t$-statistics** (never pooled-row $t$-stats). |
| **Data Cleaning** | Generic, rule-based detectors (never hard-coded dates) applied **before** any return or cross-sectional calculation. The vendor file's header is `date`; the accidental `xdate` edit in the repo copy has been restored. `code.py` accepts **either** header, so it runs on any copy of the file. |
| **Point-in-Time Discipline** | Close-available columns (`OHLCV`, `delivery_pct`, `analyst_rev`, `retail_flow`) are stamped at day $t$ close (`15:30`) → earn `ret(t → t+1)`. `sentiment` (published `07:00` next morning) is lag-1 → earliest execution is the `t+1` close → earns `ret(t+1 → t+2)`. |
| **Baseline** | **Pre-declared baseline `B0`** = raw 1-day reversal ($-r_{i,t}$) is the official benchmark. The **worst** of the 22 alphas (by out-of-sample net Sharpe) is also reported, as a reference floor only (D6). |
| **Validation** | **Nested expanding-window walk-forward** (§1.1): 23 monthly "exam" rounds, Jan 2024 → Nov 2025. Every selection and tuning choice is made inside a round using **only earlier data**. *(Task 1 inspects the full 3-year data for vendor due diligence, but those full-sample statistics never feed alpha selection.)* (D7, D17, D18) |
| **Cost-Control Theory** | Under **proportional costs (5 bps)**, the theoretically matched control is a **no-trade band**. Test (i) no-trade band, (ii) partial rebalancing (Gârleanu–Pedersen heuristic), and (iii) overlapping $1/h^*$ horizon tranches as **alternatives — never stacked**. |
| **Signal Combination** | Default = **equal weight** of standardized admitted signals (combined at signal level so trades cross internally). IC-fitted weights allowed only if shrunk **≥ 50% toward equal weight**. |
| **Anti-Overfitting** | Pre-registered 22-variant library; **top-$K$ ($K=3$)** admitted in each round via strict uniqueness gates; **parameter-plateau selection written as a fixed rule** (the simplest setting whose practice-test score is within 10% of the best); **all walk-forward rules frozen before the first run** (D18); every run logged to `research/trial_ledger.csv`; final strategy reports a **Deflated Sharpe Ratio (DSR)** and **block-bootstrap Sharpe CI**. No ML/RL black boxes or strategy-level vol timing. |
| **Implementation Hygiene** | Dedicated **unit tests** for the backtest engine and the walk-forward loop (see Stage 5) must pass before any tournament runs. |

### 1.1 Validation Design — Nested Walk-Forward (frozen settings)

Frozen on 2026-11-28. Any later change is a new ledger entry and counts toward the DSR trial count.

| Setting | Value | Why |
|---|---|---|
| **Exam rounds** (outer loop) | Monthly, **Jan 2024 → Nov 2025 = 23 rounds, 490 trading days** | The 23 exam months are stitched into one out-of-sample record; only that record is reported. |
| **Learning window** | **Expanding**: from 2023-01-02 to the end of the month before the exam. The first round has **12 months** (D17). | With less data the best signal cannot be told apart from luck (t ≈ 1.2 at 2 months, 2.1 at 6, 3.0 at 12). |
| **Practice tests** (inner loop) | The last 6 months of the learning window, split into **3 time-ordered 2-month blocks**. Each block is scored using only data before it. | Recent blocks make selection adaptive: an alpha that stops working fails its practice tests and is dropped. |
| **Boundary gap** (purge) | Drop the last $h^*$ days of learning data before any practice test or exam month. | Their forward-return "answers" fall inside the next period. |
| **Chosen inside each round** | Top-3 alphas (Stage 6), $h^*$ per alpha (Stage 4), cost control and combination (Stage 7) | Nothing is chosen with data from the exam month or later. |
| **Trading** | **One continuous simulation.** Positions carry over between months, and switching alphas pays 5 bps like any trade. | Re-selection costs are real costs. |

**Timeline picture** — each row is one round; each character is one month. `L` = learning only, `1 2 3` = practice tests, `E` = exam month traded, `.` = future (not yet seen).

```
                  2023           2024           2025
                  JFMAMJJASOND   JFMAMJJASOND   JFMAMJJASON
Round 1  (Jan 24) LLLLLL112233   E...........   ...........
Round 2  (Feb 24) LLLLLLL11223   3E..........   ...........
Round 3  (Mar 24) LLLLLLLL1122   33E.........   ...........
   ...
Round 13 (Jan 25) LLLLLLLLLLLL   LLLLLL112233   E..........
   ...
Round 23 (Nov 25) LLLLLLLLLLLL   LLLLLLLLLLLL   LLLL112233E
```

**Round 1 in detail:** practice test 1 learns Jan–Jun 2023 and is scored on Jul–Aug 2023; practice test 2 learns Jan–Aug and is scored on Sep–Oct; practice test 3 learns Jan–Oct and is scored on Nov–Dec. The top 3 are picked from the three practice scores, then **January 2024** is traded and recorded.

**What "the one strategy" for Task 2 is:** the **procedure** — monthly re-selection under these fixed rules. The reported Sharpe, turnover, and cumulative chart come from the stitched exam months. The live version is the same procedure run on all data to 2025-11-14.

---

## 2. Stage-by-Stage Execution Pipeline (Stages 0 → 9)

```text
Stage 0  Ingest, Forensic EDA & Generic Cleaning
   └─► Stage 1  Point-in-Time Layer & Leakage / Null-Band Tests
          └─► Stage 2  Signal Audit, IC Decay Curves & Vendor Scorecard (Task 1, description only)
                 └─► Stage 3  Pre-Registered 22-Variant Alpha Library
                        └─► Stage 4  Standard Fair-Tournament Construction
                               └─► Stage 5  Unit-Tested Backtest Engine & Walk-Forward Loop
   ┌─ 23 monthly rounds, Jan 2024 → Nov 2025 (§1.1) ───────────────────────────────┐
   │  Stage 6  Practice-Test Tournament + Gates (G1–G4)                             │
   │     └─► Stage 7  Cost Control + Combination of the Top-3                       │
   │            └─► trade the exam month (positions carry over to the next round)   │
   └─────────────────────────────────────────────────────────────────────────────────┘
                                      └─► Stage 8  Stitched Out-of-Sample Evaluation + Stress Tests
                                             └─► Stage 9  Verdict, Task 3 & Packaging
```

---

### Stage 0 — Data Ingestion, Forensic EDA & Generic Cleaning
- **Null & Validity Audit:** Verify zero `NaN` / `NULL` / empty / `Inf` / non-positive prices or volumes across all 12 columns; verify date continuity (weekdays, no weekends/gaps) and ticker-to-sector mapping (40 stocks, 5 sectors × 8).
- **Descriptive & Distributional Profiling (Raw vs. Cleaned):**
  - Mean, std, min, percentiles (1%, 5%, 25%, 50%, 75%, 95%, 99%), max, **skewness**, and **excess kurtosis** for all numeric fields and daily returns.
  - **Overnight (`C→O`) vs. Intraday (`O→C`) return variance split**, per-stock volatility dispersion, and stock-level vs. day-to-day `delivery_pct` variation.
  - Document **synthetic-data fingerprints** (near-Gaussian returns, perfectly balanced sectors, a calendar of every weekday *including* NSE holidays such as 26 Jan, 15 Aug and 25 Dec, planted single-instance error types).
- **Generic Rule-Based Cleaning Pipeline (exact order):**
  0. **Header:** accept `date` or `xdate` as the date column.
  1. **Deduplicate:** Drop exact duplicate rows (`42` adjacent duplicates); assert `(date, ticker)` uniqueness (`29,789` unique rows).
  2. **Bad-Tick Detector (OHLC integrity):** Flag any `close` outside `[low, high]`; detect 10× decimal shift (`STK11`, `2025-01-14`: `6907.42 → 690.742`, verified inside `[670.86, 692.42]`).
  3. **Split Detector:** Flag overnight gaps matching $-(1 - 1/k)$ for $k \in \{2, 3, 4, 5, 10\}$ that do not revert (`STK18`, `2024-02-01`: 2-for-1 split) → back-adjust pre-split OHLC $\div 2$ and volume $\times 2$ (`delivery_pct` unchanged).
  4. **Panel Return Construction:** Compute clean `date × ticker` matrices for $O, H, L, C, V, \delta$, $r_{i,t}$, $g_{i,t}$ (overnight gap), $n_{i,t}$ (intraday move), and 20-day rolling vol $\hat{\sigma}_{i,t}$.
  5. **Delisting Handling (`STK17`):** Retain all 539 unique rows through `2025-01-23` (no survivorship bias); mark the exit date so Stage 5 liquidates the position at the final close and charges exit cost.
- **Context Charts (description only; saved to `research/outputs/stage0/`):**
  1. **Sector trends:** cumulative equal-weight return of each of the 5 sectors (shows why every portfolio is sector-balanced).
  2. **Market volatility over time:** 20-day rolling volatility of the equal-weight market return, plus the daily cross-sectional dispersion of returns (how calm or jumpy each period was).
  3. **Weekly view:** week-by-week equal-weight market and sector returns.
  4. **Before / after cleaning:** STK11 and STK18 price paths, raw vs. cleaned.
- **Checkpoint 0:** Print the complete EDA & before/after cleaning report → review before Stage 1.

---

### Stage 1 — Point-in-Time Alignment & Automated Leakage Tests
- **Availability Enforcement:**
  - Lag 0 (known at/just before the `15:30` close $t$): `open`, `high`, `low`, `close`, `volume`, `delivery_pct`, `analyst_rev`, `retail_flow` → matched to forward return $r_{t+1}$ (`close(t) → close(t+1)`).
  - Lag 1 (known at `07:00` on day $t+1$): `sentiment` → first tradable at close $t+1$ → matched to $r_{t+2}$ (`close(t+1) → close(t+2)`).
- **Automated Leakage & Null-Band Diagnostics:**
  1. **Same-day vs. legal-lag IC table:** Print `h = 0` alongside `h = 1` and `h = 2` for every column to expose timing illusions (e.g., `sentiment` `+0.71` contemporaneous vs. `~0` at `t+2`).
  2. **Shuffled cross-section null band (≥ 200 permutations):** Generate empirical 95%/99% noise bands for per-date rank IC and Sharpe to judge true significance — for the full sample, 1 year, and one 42-day practice test.
  3. **Automated leakage tests (must all PASS):** T1 alignment (a perfect-foresight signal scores IC = 1 at h = 1); T2 availability lags applied exactly as declared; T3 future-perturbation (scramble all data after a cutoff — nothing dated on or before it may change); T4 null calibration (random-signal IC spread matches theory).
- **Shared code:** `research/common.py` gains `tradable`, `forward_return`, `base_features`, `rank_ic`, `newey_west_t`, `sector_neutral_weights` (the Stage 4 recipe) and `annualised_sharpe`, reused by every later stage.
- **Checkpoint 1:** Confirm zero leakage and review the empirical null bands.

---

### Stage 2 — Signal Audit, IC Decay Curves & Vendor Scorecard (Task 1, description only)
> **Rule:** the full-sample numbers in this stage answer Task 1 and **never feed alpha selection**. The $h^*$ seen here is descriptive; the $h^*$ used for trading is re-estimated inside each round (Stage 4).

- **Per-Column & Core Feature Diagnostics** (per-date cross-sectional Spearman rank IC + Newey–West HAC $t$-stats):
  - Multi-horizon IC decay curve at $h \in \{1, 2, 5, 10, 20\}$ days (same-day $h = 0$ is in Stage 1) plus single-day IC at lags 1–20 → strongest horizon → descriptive natural horizon.
  - Stability breakdown by **year (`2023 / 2024 / 2025`)** and by **sector (`AUTO / BANK / ENERGY / IT / PHARMA`)**.
  - **Lag-1 autocorrelation** (turnover proxy) and **quintile return spreads** (Q1–Q5, 8 stocks per quintile).
- **Dedicated `analyst_rev` Forensics (Decay vs. Backfill Test):**
  - Monthly IC trajectory across 2023–2025 to test an abrupt calendar-boundary break vs. gradual crowding decay.
  - Compare pre-2025 vs. 2025 internal statistics: lag-1 autocorrelation, cross-sectional dispersion, and correlation with *past* 5-day & 20-day returns.
- **Vendor Commercial Scorecard (Task 1 Deliverable):**
  - For each vendor column (`sentiment`, `analyst_rev`, `retail_flow`): standalone legal-lag IC, **incremental IC** after cross-sectionally residualizing out free exchange signals, yearly stability, implied turnover, and explicit verdict (**Pay / Do Not Pay / Conditional**).
- **Sentiment "jumpiness" check (risk value of `sentiment`):** at the legal lag, does $\lvert \text{sent}_{i,t} \rvert$ predict how much the stock moves over days $t+2 \dots t+6$? Measured as per-date rank IC against future realised volatility, both taken relative to the stock's own trailing 20-day volatility (so naturally jumpy stocks don't dominate). Feeds the Task 1 verdict only; not an alpha.
- **Checkpoint 2:** Review the Task 1 evidence and lock in the vendor recommendation.

---

### Stage 3 — Pre-Registered 22-Variant Alpha Library
Compute all **22 pre-registered variants** (exact notation: $\tilde{x}$ = sector-demeaned, $z_{cs}$ = cross-sectional z-score winsorized ±3, $z_{ts}$ = trailing 20-day own-history z-score, $\hat{\sigma}$ = 20-day rolling close-to-close volatility, $\hat{\sigma}^{(60)}$ = daily-return volatility over the F6 window $[t-64, t-5]$, %pos / %neg = share of up / down days in that window; all strictly causal $\le t$). Every signal is causal, so computing them over the full sample leaks nothing; they are only **scored** inside the walk-forward rounds.

| ID | Signal Definition | Data | Trials | Economic Hypothesis & Falsification Rule |
|---|---|---|---|---|
| **B0** | $-r_{i,t}$ (raw 1d reversal) | Free | 1 | **Pre-declared baseline** (liquidity-provision reversal; expected weak/negative net). |
| **F1** | $-\tilde{r}^{(k)}_{i,t} / \hat{\sigma}_{i,t}$, $k \in \{1, 5\}$ | Free | 2 | Sector-residual vol-scaled reversal (Blitz *JPM* 2024; Stosik & Zaremba 2026). Falsified if its IC ≤ B0. |
| **F2** | F2a: $\pm\tilde{n}_{i,t}$ (intraday); F2b: $\pm\tilde{g}_{i,t}$ (overnight gap) | Free | 4 | Overnight vs. intraday clientele split (Lou, Polk & Skouras *JFE* 2019). Falsified if neither beats B0 or the legs are identical. |
| **F3** | $-\widetilde{\text{CLV}}_{i,t}$, $\text{CLV} = (2C - H - L)/(H - L)$ | Free | 1 | End-of-day buying-pressure reversal proxy (Baltussen–Da–Soebhag 2024/25). Falsified if residual IC after F2a ≈ 0. |
| **F4** | F4a: $z_{cs}(\delta_{i,t})\cdot \tilde{r}_{i,t}/\hat{\sigma}_{i,t}$; F4b: $z_{ts}(\delta_{i,t})\cdot \tilde{r}_{i,t}/\hat{\sigma}_{i,t}$ | Free | 2 | Delivery-conditioned continuation vs. reversal (Llorente *RFS* 2002). Falsified if residual IC after F1 ≈ 0. |
| **F5** | Delivered vol $D=V\delta$, shock $u^D=\ln D - \overline{\ln D}_{20}$; F5a: $z_{cs}(u^D)$; F5b: $z_{cs}(u^D)\cdot\text{sign}(\tilde{r})$ *(Control: $u^S$)* | Free | 2 | Informed/delivered high-volume premium (Gervais *JF* 2001; Korea 2025). Falsified if speculative $u^S$ predicts equally well. |
| **F6** | $m_{i,t} = \ln C_{i,t-5} - \ln C_{i,t-65}$ (60-day return, skipping the last 5 days). F6a: $\tilde{m}_{i,t}/\hat{\sigma}^{(60)}_{i,t}$; F6b: $z_{cs}(\text{F6a}) \cdot (1 - \text{rank}_{cs}(\text{ID}_{i,t}))$, where $\text{ID} = \text{sign}(m) \cdot (\%\text{neg} - \%\text{pos})$ over the same window | Free | 2 | Intermediate-horizon trend continuation (momentum). F6b: trends built from many small steady steps continue more than jumpy ones (Da, Gurun & Warachka *RFS* 2014, \"Frog in the Pan\"). Falsified if F6a IC ≤ 0 (no trend effect) or F6b does not beat F6a (steadiness adds nothing). |
| **V1** | V1a: $z_{cs}(\widetilde{\text{analyst\_rev}})$; V1b: V1a $\times \mathbb{1}[\overline{\text{IC}}_{t,60} > 0]$ | Vendor | 2 | Slow revision drift + fixed 60d causal decay gate. |
| **V2** | Always at legal lag $t+1$: V2a: $z_{cs}(\text{sent}_t)$; V2b: $\tilde{r}_t(\text{rank}_{cs}(\|\text{sent}_t\|)-0.5)$ *(Control: $-\tilde{r}_t$ at $t+1$)*; V2c: $z_{cs}(e_t)$ residual of $\text{sent}_t$ on $r_t, r_{t+1}$ | Vendor | 3 | Timing-illusion confirmation (V2a), Chan (*JFE* 2003) news/no-news conditioning (V2b), price-orthogonal news drift (V2c). |
| **V3** | V3a: $\pm z_{cs}(\text{retail\_flow})$; V3b: $-z_{cs}(\text{retail\_flow})\cdot\mathbb{1}[\delta < \text{med}_{cs}]$ | Vendor | 3 | Both-sign completeness test + speculative low-delivery retail fade. |

- **Total pre-registered trials:** `22` (all logged to `research/trial_ledger.csv`).
- **Implementation:** all 22 formulas live in one registry, `research/alphas.py` (`build_alphas`), reused unchanged by later stages and `code.py`. Every signal is oriented **higher = buy**, stamped at the close where it can be traded, and masked to NaN on days a stock is not trading. `build_controls` adds the two diagnostic comparators (speculative-volume control for F5, plain lagged reversal for V2b) — never traded, not trials.
- **Checkpoint 3 checks (no future returns used):** registry matches the 22 names; no infinite values; ≥ 99% coverage after warm-up; no STK17 signal after its exit; future-perturbation test (`common.scramble_after`, which scrambles open/high/low/close independently) leaves all 22 unchanged before the cutoff and changes all 22 after it; signal-correlation map of the variants.
- **Checkpoint 3:** Verify signal distributions, non-NaN coverage, and zero look-ahead across all 22 variants.

---

### Stage 4 — Standardized Fair-Tournament Portfolio Construction
Identical transformation for every alpha:
1. Winsorize the signal cross-sectionally at `±3` standard deviations.
2. Compute a **sector-neutral** z-score within each of the 5 sectors (strictly guarantees $\sum_{i \in s} w_i = 0$ and $\sum_i w_i = 0$).
3. Normalize to **gross exposure = 1.0**: $w_{i,t} = z_{i,t} / \sum_j |z_{j,t}|$ (₹0.50 long + ₹0.50 short per ₹1 gross book).
4. Hold each alpha at its **natural horizon** $h^* \in \{1, 3, 5, 10\}$, **estimated from IC decay on each round's learning window only**, via **overlapping $1/h^*$ tranches** (fair to medium/slow alphas without per-alpha overfitting).
5. Close positions in stocks that cannot be held overnight (STK17 from its exit close onward), re-impose sector and dollar neutrality, and scale back to gross 1.

- **Implementation:** `research/portfolio.py` — `target_weights`, `hold`, `neutralise`, `daily_turnover`, `natural_horizon`; `common.build_panel` adds a `holdable` flag.
- **$h^*$ rule (fixed):** on the learning window only, Newey–West t of the IC against the next 1, 3, 5 and 10 days, using only stamps whose returns are complete inside the window (purge); take the **longest** horizon whose t is within 10% of the best positive one (cheaper to trade); no positive evidence → $h^* = 1$.
- **Turnover is reported per rupee invested** (book rescaled to gross 1 each day). Five-day tranches roughly halve turnover for fast signals; Sharpe and break-even cost do not depend on this scaling.
- **Checkpoint 4 checks:** dollar- and sector-neutral, gross exactly 1, nothing held in non-holdable stocks (all 88 books); books and Round 1 $h^*$ unchanged when the future is scrambled.

---

### Stage 5 — Unit-Tested Backtest Engine & Walk-Forward Loop
- **Exact Mechanics:**
  - Drifted pre-trade weights at close $t$: $w^{\text{pre}}_{i,t} = w_{i,t-1}(1 + r_{i,t})$ (re-scaled consistently to the gross book).
  - Daily two-sided rupee turnover: $\text{TO}_t = \sum_i |w_{i,t} - w^{\text{pre}}_{i,t}|$; daily cost $= 0.0005 \times \text{TO}_t$.
  - `STK17` forced exit on `2025-01-23` sets its post-exit weight to `0` and charges exit cost once.
  - **One continuous simulation across walk-forward rounds:** positions carry over between exam months, and switching alphas is charged like any other trade.
- **Core Metrics Reported:** Annualized Gross & Net Sharpe, Annualized Return & Vol, Mean Daily Turnover, Max Drawdown, Hit Rate, Yearly Breakdown, **Break-Even Cost** ($\frac{\text{mean gross daily ret}}{\text{mean daily TO}} \times 10^4$ bps), and **Block-Bootstrap Sharpe CI**.
- **6 Mandatory Unit Tests (must all PASS before Stage 6):**
  1. Perfect-foresight signal ($s = r_{t+1}$) → extreme positive Sharpe.
  2. Random cross-sectional noise → Sharpe ≈ 0 within the noise band.
  3. Constant weights → turnover comes strictly from return drift only.
  4. Transaction cost scales strictly linearly with the `cost_bps` input.
  5. `STK17` delisting exit is charged exactly once, with 0 weight & 0 PnL thereafter.
  6. **Walk-forward leakage test:** for every round, assert that no data dated in the exam month or later (nor inside the boundary gap) is used to make that round's choices. *(Runs in Stage 6, where the loop exists: PASS.)*
- **Implementation:** `research/backtest.py` (`run_backtest`, `metrics`, `yearly`, `sharpe_ci`); tests in `research/stage5_engine.py`, run on artificial books only (perfect foresight, random, constant) — no alpha profit is computed before the walk-forward. Tests 1–5 plus a check that the fast engine equals a slow step-by-step reference. **Test 6 runs in Stage 6**, because it needs the walk-forward loop.
- **Checkpoint 4:** Confirm all 6 unit tests pass.

---

### Stage 6 — Practice-Test Tournament & Uniqueness Gates (inside each round)
- In every round, score all 22 variants on the **3 practice tests** using Stage 4 construction + the Stage 5 engine; log every run to `research/trial_ledger.csv`.
- Rank by **mean practice-test net Sharpe** and admit at most **Top-$K$ ($K = 3$)** alphas passing **all four gates**:
  - **G1:** Practice-test net Sharpe above `B0`'s **and above 0** (never trade an alpha that loses money after costs in practice; tightened 2026-11-28, D32). A practice test with no trading counts as Sharpe 0.
  - **G2:** Positive rank IC in **at least 2 of the 3** practice tests.
  - **G3 (Uniqueness):** Residual rank IC on the learning window, after cross-sectionally regressing out `B0`, `F1` and previously admitted alphas, has Newey–West $t > 2.0$. *(For F1 itself, regress out `B0` only.)*
  - **G4 (Low Redundancy):** Pairwise signal correlation with all already-admitted alphas `< 0.50`.
- **Fewer than 3 pass:** trade only those that pass. **None pass:** hold no positions that month (close existing ones at cost).
- **Implementation:** `research/walkforward.py` (`make_rounds`, `precompute`, `practice_scores`, `select`); checks in `research/stage6_tournament.py` — round calendar, structural checks, engine test 6 (Rounds 1, 12, 23 unchanged under a scrambled future) and a Round 1 worked example. **The 23-round run is launched once, after Stage 7's rules are added and the full rule set is frozen (Checkpoint 6).**
- **Checkpoint 5:** *Before the run* — approve the rules (gates, $K$, ranking metric). *After the run* — review the "who got picked" table. **No hand-picking of alphas**: picking winners after seeing results is looking at the answer sheet.

---

### Stage 7 — Combining the Admitted Alphas (simplified 2026-11-28, D33)
- **Combine:** equal-weight average of the admitted alphas' books, each held for its own $h^*$ (the Stage 4 tranches are the cost control), re-neutralised to sector- and dollar-neutral with gross 1. Opposite positions between alphas cancel before trading (2023 example: 26% less trading than two separate books).
- **Removed as approved:** the no-trade-band / partial-rebalancing bake-off and the IC-weighted comparator. Each was another choice made on noisy 2-month practice tests (pure noise reaches about ±5 Sharpe on one block), so they added overfitting risk and code for little expected gain. V1b's 60-day gate stays inside the alpha itself; V1a and V1b compete in the tournament like any other pair.
- **Assemble:** stitch each round's combined book into its exam month — one continuous book; switches between months are charged by the engine.
- **Trial ledger:** every alpha × practice test of every round is logged to `research/trial_ledger.csv` (D14).
- **Implementation:** `research/walkforward.py` (`combine`, `assemble`, `ledger_rows`); checks in `research/stage7_combine.py` (structure and turnover only, no profit).
- **Freeze:** the complete rule set and the declared comparison lines are in **`docs/frozen_rules.md`**.
- **Checkpoint 6:** Approve the frozen rule set, then launch the 23-round run **once**.

---

### Stage 8 — Stitched Out-of-Sample Evaluation (Jan 2024 → Nov 2025) + Robustness & Stress Tests
- **Core Out-of-Sample Results & Statistical Integrity:**
  - Gross & Net Sharpe, daily turnover, drawdown, and yearly table (`2024 / 2025`) on the **23 stitched exam months**, compared with `B0`, the **worst alpha**, and **Option B** (Round 1's fixed blend, V1a + F4b) on the same months — all declared before the run in `docs/frozen_rules.md`.
  - Block-bootstrap Sharpe CI and **Deflated Sharpe Ratio (DSR)** using the total trial count $N$ from `research/trial_ledger.csv`.
  - **"Who got picked" table:** in how many of the 23 rounds each alpha was selected, and when alphas entered or left (e.g., whether `analyst_rev` drops out in 2025).
  - **In-sample vs. out-of-sample gap:** the same procedure's full-sample in-sample Sharpe next to its stitched out-of-sample Sharpe (an overfitting gauge).
- **Adverse-Condition Stress Tests** (all computed in `code.py`; only the first three appear in the write-up):
  1. **Cost & Slippage Shock:** Net Sharpe at `0 / 5 / 10 / 15 / 20 / 25 bps` + exact **break-even cost (bps)**.
  2. **Execution-Delay Stress (+1 Day Lag):** Force a 1-day execution delay (`ret(t+2)`) to measure latency/circuit fragility.
  3. **Market Sell-Off & High-Vol Regimes:** Strategy return & Sharpe on the **worst 10% / 20% equal-weight market days** and **top 25% realized market-volatility days** (verifies genuine crisis neutrality).
  4. **Tail-Risk Profile:** Worst single day, worst 5-day rolling return, 95% & 99% daily VaR and CVaR (Expected Shortfall), max drawdown & drawdown duration, return skewness & kurtosis.
  5. **Distress, Concentration & Sensitivity Checks:** Extra **10% liquidation haircut on `STK17`**, excluding `STK17`, **drop-one-sector**, **drop-top-contributing stock**, and **parameter-neighbor table**.
- **Checkpoint 7:** Review the out-of-sample results, stress tests, and final publication chart(s).

---

### Stage 9 — "Real Money?" Verdict, Task 3 & Final Deliverables
- **"Would you put real money on it?" Checklist:**
  - Does the **out-of-sample** Sharpe CI exclude 0, and is the DSR credible?
  - Is the break-even cost > 2× the assumed 5 bps (buffer for Indian SLB short-borrow fees, single-stock futures roll/basis, and slippage)?
  - Capacity / 40-stock breadth, vendor decay/backfill risk, and synthetic-data caveats.
- **Task 3 (Original Indian Market Alternative Data Idea):** Draft, refine, and verify strictly **≤ 150 words** (what data, collectable within 1 week, what it predicts, economic rationale, first falsifiable test).
- **Final Deliverables inside `<Full_Name>/` → `<Full_Name>.zip`:**
  1. `code.py` — condensed, clean, self-contained Stages 0–8 that runs top-to-bottom on `data.csv` and reproduces all tables + charts.
  2. `writeup.pdf` — strictly **≤ 2 pages** (verified via `pypdf`), conclusions first, one crisp cumulative-return chart of the **stitched out-of-sample months** (gross & net, with `B0` and the worst alpha overlaid), Task 1 vendor verdict, Task 2 strategy (the monthly re-selection procedure) + stress summary + real-money decision, Task 3 (≤ 150 words).
  3. `ai_log.pdf` — strictly **≤ 0.5 page** (verified via `pypdf`), distilled from `docs/ai_log_draft.md`.
- **Checkpoint 8:** Final review of all 3 files and the zip archive.

---

## 3. Workspace vs. Submission Layout

File and folder names use **no spaces or brackets** (they break scripts and shell commands).

```text
House-of-Edtech---Assignment/        # GitHub repository
├── Assignment_Brief.pdf             # Original brief
├── data.csv                         # Original dataset (header restored to `date`)
├── docs/
│   ├── pipeline.md                  # This file (working reference — not submitted)
│   ├── research_notes.md            # Literature, evidence & decision log (not submitted)
│   └── ai_log_draft.md              # Running prompt/change log (not submitted)
├── research/                        # Exploratory scripts, outputs & trial_ledger.csv (not submitted)
└── <Full_Name>/                     # Zipped into <Full_Name>.zip for upload
    ├── code.py
    ├── writeup.pdf
    └── ai_log.pdf
```

---

## 4. Open Proposals (under review)

| ID | Date | Proposal | Status |
|---|---|---|---|
| P1 | 2026-11-28 | Extra analyses: sector-wise trend charts; sentiment stability vs. price stability; persistent "always growing" trends; unstable / daily-changing markets; week-by-week view; steady weekly growth (e.g. +2% every week) | **Resolved 2026-11-28 (D23).** Added: trend alphas F6a/F6b (Stage 3), sector-trend / market-volatility / weekly charts (Stage 0), sentiment "jumpiness" check (Stage 2). Unstable markets are covered by Stage 8 stress test 3. Rejected: calendar patterns (they cancel in a dollar-neutral book, and the synthetic calendar has none). |
| P2 | 2026-11-28 | Stress test #6: a short-borrowing fee (SLB / futures) charged on the short side over a range of annual rates | **Done at Stage 8** — stress test #6: after-cost Sharpe +2.02 / +1.75 / +1.29 at 2% / 5% / 10% a year |

---

## 5. Progress

| Stage | Status | Date | Outputs |
|---|---|---|---|
| 0 — Ingest, EDA & cleaning | **Done — approved at Checkpoint 0** | 2026-11-28 | `research/common.py` (reusable cleaning), `research/stage0_eda.py`, `research/outputs/stage0/` (report, cleaning log, 4 charts) |
| 1 — Point-in-time & leakage tests | **Done — approved at Checkpoint 1** | 2026-11-28 | `research/stage1_pit.py`, `research/outputs/stage1/` (report, IC timing table, null bands, 2 charts); all 4 leakage tests PASS |
| 2 — Signal audit (Task 1) | **Done — approved at Checkpoint 2** | 2026-11-28 | `research/stage2_audit.py`, `research/outputs/stage2/` (report, 9 CSV tables, 2 charts). Provisional verdicts: sentiment and retail_flow **do not pay**; analyst_rev **conditional** |
| 3 — Alpha library (22 variants) | **Done — approved at Checkpoint 3** | 2026-11-28 | `research/alphas.py` (registry), `research/stage3_alphas.py`, `research/outputs/stage3/` (report, coverage, signal correlation + chart); all 6 checks PASS |
| 4 — Portfolio recipe | **Done — approved at Checkpoint 4** | 2026-11-28 | `research/portfolio.py`, `research/stage4_construction.py`, `research/outputs/stage4/` (report, recipe checks, turnover by holding period, Round 1 horizons); all 6 checks PASS |
| 5 — Backtest engine | **Done — approved** | 2026-11-28 | `research/backtest.py`, `research/stage5_engine.py`, `research/outputs/stage5/stage5_report.md`; engine tests 1–5 + reference check PASS (test 6 in Stage 6) |
| 6 — Tournament & gates | **Built and tested — approved** (runs with Stage 7) | 2026-11-28 | `research/walkforward.py`, `research/stage6_tournament.py`, `research/outputs/stage6/` (report, round calendar, Round 1 selection); 4/4 checks PASS incl. engine test 6 |
| 7 — Combining & frozen rules | **Done — rules FROZEN 2026-11-28** | 2026-11-28 | `research/walkforward.py`, `research/stage7_combine.py`, `research/outputs/stage7/stage7_report.md`, `docs/frozen_rules.md`; 5/5 checks PASS |
| 8 — Run & evaluation | **Done** — 23-round run executed once (part 1); stress tests incl. P2 (part 2, `research/stage8_stress.py`, `stage8_stress_report.md`, `stress_tests.png`) | 2026-11-28 | `research/stage8_run.py`, `research/trial_ledger.csv`, `research/outputs/stage8/` (report, picks, daily returns, cumulative chart). After-cost Sharpe +2.20 (95% CI +0.96 to +3.55), before costs +3.36, daily turnover 51% |
| 9 — Deliverables | **In progress** — `Parth_Raj_Singh/code.py` done (531 lines, pandas/numpy/matplotlib only, 9 s, reproduces every Stage 0–8 number; tested from a clean folder with both headers). Next: Task 3, `writeup.pdf`, `ai_log.pdf` | 2026-11-28 | `Parth_Raj_Singh/code.py`, `Parth_Raj_Singh/cumulative_returns.png`, `Parth_Raj_Singh/analyst_rev_monthly_ic.png` |

