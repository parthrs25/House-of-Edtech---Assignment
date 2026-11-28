# Quant Intern Pre-Screen — Official Project Pipeline (Final Blueprint)

> **Purpose:** Single operational reference for building, validating, and packaging the quantitative analysis and daily long-short strategy on `data.csv` (40 anonymised Indian equities, 750 trading days, closing-price execution, 5 bps cost per rupee traded).
> **Workflow Rule:** Execute **one stage at a time**, pausing after each stage for review and approval before proceeding. Every high-impact prompt or adjustment is logged in `ai_log_draft.md`.
> **Submission Rule:** Only `writeup.pdf` (≤ 2 pages), `code.py`, and `ai_log.pdf` (≤ 0.5 page) go into `<Full_Name>/` and `<Full_Name>.zip`. This document and `research/` stay outside the submission zip.

---

## 1. Core Methodological Standards (Locked Across All Stages)

| Pillar | Adopted Standard |
|---|---|
| **Panel Inference** | Treat `data.csv` as an unbalanced `(date, ticker)` panel. Primary alpha metric = **per-date cross-sectional Spearman rank IC**; inference on the date-level IC time series using **Newey–West HAC $t$-statistics** (never pooled-row $t$-stats). |
| **Data Cleaning** | Generic, rule-based detectors (never hard-coded dates) applied **before** any return or cross-sectional calculation. Original header is `date` (restore accidental `xdate` edit in local `data.csv`). |
| **Point-in-Time Discipline** | Close-available columns (`OHLCV`, `delivery_pct`, `analyst_rev`, `retail_flow`) stamped at day $t$ close (`15:30`) → earn `ret(t → t+1)`. `sentiment` (published `07:00` next morning) is lag-1 → earliest execution is `t+1` close → earns `ret(t+1 → t+2)`. |
| **Baseline & Split** | **Pre-declared baseline `B0`** = raw 1-day reversal ($-r_{i,t}$). **Dev window** = `2023-01-02 → 2024-12-31` (all selection, horizon estimation, and optimization). **Locked Holdout** = `2025-01-01 → 2025-11-14` (evaluated **once** in Stage 8 for Task 2). *(Task 1 inspects full 3-year data for vendor due diligence.)* |
| **Cost-Control Theory** | Under **proportional costs (5 bps)**, the theoretically matched control is a **no-trade band**. Test (i) no-trade band, (ii) partial rebalancing (Gârleanu–Pedersen heuristic), and (iii) overlapping $1/h^*$ horizon tranches as **alternatives — never stacked**. |
| **Signal Combination** | Default = **equal weight** of standardized admitted signals (combined at signal level so trades cross internally). IC-fitted weights allowed only if shrunk **≥ 50% toward equal weight**. |
| **Anti-Overfitting** | Pre-registered 20-variant library; **top-$K$ ($K=3$)** admitted via strict uniqueness gates; **parameter-plateau selection** (never isolated peaks); every run logged to `research/trial_ledger.csv`; final strategy reports **Deflated Sharpe Ratio (DSR)** and **block-bootstrap Sharpe CI**. No ML/RL black boxes or strategy-level vol timing. |
| **Implementation Hygiene** | Dedicated **unit tests** for the backtest engine (perfect foresight, random signal, drift-only turnover, linear cost scaling, single `STK17` exit charge) before running any tournament. |

---

## 2. Stage-by-Stage Execution Pipeline (Stages 0 → 9)

```text
Stage 0  Ingest, Forensic EDA & Generic Cleaning
   └─► Stage 1  Point-in-Time Layer & Leakage / Null-Band Tests
          └─► Stage 2  Signal Audit, IC Decay Curves & Vendor Scorecard (Task 1)
                 └─► Stage 3  Pre-Registered 20-Variant Alpha Library
                        └─► Stage 4  Standard Fair-Tournament Construction
                               └─► Stage 5  Unit-Tested Backtest Engine
                                      └─► Stage 6  Dev Tournament (2023–24) + Gates (G1–G4)
                                             └─► Stage 7  Optimize Top-3 Only (Dev)
                                                    └─► Stage 8  Locked 2025 Holdout + Stress Tests
                                                           └─► Stage 9  Verdict, Task 3 & Packaging
```

---

### Stage 0 — Data Ingestion, Forensic EDA & Generic Cleaning
- **Null & Validity Audit:** Verify zero `NaN` / `NULL` / empty / `Inf` / non-positive prices or volumes across all 12 columns; verify date continuity (weekdays, no weekends/gaps) and ticker-to-sector mapping (40 stocks, 5 sectors × 8).
- **Descriptive & Distributional Profiling (Raw vs. Cleaned):**
  - Mean, std, min, percentiles (1%, 5%, 25%, 50%, 75%, 95%, 99%), max, **skewness**, and **excess kurtosis** for all numeric fields and daily returns.
  - **Overnight (`C→O`) vs. Intraday (`O→C`) return variance split**, per-stock volatility dispersion, and stock-level vs. day-to-day `delivery_pct` variation.
  - Document **synthetic-data fingerprints** (near-Gaussian returns, perfectly balanced sectors, zero NSE holidays, planted single-instance error types).
- **Generic Rule-Based Cleaning Pipeline (exact order):**
  1. **Deduplicate:** Drop exact duplicate rows (`42` adjacent duplicates); assert `(date, ticker)` uniqueness (`29,789` unique rows).
  2. **Bad-Tick Detector (OHLC integrity):** Flag any `close` outside `[low, high]`; detect 10× decimal shift (`STK11`, `2025-01-14`: `6907.42 → 690.742`, verified inside `[670.86, 692.42]`).
  3. **Split Detector:** Flag overnight gaps matching $-(1 - 1/k)$ for $k \in \{2, 3, 4, 5, 10\}$ that do not revert (`STK18`, `2024-02-01`: 2-for-1 split) → back-adjust pre-split OHLC $\div 2$ and volume $\times 2$ (`delivery_pct` unchanged).
  4. **Panel Return Construction:** Compute clean `date × ticker` matrices for $O, H, L, C, V, \delta$, $r_{i,t}$, $g_{i,t}$ (overnight gap), $n_{i,t}$ (intraday move), and 20-day rolling vol $\hat{\sigma}_{i,t}$.
  5. **Delisting Handling (`STK17`):** Retain all 539 unique rows through `2025-01-23` (no survivorship bias); mark exit date so Stage 5 liquidates the position at final close and charges exit cost.
- **Checkpoint 0:** Print complete EDA & before/after cleaning report → review before Stage 1.

---

### Stage 1 — Point-in-Time Alignment & Automated Leakage Tests
- **Availability Enforcement:**
  - Lag 0 (known at/just before `15:30` close $t$): `open`, `high`, `low`, `close`, `volume`, `delivery_pct`, `analyst_rev`, `retail_flow` → matched to forward return $r_{t+1}$ (`close(t) → close(t+1)`).
  - Lag 1 (known at `07:00` on day $t+1$): `sentiment` → first tradable at close $t+1$ → matched to $r_{t+2}$ (`close(t+1) → close(t+2)`).
- **Automated Leakage & Null-Band Diagnostics:**
  1. **Same-day vs. Legal-lag IC table:** Print `h = 0` alongside `h = 1` and `h = 2` for every column to expose timing illusions (e.g., `sentiment` `+0.71` contemporaneous vs. `~0` at `t+2`).
  2. **Shuffled Cross-Section Null Band (≥ 200 permutations):** Generate empirical 95%/99% noise bands for per-date rank IC and Sharpe to judge true significance.
- **Checkpoint 1:** Confirm zero leakage and review empirical null bands.

---

### Stage 2 — Signal Audit, IC Decay Curves & Vendor Scorecard (Task 1)
- **Per-Column & Core Feature Diagnostics** (per-date cross-sectional Spearman rank IC + Newey–West HAC $t$-stats):
  - Multi-horizon IC decay curve at $h \in \{0, 1, 2, 5, 10, 20\}$ days → empirical half-life → natural holding horizon $h^*$.
  - Stability breakdown by **year (`2023 / 2024 / 2025`)** and by **sector (`AUTO / BANK / ENERGY / IT / PHARMA`)**.
  - **Lag-1 autocorrelation** (turnover proxy) and **quintile return spreads** (Q1–Q5, 8 stocks per quintile).
- **Dedicated `analyst_rev` Forensics (Decay vs. Backfill Test):**
  - Monthly IC trajectory across 2023–2025 to test abrupt calendar-boundary break vs. gradual crowding decay.
  - Compare pre-2025 vs. 2025 internal statistics: lag-1 autocorrelation, cross-sectional dispersion, and correlation with *past* 5-day & 20-day returns.
- **Vendor Commercial Scorecard (Task 1 Deliverable):**
  - For each vendor column (`sentiment`, `analyst_rev`, `retail_flow`): standalone legal-lag IC, **incremental IC** after cross-sectionally residualizing out free exchange signals, yearly stability, implied turnover, and explicit verdict (**Pay / Do Not Pay / Conditional**).
- **Checkpoint 2:** Review Task 1 evidence and lock in the vendor recommendation.

---

### Stage 3 — Pre-Registered 20-Variant Alpha Library
Compute all **20 pre-registered variants** (exact notation: $\tilde{x}$ = sector-demeaned, $z_{cs}$ = cross-sectional z-score winsorized ±3, $z_{ts}$ = trailing 20-day own-history z-score, $\hat{\sigma}$ = 20-day rolling close-to-close volatility; all strictly causal $\le t$):

| ID | Signal Definition | Data | Trials | Economic Hypothesis & Falsification Rule |
|---|---|---|---|---|
| **B0** | $-r_{i,t}$ (raw 1d reversal) | Free | 1 | **Pre-declared baseline** (liquidity-provision reversal; expected weak/negative net). |
| **F1** | $-\tilde{r}^{(k)}_{i,t} / \hat{\sigma}_{i,t}$, $k \in \{1, 5\}$ | Free | 2 | Sector-residual vol-scaled reversal (Blitz *JPM* 2024; Stosik & Zaremba 2026). Falsified if dev IC ≤ B0. |
| **F2** | F2a: $\pm\tilde{n}_{i,t}$ (intraday); F2b: $\pm\tilde{g}_{i,t}$ (overnight gap) | Free | 4 | Overnight vs. intraday clientele split (Lou, Polk & Skouras *JFE* 2019). Falsified if neither beats B0 or legs identical. |
| **F3** | $-\widetilde{\text{CLV}}_{i,t}$, $\text{CLV} = (2C - H - L)/(H - L)$ | Free | 1 | End-of-day buying pressure reversal proxy (Baltussen–Da–Soebhag 2024/25). Falsified if residual IC after F2a ≈ 0. |
| **F4** | F4a: $z_{cs}(\delta_{i,t})\cdot \tilde{r}_{i,t}/\hat{\sigma}_{i,t}$; F4b: $z_{ts}(\delta_{i,t})\cdot \tilde{r}_{i,t}/\hat{\sigma}_{i,t}$ | Free | 2 | Delivery-conditioned continuation vs. reversal (Llorente *RFS* 2002). Falsified if residual IC after F1 ≈ 0. |
| **F5** | Delivered vol $D=V\delta$, shock $u^D=\ln D - \overline{\ln D}_{20}$; F5a: $z_{cs}(u^D)$; F5b: $z_{cs}(u^D)\cdot\text{sign}(\tilde{r})$ *(Control: $u^S$)* | Free | 2 | Informed/delivered high-volume premium (Gervais *JF* 2001; Korea 2025). Falsified if speculative $u^S$ predicts equally well. |
| **V1** | V1a: $z_{cs}(\widetilde{\text{analyst\_rev}})$; V1b: V1a $\times \mathbb{1}[\overline{\text{IC}}_{t,60} > 0]$ | Vendor | 2 | Slow revision drift + fixed 60d causal decay gate. |
| **V2** | Always at legal lag $t+1$: V2a: $z_{cs}(\text{sent}_t)$; V2b: $\tilde{r}_t(\text{rank}_{cs}(\|\text{sent}_t\|)-0.5)$ *(Control: $-\tilde{r}_t$ at $t+1$)*; V2c: $z_{cs}(e_t)$ residual of $\text{sent}_t$ on $r_t, r_{t+1}$ | Vendor | 3 | Timing-illusion confirmation (V2a), Chan (*JFE* 2003) news/no-news conditioning (V2b), price-orthogonal news drift (V2c). |
| **V3** | V3a: $\pm z_{cs}(\text{retail\_flow})$; V3b: $-z_{cs}(\text{retail\_flow})\cdot\mathbb{1}[\delta < \text{med}_{cs}]$ | Vendor | 3 | Both-sign completeness test + speculative low-delivery retail fade. |

- **Total pre-registered trials:** `20` (all logged to `research/trial_ledger.csv`).
- **Checkpoint 3:** Verify signal distributions, non-NaN coverage, and zero look-ahead across all 20 variants.

---

### Stage 4 — Standardized Fair-Tournament Portfolio Construction
Identical transformation for every alpha in the Dev tournament:
1. Winsorize signal cross-sectionally at `±3` standard deviations.
2. Compute **sector-neutral** z-score within each of the 5 sectors (strictly guarantees $\sum_{i \in s} w_i = 0$ and $\sum_i w_i = 0$).
3. Normalize to **gross exposure = 1.0**: $w_{i,t} = z_{i,t} / \sum_j |z_{j,t}|$ (₹0.50 long + ₹0.50 short per ₹1 gross book).
4. Hold each alpha at its **Dev-estimated natural horizon** $h^* \in \{1, 3, 5, 10\}$ via **overlapping $1/h^*$ tranches** (fair to medium/slow alphas without per-alpha overfitting).

---

### Stage 5 — Unit-Tested Backtest Engine
- **Exact Mechanics:**
  - Drifted pre-trade weights at close $t$: $w^{\text{pre}}_{i,t} = w_{i,t-1}(1 + r_{i,t})$ (re-scaled consistently to gross book).
  - Daily two-sided rupee turnover: $\text{TO}_t = \sum_i |w_{i,t} - w^{\text{pre}}_{i,t}|$; daily cost $= 0.0005 \times \text{TO}_t$.
  - `STK17` forced exit on `2025-01-23` sets its post-exit weight to `0` and charges exit cost once.
- **Core Metrics Reported:** Annualized Gross & Net Sharpe, Annualized Return & Vol, Mean Daily Turnover, Max Drawdown, Hit Rate, Yearly Breakdown, **Break-Even Cost** ($\frac{\text{mean gross daily ret}}{\text{mean daily TO}} \times 10^4$ bps), and **Block-Bootstrap Sharpe CI**.
- **5 Mandatory Engine Unit Tests (must all PASS before Stage 6):**
  1. Perfect-foresight signal ($s = r_{t+1}$) → extreme positive Sharpe.
  2. Random cross-sectional noise → Sharpe ≈ 0 within noise band.
  3. Constant weights → turnover comes strictly from return drift only.
  4. Transaction cost scales strictly linearly with `cost_bps` input.
  5. `STK17` delisting exit is charged exactly once, with 0 weight & 0 PnL thereafter.
- **Checkpoint 4:** Confirm all 5 unit tests pass.

---

### Stage 6 — Dev Tournament (`2023–2024` Only) & Uniqueness Gates
- Evaluate all 20 variants strictly on **2023–2024 Dev** using Stage 4 construction + Stage 5 engine; log every run to `research/trial_ledger.csv`.
- Rank by **Dev Net Sharpe** and admit at most **Top-$K$ ($K = 3$)** alphas passing **all four gates**:
  - **G1:** Beats baseline `B0` on Dev net Sharpe.
  - **G2:** Positive rank IC in **both** 2023 and 2024.
  - **G3 (Uniqueness):** Residual rank IC after cross-sectionally regressing out `B0`/`F1` and previously admitted alphas has Newey–West $t > 2.0$.
  - **G4 (Low Redundancy):** Pairwise signal correlation with all already-admitted alphas `< 0.50`.
- **Checkpoint 5:** Review full 20-alpha Dev leaderboard and approve the Top-3 admitted alphas (all others frozen).

---

### Stage 7 — Cost-Aware Optimization of Top-3 Only (`2023–2024` Dev Only)
- **7a — Cost-Control Bake-Off per Admitted Alpha (Alternatives, NOT Stacked):**
  1. **No-Trade Band** ($\tau$, 3-point grid): keep $w^{\text{pre}}$ unless $|w^{\text{target}} - w^{\text{pre}}| > \tau$, then re-impose dollar & sector neutrality *(primary proportional-cost control)*.
  2. **Partial Rebalancing** ($\lambda \in \{1.0, 0.5, 0.25\}$): $w_t = (1-\lambda) w^{\text{pre}}_t + \lambda w^{\text{target}}_t$, re-neutralized.
  3. **Overlapping Horizon Tranches** ($1/h^*$).
  - *Selection rule:* Pick the **simplest option sitting on a flat parameter plateau** (neighbors within ~10%), never an isolated spike.
- **7b — Multi-Alpha Combination (Internal Trade Crossing):**
  - Default = **equal weight** of standardized admitted signals (combined *before* portfolio construction so opposing trades net out internally; explicitly quantify turnover saved via crossing).
  - Comparator = Dev IC weights **shrunk ≥ 50% toward equal weight**; adopt only if clearly superior without instability.
- **7c — Causal Decay Gate (`V1b`):** If `V1` is admitted, test the pre-declared fixed 60-day causal IC gate (report 40d/120d as sensitivity only, never selected).
- Log every Stage 7 trial to `research/trial_ledger.csv` and **freeze the single final strategy** before touching 2025.
- **Checkpoint 6:** Review Dev optimization results & parameter plateaus; lock the single winning strategy for Stage 8.

---

### Stage 8 — Locked 2025 Holdout (Run Once) + Robustness & Adverse-Condition Stress Tests
Run the locked winning strategy **once** on **2025 Holdout (`2025-01-01 → 2025-11-14`)** and report full-sample + Dev vs. Holdout comparisons against `B0`:
- **Core Holdout & Statistical Integrity:**
  - Gross & Net Sharpe, daily turnover, drawdown, yearly table (`2023 / 2024 / 2025`), block-bootstrap Sharpe CI, and **Deflated Sharpe Ratio (DSR)** using total trial count $N$ from `research/trial_ledger.csv`.
- **Adverse-Condition Stress Tests:**
  1. **Cost & Slippage Shock:** Net Sharpe at `0 / 5 / 10 / 15 / 20 / 25 bps` + exact **break-even cost (bps)**.
  2. **Execution-Delay Stress (+1 Day Lag):** Force 1-day execution delay (`ret(t+2)`) to measure latency/circuit fragility.
  3. **Market Sell-Off & High-Vol Regimes:** Strategy return & Sharpe specifically on the **worst 10% / 20% equal-weight market days** and **top 25% realized market-volatility days** (verifies genuine crisis neutrality).
  4. **Tail-Risk Profile:** Worst single day, worst 5-day rolling return, 95% & 99% daily VaR and CVaR (Expected Shortfall), max drawdown & drawdown duration, return skewness & kurtosis.
  5. **Distress, Concentration & Sensitivity Checks:** Extra **10% liquidation haircut on `STK17`**, excluding `STK17`, **drop-one-sector**, **drop-top-contributing stock**, and **parameter-neighbor table**.
- **Checkpoint 7:** Review Holdout results, stress tests, and final publication chart(s).

---

### Stage 9 — "Real Money?" Verdict, Task 3 & Final Deliverables
- **"Would you put real money on it?" Checklist:**
  - Does Holdout Sharpe CI exclude 0, and is DSR credible?
  - Is break-even cost > 2× the assumed 5 bps (buffer for Indian SLB short-borrow fees, single-stock futures roll/basis, and slippage)?
  - Capacity / 40-stock breadth, vendor decay/backfill risk, and synthetic-data caveats.
- **Task 3 (Original Indian Market Alternative Data Idea):** Draft, refine, and verify strictly **≤ 150 words** (what data, collectable within 1 week, what it predicts, economic rationale, first falsifiable test).
- **Final Deliverables inside `<Full_Name>/` → `<Full_Name>.zip`:**
  1. `code.py` — condensed, clean, self-contained Stages 0–8 that runs top-to-bottom on `data.csv` and reproduces all tables + charts.
  2. `writeup.pdf` — strictly **≤ 2 pages** (verified via `pypdf`), conclusions first, one crisp cumulative-return chart (gross & net, `B0` overlay, 2025 holdout shaded), Task 1 vendor verdict, Task 2 strategy + stress summary + real-money decision, Task 3 (≤ 150 words).
  3. `ai_log.pdf` — strictly **≤ 0.5 page** (verified via `pypdf`), distilled from `ai_log_draft.md`.
- **Checkpoint 8:** Final review of all 3 files and zip archive.

---

## 3. Workspace vs. Submission Layout

```text
Quant_Intern_Assignment/
├── Assignment_Brief.pdf          # Original brief
├── data.csv                      # Original dataset (header restored to `date`)
├── pipeline.md                   # This file (working reference — not submitted)
├── research_notes (updated).md   # Full literature & decision log (not submitted)
├── ai_log_draft.md               # Running prompt/change log (not submitted)
├── research/                     # Exploratory scripts, outputs & trial_ledger.csv (not submitted)
└── <Full_Name>/                  # Zipped into <Full_Name>.zip for upload
    ├── code.py
    ├── writeup.pdf
    └── ai_log.pdf
```
