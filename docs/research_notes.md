# Quantitative Strategy Research Notes — Literature Synthesis & Alpha Blueprint

> **Purpose:** Reference guide synthesizing recent quantitative equity research (2023–2026) and foundational microstructure literature directly mapped to `data.csv` (40 anonymised Indian equities, 750 trading days, daily closing-price execution, 5 bps cost per rupee traded).
> **Note for submission:** This is an internal working reference kept in the workspace folder; it will **not** be included in the final `<Full_Name>.zip` submission (which takes only `writeup.pdf`, `code.py`, and `ai_log.pdf`).

---

## 1. Dataset & Execution Constraints (Anchor for All Research Choices)

| Constraint | Specification from `Assignment_Brief.pdf` | Design Implication |
|---|---|---|
| **Universe & Span** | 40 anonymised Indian stocks, 5 sectors (8 each), ~3 years (`2023-01-02` to `2025-11-14`) | Small cross-section ($N=40$) and short horizon ($T=750$) → **high overfitting risk**; keep models simple, low-parameter, and economically grounded. |
| **Execution** | Buy/sell at closing price (`15:30`), long or short, point-in-time only | No intraday/open fills; signals known at `07:00` next morning (`sentiment`) cannot execute until `t+1` close → earliest return is `close(t+1) → close(t+2)`. |
| **Transaction Cost** | 5 bps (0.05%) per rupee bought or sold (`10 bps` round-trip) | Turnover is a first-order constraint. A daily signal with `100%` daily turnover bleeds `5 bps/day` (`~12.6%/yr`), wiping out weak fast alphas. |
| **Market Drift** | Strong positive drift (`~+0.11%/day`, 36/40 stocks positive) | Must enforce **dollar neutrality** ($\sum w_i = 0$) and test **sector neutrality** ($\sum_{i \in s} w_i = 0$) so market/sector beta is never mistaken for alpha. |

---

## 2. Literature Synthesis & Direct Translation to `data.csv`

### Theme A: Delivery Percentage × Return Dynamics (Informed Continuation vs. Speculative Reversal)
- **Key Literature:**
  - **Llorente, Michaely, Saar & Wang (2002), *Review of Financial Studies*** — *"Dynamic Volume-Return Relation of Individual Stocks"*: Distinguishes between **hedging/liquidity-driven trading** (temporary price impact → **negative return autocorrelation / reversal**) and **informed/speculative conviction trading** (gradual information diffusion → **positive return autocorrelation / continuation**).
  - **NSE Deliverable Volume Studies (2023–2025)**: Unlike US markets, NSE publishes daily `delivery_pct` (Deliverable Quantity / Total Traded Quantity). High `delivery_pct` indicates shares entering Demat accounts (institutional accumulation/conviction); low `delivery_pct` reflects intraday squaring-off and speculative retail/algo churn.
- **Direct Mapping to `data.csv`:**
  - `delivery_pct` is free exchange data known just before the close (`15:30`).
  - Preliminary forensic test confirmed the exact Llorente/NSE mechanism in `data.csv`:
    - Low delivery (`<40%`): `corr(r_t, r_{t+1..5}) = -0.050` (strong short-term reversal).
    - High delivery (`>55%`): `corr(r_t, r_{t+1..5}) = +0.019` (continuation/drift).
    - Interaction `(delivery_pct - mean) × ret_1d` yields 5-day IC `= +0.037` ($t = +6.32$), remarkably **consistent across all 3 years** (`2023: +0.038`, `2024: +0.037`, `2025: +0.035`).
- **Actionable Signal Ideas:**
  1. **Symmetric Delivery-Return Interaction:** $s_{i,t} = z(\text{delivery\_pct}_{i,t}) \times r_{i,t}$ (cross-sectionally or sector-neutralized), smoothed with a short EMA (e.g., 3–5 day half-life) to capture the 5-day persistence while slashing daily turnover.
  2. **Multi-Day Delivery-Weighted Return:** $\sum_{k=0}^{L-1} \gamma^k \, z(\text{delivery\_pct}_{i,t-k}) \cdot r_{i,t-k}$ (directly aligns holding horizon with the 5-day predictive decay).
  3. **Asymmetric / Regime-Filtered Reversal:** Fade strong moves *only* when `delivery_pct` is below cross-sectional median, avoiding stepping in front of high-delivery institutional trends.

---

### Theme B: Residual & Volatility-Scaled Short-Term Reversal
- **Key Literature:**
  - **Blitz, van der Grient & Honarvar (2024), *Journal of Portfolio Management*** (Robeco Quant Research) — *"Reversing the Trend of Short-Term Reversal"* (building on Blitz et al. 2013 & Da, Liu & Schaumburg 2011).
  - **Core Findings:**
    1. Raw short-term reversal (buying past losers, selling past winners) degrades because it inadvertently bets **against** short-term industry/sector momentum and market factors.
    2. **Sector/industry-neutral residualization** (stripping out the sector mean return $r_{i,t} - \bar{r}_{s(i),t}$) isolates the idiosyncratic liquidity-provision component and substantially improves Sharpe.
    3. **Volatility scaling** ($-r^{\text{res}}_{i,t} / \hat{\sigma}_{i,t}$) prevents the portfolio from over-allocating to noisy high-volatility names.
    4. Standalone reversal suffers severe turnover drag; it works best when paired with turnover dampening or blended with orthogonal alphas.
- **Direct Mapping to `data.csv`:**
  - Raw `ret_1d` and `ret_5d` have modest negative IC (`-0.014` at `t+1`, `-0.020` at `t+1..5`).
  - We have exact `sector` groupings (5 sectors × 8 stocks) to test **sector-residual, vol-scaled reversal** over 1d / 3d / 5d windows, and compare pure price reversal against **delivery-filtered reversal** (Theme A + B).

---

### Theme C: Alpha Decay, Crowding & Causal Regime-Adaptive Weighting
- **Key Literature:**
  - *"Not All Factors Crowd Equally: Modeling, Measuring, and Trading on Alpha Decay"* (arXiv/SSRN, 2025).
  - *"AI-Driven Alpha Decay: Algorithmic Homogenization, Reflexive Signal Erosion, and the Paradox of Intelligent Markets"* (arXiv, 2026).
  - *"Downside Risk Reduction Using Regime-Switching Signals"* (arXiv, 2024) & *"Return-Decay Residuals and Tail-Risk Forecasting"* (Lee, arXiv Dec 2025).
  - *"Adaptive Alpha Weighting with PPO"* (Chen, arXiv:2509.01393, 2025/2026) & *"Machine Learning Enhanced Multi-Factor Quantitative Trading with Bias Correction"* (Du et al., arXiv 2025/2026).
- **Core Findings:**
  1. Signals based on consensus sell-side data (like **analyst forecast revisions**) exhibit strong slow-moving drift (`lag-1 autocorr ≈ 0.895`) when under-exploited, but undergo **abrupt structural decay** once crowded or regime-shifted.
  2. Static full-sample factor weights suffer severe drawdowns after a structural break.
  3. **Causal rolling performance weighting** (using strictly past rolling IC or Sharpe, floored at zero so negative-IC signals receive zero weight) adapts to decay without look-ahead bias — *provided* lookback windows are few and validated against overfitting (as Lee 2025 warns about validation-selected artifacts).
- **Direct Mapping to `data.csv`:**
  - `analyst_rev` shows a textbook structural break:
    - **2023:** `t+1` IC `= +0.034` ($t = +3.59$), positive in 12/12 months.
    - **2024:** `t+1` IC `= +0.048` ($t = +4.82$), positive in 10/12 months.
    - **2025:** `t+1` IC `= -0.012` ($t = -1.15$), negative in 8/11 months.
  - Because `T = 750` is short, heavy ML/RL (like PPO) would massively overfit here. Instead, the disciplined institutional translation is a **simple, transparent, strictly causal rolling-IC / rolling-IR weighter** (e.g., 60d–120d lookback, $\max(0, \overline{\text{IC}}_k)$) tested for sensitivity across nearby windows!

---

### Theme D: Cost-Aware Portfolio Construction, No-Trade Buffers & Internal Trade Crossing
- **Key Literature:**
  - *"Cost-and-Turnover-Aware Portfolios in a Large Universe of Assets"* (arXiv:2412.11575, Dec 2024) — integrates proportional & quadratic transaction costs directly into portfolio selection rather than post-hoc clipping.
  - *"Optimal Two-Parameter Portfolio Management Strategy with Transaction Costs"* (arXiv:2411.07949, Nov 2024) & *"On the Effect of Alpha Decay and Transaction Costs on the Multi-period Optimal Trading Strategy"* (arXiv, Feb 2025) — formalizes **no-trade zones (hysteresis)** and optimal trading speed matched to alpha half-life.
  - Kuliga & Shnurnikov (2024), *"Turnover of Investment Portfolio via Covariance Matrix of Returns"* (arXiv:2412.03305) — quantifies how combining uncorrelated alpha streams causes opposing trades to **cross internally**, reducing net turnover below the weighted sum of standalone turnovers.
- **Direct Mathematical Rules for Our Backtest Engine:**
  1. **Exact Drifted-Weight Turnover Accounting:**
     At close of day $t$, yesterday's weights $w_{i,t-1}$ have drifted due to day $t$'s return $r_{i,t}$:
     $$w_{i,t}^{\text{pre}} = \frac{w_{i,t-1}(1 + r_{i,t})}{1 + \sum_j w_{j,t-1} r_{j,t}} \quad \text{(or uncompounded dollar-book drift } w_{i,t-1}(1 + r_{i,t}) \text{)}$$
     Daily two-sided rupee turnover per rupee of gross book is:
     $$\text{TO}_t = \sum_{i=1}^{N} \left| w_{i,t} - w_{i,t}^{\text{pre}} \right|, \qquad \text{Cost}_t = 0.0005 \times \text{TO}_t$$
     *(When `STK17` delists after `2025-01-23`, its weight transitions to `0`, properly incurring exit cost.)*
  2. **Turnover Control Mechanisms (to test cleanly without overfitting):**
     - **Signal EMA Smoothing:** Smooth fast signals before ranking/z-scoring ($s^{\text{ema}}_{i,t} = \alpha s_{i,t} + (1-\alpha) s^{\text{ema}}_{i,t-1}$), matching the signal's predictive horizon (~3–5 days for delivery-return).
     - **Partial Rebalancing (Exponential Weight Blending):** Move only fraction $\lambda \in (0, 1]$ toward the daily target weights each close:
       $$w_{i,t} = (1 - \lambda) w_{i,t}^{\text{pre}} + \lambda w_{i,t}^{\text{target}}$$
       (re-centered to stay strictly dollar- and sector-neutral). This is the closed-form solution to quadratic/proportional trading costs in Gârleanu–Pedersen style dynamic trading.
     - **No-Trade Buffer (Deadband):** Hold $w_{i,t} = w_{i,t}^{\text{pre}}$ whenever $|w_{i,t}^{\text{target}} - w_{i,t}^{\text{pre}}| < \tau$, executing trades only when signal conviction exceeds the 5 bps hurdle.
  3. **Internal Trade Crossing:** Combining a slow signal (`analyst_rev`, autocorr `0.895`) with a medium-speed microstructure signal (`delivery_pct × return`) allows offsetting trades to net out before touching the market.

---

### Theme E: News Sentiment Execution Gap & Retail Flow Attenuation
- **Key Literature:**
  - Boehmer, Jones, Zhang & Zhang (*Journal of Finance*, *"Tracking Retail Investor Activity"*) and 2023–2026 empirical updates (*"Retail Trading and Stock Return Predictability"*) showing post-2020 retail order imbalance predictability has largely attenuated into noise.
  - Recent news-sentiment microstructure studies showing strong **contemporaneous** correlation between daily textual sentiment and intraday price moves, with rapid dissipation once publication lags are enforced.
- **Direct Mapping to `data.csv`:**
  - `sentiment` has `+0.710` IC with **same-day** return (`t+0`), confirming it largely echoes day $t$'s intraday move; because it is released at `07:00` on `t+1` and we can only trade at closing prices, its earliest legal return (`t+2`) has IC `= -0.007` ($t = -1.20$) — zero tradable alpha.
  - `retail_flow` behaves as i.i.d. white noise (`lag-1 autocorr = 0.000`, zero IC across horizons `t+1..20`, zero interaction edge).
  - **Commercial implication for Task 1:** Do **not** pay for `sentiment` (look-ahead illusion) or `retail_flow` (pure noise). Scrutinize `analyst_rev` carefully: real alpha in 2023–2024, dead in 2025 → do not pay full price without investigating the 2025 breakdown (or request live/recent audit).

---

## 3. Multi-Alpha Candidate Blueprint (Sections 3 & 4 Testing Plan)

All candidates will be standardized identically (winsorized cross-sectional z-score or rank, **dollar-neutral** $\sum w_i = 0$, gross exposure $\sum |w_i| = 1.0$, **sector-neutral** within the 5 sectors) and evaluated on the exact same metrics: **Gross Sharpe, Net Sharpe (at 5 bps), Daily Turnover, Max Drawdown, and Sub-Period Breakdown (2023 / 2024 / 2025)**.

| ID | Strategy / Alpha Name | Core Signal Formula | Data Used | Turnover Control | Key Hypothesis Tested |
|---|---|---|---|---|---|
| **A1** | **Analyst Revision Drift** | Sector-neutral $z(\text{analyst\_rev}_{i,t})$ | Vendor (`analyst_rev`) | Naturally low (AC `0.895`); test light smoothing | Strong 2023–24 net Sharpe vs. 2025 regime breakdown. |
| **A2** | **Delivery-Conditioned Flow** | $\text{EMA}_h\big(z(\text{deliv}_{i,t}) \times r^{\text{res}}_{i,t}\big)$ | **Free exchange data only** (`OHLCV` + `delivery_pct`) | EMA horizon $h \in \{3, 5\}$ + partial rebalance $\lambda$ | Llorente/NSE alpha: does free data deliver steady net Sharpe across **all 3 years**? |
| **A3** | **Sector-Residual Vol-Scaled Reversal** | $-\text{ret}^{\text{res}}_{i,t,k} / \hat{\sigma}_{i,t,20}$ (plus low-delivery filter variant) | **Free exchange data only** | Multi-day window ($k=5$) + partial rebalance / deadband | Blitz (*JPM* 2024) test: can pure price reversal survive 5 bps costs? |
| **A4** | **Static Multi-Alpha Blend + Cost Control** | $w^{\text{blend}} = \alpha_1 z(\text{A1}) + \alpha_2 z(\text{A2}) + \alpha_3 z(\text{A3})$ | Vendor + Free | Internal trade crossing + partial rebalance $\lambda$ / deadband $\tau$ | Does orthogonal blending slash turnover and boost full-sample net Sharpe? |
| **A5** | **Causal Adaptive / Decay-Aware Blend** | Rolling trailing $W$-day IC weights $\propto \max(0, \overline{\text{IC}}_{k, [t-W, t-1]})$ applied to A1 & A2 | Vendor + Free | Strictly causal weights + partial rebalance $\lambda$ | Can causal decay detection protect 2025 OOS P&L without overfitting? |

---

## 4. Anti-Overfitting & Institutional Research Guardrails

1. **No look-ahead bias:** Every transformation (z-scores, volatility, EMA, rolling IC weights) uses strictly $\le t$ information; `sentiment` shifted cleanly to its `t+1` close availability.
2. **Low degrees of freedom:** With only $T = 750$ days and $N = 40$ stocks, avoid ML black boxes or exhaustive grid search. Fix theoretically sensible parameters (e.g., 5-day horizon matching the empirical IC profile) and verify stability across neighbor values (flat parameter plateau, not a lucky spike).
3. **Transparent comparison:** Report **all** tested candidate families honestly in the code logs so the selection of our single best strategy for Task 2 is auditable, reproducible, and interview-proof.
4. **Honest "Real Money" criteria:** Even if a strategy achieves a solid net Sharpe in backtest, judge live deployability against real Indian market constraints: 40-stock breadth, 2025 decay in `analyst_rev`, equity shorting/SLB borrow fees & recall risk (beyond 5 bps brokerage/impact), and synthetic-data caveats.
