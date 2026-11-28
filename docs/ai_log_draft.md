# AI Log — Running Draft

> Running record of AI-tool use, the main prompts, and what was changed or rejected in the AI's output.
> The submitted `ai_log.pdf` (≤ ½ page) will be distilled from this file. Not submitted itself.

**Tool used:** Claude Code (Anthropic's AI coding assistant), running in a cloud session connected to this GitHub repository. It was used for literature search, data checks, documentation, and (from Stage 0 onward) code.

---

## Log

| # | Date | Main prompt (paraphrased) | What the AI produced | What I changed / decided |
|---|---|---|---|---|
| 1 | 2026-11-27 | "Design the project pipeline. Use my research notes as a reference, not a to-do list. Do fresh, in-depth research on recent quant-trading papers and how they apply to this dataset." | A literature review (~40 sources) mapped to the dataset. A data check found 42 duplicate rows, a 10× bad price (STK11), an unadjusted 1:2 split (STK18), and STK17's delisting. It also found a withdrawn paper and a wrong title in my notes. | Asked for the review to be written into my notes and kept in git history so every change is traceable. |
| 2 | 2026-11-27 | "Edit the notes with all the corrections and push to GitHub." | Notes revised: decision log, data-cleaning rules, 11 corrections to my draft, 20 pre-registered alpha variants, and a proposed pipeline. | Kept my original notes as the first commit so the diff shows exactly what changed. |
| 3 | 2026-11-27 | "I think these problems exist because this is panel data — what do you think?" | Checked it: the panel format explains the duplicates and STK17, not the split or the bad price. Pooled statistics were outlier-driven (0.067 raw vs 0.031 clean). The t-stats in my draft treated same-day rows as independent; the correct test gives t = +5.2. | My panel-data point led to a new standard: per-date rank IC with Newey–West t-stats, never pooled rows. |
| 4 | 2026-11-27 | The AI proposed a locked 2025 holdout. | — | **Rejected the locked holdout.** I proposed nested time-series cross-validation (monthly expanding-window walk-forward) instead. The AI adapted it to this data: 12-month warm-up (2 months is too little to tell signal from luck), 3 practice blocks, a boundary gap, and continuous trading costs. |
| 5 | 2026-11-27 | Open decisions: baseline, scope, ranking metric. | Options with trade-offs. | Chose: B0 as the official baseline **plus** the worst alpha as a reference; all 20 variants; ranking by after-cost Sharpe at each alpha's natural holding period. |
| 6 | 2026-11-28 | "Review my own pipeline document; explain in easy English what is right and what should change." | Point-by-point review: most of it kept; 13 changes, mainly moving selection inside the monthly rounds and replacing human picking of the top 3 with fixed rules. | Approved the changes. Corrected the AI on one point: the `xdate` header was my own accidental edit, not a vendor problem. |
| 7 | 2026-11-28 | "Is it useful to add: sector trends, sentiment stability vs. price stability, steady trends, unstable markets, a weekly view, steady weekly growth?" | Assessment: the "steady growth" idea matches a published paper (Da, Gurun & Warachka 2014, "Frog in the Pan"), so it was turned into two new trend alphas (F6a/F6b). Sector, volatility and weekly charts were recommended as description only; a sentiment "jumpiness" check for Task 1; calendar patterns rejected (they cancel in a long-short book). | My idea became the only longer-horizon alpha in the library. Approved all four recommendations; F6 written down **before** any test (22 variants). |
| 8 | 2026-11-28 | "Add these to the pipeline, then move to Stage 0." | Pipeline and notes updated (F6 formulas, Stage 0 charts, Stage 2 check). Stage 0 built: reusable cleaning module with generic detectors (no hard-coded dates), data report, 4 charts. The AI also corrected two of its own earlier statements: 3 (not 2) stock-days beyond ±8%, and an apparent ±1.238% cap on overnight gaps turned out to be normal extremes. | Awaiting my Checkpoint 0 review. |
