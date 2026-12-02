"""Pipeline Stage 8 (part 1) — THE run: 23 monthly rounds under the frozen rules, executed once.

Run from the repository root:   python research/stage8_run.py
Writes research/trial_ledger.csv and research/outputs/stage8/ (report, picks, daily returns, chart).
Refuses to run unless docs/frozen_rules.md says FROZEN and the strategy code is unchanged since the
freeze commit.
"""
from __future__ import annotations

import math
import pathlib
import subprocess
import sys
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
from alphas import build_alphas  # noqa: E402
from backtest import metrics, run_backtest, yearly  # noqa: E402
from common import build_panel, clean, load_raw  # noqa: E402
from portfolio import natural_horizon  # noqa: E402
from walkforward import assemble, ledger_rows, make_rounds, precompute, select  # noqa: E402

FREEZE_COMMIT = "6679c94"
STRATEGY_CODE = ["research/common.py", "research/alphas.py", "research/portfolio.py",
                 "research/backtest.py", "research/walkforward.py"]
OUT = ROOT / "research" / "outputs" / "stage8"
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- guard: frozen rules only
frozen = "Status: FROZEN" in (ROOT / "docs" / "frozen_rules.md").read_text()
unchanged = subprocess.run(["git", "diff", "--quiet", FREEZE_COMMIT, "--", *STRATEGY_CODE], cwd=ROOT).returncode == 0
if not (frozen and unchanged):
    sys.exit("Refusing to run: rules not frozen, or strategy code changed since the freeze commit.")
head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()

report: list[str] = []
h_ = lambda t, lvl=2: report.append(f"\n{'#' * lvl} {t}\n")  # noqa: E731
p = report.append


def md_table(df, fmt="{:+.2f}", index=True):
    d = df.reset_index() if index else df
    out = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * d.shape[1]]
    for row in d.itertuples(index=False):
        out.append("| " + " | ".join(
            ("" if pd.isna(v) else fmt.format(v)) if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |")
    return "\n".join(out)


def deflated_sharpe(net: pd.Series, luck_sd_annual: float, n_trials: int) -> tuple[float, float]:
    """Bailey & Lopez de Prado (2014): probability that the true Sharpe beats the best Sharpe expected from
    n_trials attempts by luck alone. luck_sd_annual = how much ONE Sharpe estimate wobbles by luck over
    this many days (measured in Stage 1 with 1,000 random signals). Returns (DSR, luck threshold)."""
    x = net.dropna()
    sr, T = x.mean() / x.std(), len(x)
    g3, g4 = x.skew(), x.kurt() + 3
    z = NormalDist().inv_cdf
    emc = 0.5772156649
    sr0 = luck_sd_annual * ((1 - emc) * z(1 - 1 / n_trials) + emc * z(1 - 1 / (n_trials * math.e)))
    dsr = NormalDist().cdf((sr - sr0 / math.sqrt(252)) * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    return dsr, sr0


# --------------------------------------------------------------------------- the run
res = clean(load_raw(ROOT / "data.csv"))
P = build_panel(res.df)
pre = precompute(P, build_alphas(P))
dates, r = pre["dates"], pre["r"]
rounds = make_rounds(dates)
sels = [select(pre, rd) for rd in rounds]
picks = [s["h"] for s in sels]
ledger = pd.DataFrame([row for s in sels for row in ledger_rows(s)])
ledger.to_csv(ROOT / "research" / "trial_ledger.csv", index=False)

ex0, ex1 = rounds[0]["exam_start"], rounds[-1]["exam_end"]
window = slice(ex0, ex1)


def run(picks_by_round):
    bt = run_backtest(assemble(pre, rounds, picks_by_round), r)
    return bt.loc[window]


lines = {"Strategy (monthly re-selection)": run(picks)}
lines["B0 baseline (raw 1-day reversal)"] = run([{"B0": 1}] * len(rounds))
lines["Option B (Round 1's fixed blend)"] = run([picks[0]] * len(rounds))
standalone = {}
for k in pre["A"]:
    hk = [{k: natural_horizon(pre["cache"][k], dates, rd["learn_start"], rd["learn_end"])[0]} for rd in rounds]
    standalone[k] = run(hk)
sa_sr = {k: metrics(v)["net Sharpe"] for k, v in standalone.items()}
worst = min(sa_sr, key=sa_sr.get)
lines[f"Worst alpha ({worst}, standalone)"] = standalone[worst]

# in-sample comparison: the same rules, but choosing once with ALL the data (hindsight)
months = dates.to_period("M")
last_m = months[-1]
blocks = []
for b in range(3):
    lo = last_m - 2 * (3 - b) + 1
    bd = dates[(months >= lo) & (months <= lo + 1)]
    blocks.append((bd[0], bd[-1]))
hindsight = select(pre, {"exam_month": "hindsight", "learn_start": dates[0], "learn_end": dates[-1], "blocks": blocks})
lines_is = run([hindsight["h"]] * len(rounds))

# --------------------------------------------------------------------------- report
A_ = lines["Strategy (monthly re-selection)"]
mA = metrics(A_)
h_("Stage 8 report — the 23-round run (executed once under the frozen rules)", 1)
p(f"Generated by `research/stage8_run.py` at commit `{head}`; rules frozen at `{FREEZE_COMMIT}` "
  f"(`docs/frozen_rules.md`); strategy code verified unchanged since the freeze. Out-of-sample window: "
  f"**{ex0.date()} → {ex1.date()}** ({len(A_)} trading days). Every number below is out of sample: each month "
  "was traded with choices made only from earlier data.")

h_("1. Task 2 headline numbers — the strategy")
lo, hi = mA["net Sharpe 95% CI"]
head_tbl = pd.DataFrame({"value": [
    f"{mA['gross Sharpe']:+.2f}", f"{mA['net Sharpe']:+.2f}", f"{lo:+.2f} to {hi:+.2f}",
    f"{mA['daily turnover (two-sided)']:.0%} of the book (one-sided {mA['daily turnover (two-sided)'] / 2:.0%})",
    f"{mA['annual return (net)']:+.1%}", f"{mA['annual volatility']:.1%}",
    f"{mA['max drawdown']:.1%} (longest spell below a peak: {mA['longest drawdown (days)']} days)",
    f"{mA['hit rate']:.0%}", f"{mA['break-even cost (bps)']:.1f} bps"]},
    index=["Sharpe before costs", "Sharpe after 5 bps costs", "after-cost Sharpe, 95% interval",
           "daily turnover", "annual return after costs", "annual volatility", "maximum drawdown",
           "profitable days", "break-even cost per rupee traded"])
head_tbl.index.name = "metric"
p(md_table(head_tbl))
yr = yearly(A_)
yr.index.name = "year"
p("\n**By year:**\n")
p(md_table(yr.assign(**{"net return": yr["net return"].map(lambda v: f"{v:+.1%}"),
                         "daily turnover": yr["daily turnover"].map(lambda v: f"{v:.0%}")})))

h_("2. Against the comparison lines declared before the run")
comp = pd.DataFrame({k: {"Sharpe before costs": metrics(v)["gross Sharpe"], "Sharpe after costs": metrics(v)["net Sharpe"],
                         "daily turnover": metrics(v)["daily turnover (two-sided)"],
                         "annual return after costs": metrics(v)["annual return (net)"],
                         "max drawdown": metrics(v)["max drawdown"],
                         "break-even (bps)": metrics(v)["break-even cost (bps)"]} for k, v in lines.items()}).T
comp.index.name = "line"
show = comp.copy()
for c in ["daily turnover", "annual return after costs", "max drawdown"]:
    show[c] = show[c].map(lambda v: f"{v:+.0%}" if c != "daily turnover" else f"{v:.0%}")
p(md_table(show))
p(f"\nOption B = {', '.join(f'{k} (hold {h}d)' for k, h in picks[0].items())}, chosen on 2023 only and never changed. "
  "After-cost Sharpe by year — strategy: " + ", ".join(f"{y} {v:+.2f}" for y, v in yearly(A_)["net Sharpe"].items())
  + "; Option B: " + ", ".join(f"{y} {v:+.2f}" for y, v in yearly(lines["Option B (Round 1's fixed blend)"])["net Sharpe"].items()) + ".")

h_("3. Who got picked, month by month")
pk = pd.DataFrame([{"exam month": rd["exam_month"],
                    "alphas traded (holding days)": ", ".join(f"{k} ({h}d)" for k, h in pc.items()) or "none — no positions",
                    "count": len(pc)} for rd, pc in zip(rounds, picks)])
pk.to_csv(OUT / "who_got_picked.csv", index=False)
p(md_table(pk, index=False))
freq = pd.Series([k for pc in picks for k in pc]).value_counts()
p("\n**Times picked (of 23 months):** " + ", ".join(f"{k} {v}" for k, v in freq.items()) + ".")
p(f"Months with no positions: {sum(1 for pc in picks if not pc)}; months with fewer than 3 alphas: "
  f"{sum(1 for pc in picks if 0 < len(pc) < 3)}.")

h_("4. Honesty checks")
mIS = metrics(lines_is)
p(f"- **In-sample vs out-of-sample.** Choosing once with hindsight (all data, same rules: "
  f"{', '.join(f'{k} ({h}d)' for k, h in hindsight['h'].items()) or 'none'}) would show an after-cost Sharpe of "
  f"**{mIS['net Sharpe']:+.2f}** over the same days, versus **{mA['net Sharpe']:+.2f}** for the honest walk-forward. "
  "The gap is what peeking would have added.")
nb = pd.read_csv(ROOT / "research" / "outputs" / "stage1" / "null_bands.csv", index_col=[0, 1])
band = nb.loc[("SR", "full sample")]
n_null = 748   # trading days behind the Stage 1 full-sample luck band
luck_sd = (band["97.5%"] - band["2.5%"]) / (2 * 1.96) * math.sqrt(n_null / len(A_))
dsr, thr = deflated_sharpe(A_["net"], luck_sd, n_trials=len(pre["bt"]))
cross = np.array([pre["bt"][k]["net"].loc[window].mean() / pre["bt"][k]["net"].loc[window].std() * math.sqrt(252)
                  for k in pre["bt"]])
dsr_wrong, thr_wrong = deflated_sharpe(A_["net"], float(np.std(cross)), n_trials=len(pre["bt"]))
p(f"- **Deflated (luck-adjusted) Sharpe.** Counting all {len(pre['bt'])} configurations the loop considered "
  f"(22 alphas × 4 holding periods; `research/trial_ledger.csv` has {len(ledger):,} practice-test rows): one "
  f"Sharpe estimate over {len(A_)} days wobbles by about ±{luck_sd:.2f} from luck alone (measured in Stage 1 with "
  f"1,000 random signals; theory gives {math.sqrt(252 / len(A_)):.2f}), so the best of {len(pre['bt'])} pure-luck tries "
  f"would reach about **{thr:+.2f}**. Probability that the strategy's true after-cost Sharpe beats that: **{dsr:.0%}**.")
p(f"  - *Correction logged (D34):* the first version of this report used the spread of the 88 configurations' own "
  f"Sharpes ({np.std(cross):.2f}) as the luck spread, giving a bar of {thr_wrong:+.2f} and {dsr_wrong:.0%}. That spread "
  "mostly reflects real cost differences between alphas (noisy alphas traded daily are reliably poor), not luck, "
  "so it overstated luck. The strategy and its results are untouched; only this statistic was corrected.")
B_ = lines["Option B (Round 1's fixed blend)"]
diff = A_["net"] - B_["net"]
p(f"- **Did re-picking monthly beat the fixed blend?** No: the daily difference between the strategy and Option B "
  f"averages {diff.mean() * 252:+.1%} a year (t = {diff.mean() / diff.std() * math.sqrt(len(diff)):+.2f}) — no "
  "meaningful difference in this sample. Both rest on the same core signal (delivery × return, F4).")
w = (1 + A_["net"]).cumprod()
ddv = 1 - w / w.cummax()
trough = ddv.idxmax()
peak = w.loc[:trough].idxmax()
recov = w.loc[trough:][w.loc[trough:] >= w.loc[peak]]
p(f"- **Worst stretch:** {ddv.max():.1%} from {peak:%d %b %Y} to {trough:%d %b %Y} — exactly when `analyst_rev` "
  f"broke — recovered by {recov.index[0]:%d %b %Y}." if len(recov) else f"- **Worst stretch:** {ddv.max():.1%}, not yet recovered.")
p(f"- **Standalone alphas** (each run alone through the same walk-forward), after-cost Sharpe: "
  + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(sa_sr.items(), key=lambda kv: -kv[1])) + ".")

# --------------------------------------------------------------------------- chart
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False})
fig, ax = plt.subplots(figsize=(10, 5.4))
style = {"Strategy (monthly re-selection)": ("#257de0", "-", 2.2),
         "B0 baseline (raw 1-day reversal)": ("#f47230", "-", 1.4),
         "Option B (Round 1's fixed blend)": ("#00b894", "-", 1.4),
         f"Worst alpha ({worst}, standalone)": ("#f2a600", "-", 1.4)}
ends = {}
cumg = (1 + A_["gross"]).cumprod() - 1
ax.plot(cumg.index, cumg * 100, color="#257de0", ls="--", lw=1.4, label="Strategy, before costs")
ends["Strategy, before costs"] = cumg.iloc[-1] * 100
for name, bt in lines.items():
    c, ls, lw = style[name]
    cum = (1 + bt["net"]).cumprod() - 1
    ax.plot(cum.index, cum * 100, color=c, ls=ls, lw=lw, label=name + (", after costs" if name.startswith("Strategy") else ""))
    ends[name] = cum.iloc[-1] * 100
ax.axhline(0, color=AXIS, lw=0.8)
ax.set_ylabel("Cumulative return (%)")
ax.set_xlim(A_.index[0], A_.index[-1] + pd.Timedelta(days=150))
ylo, yhi = ax.get_ylim()
gap, prev = (yhi - ylo) * 0.05, -np.inf
for name, v in sorted(ends.items(), key=lambda kv: kv[1]):
    y = max(v, prev + gap)
    prev = y
    short = {"Strategy, before costs": "Strategy (gross)", "Strategy (monthly re-selection)": "Strategy (net)",
             "B0 baseline (raw 1-day reversal)": "B0", "Option B (Round 1's fixed blend)": "Option B"}.get(name, f"Worst ({worst})")
    ax.annotate(f"{short} {v:+.0f}%", xy=(mdates.date2num(A_.index[-1]), v),
                xytext=(mdates.date2num(A_.index[-1]) + 6, y), textcoords="data", va="center", color=INK, fontsize=8.5)
ax.legend(loc="upper left", fontsize=8.5, labelcolor=INK)
ax.set_title("Task 2 strategy, out of sample (Jan 2024 – Nov 2025)", loc="left", color=INK, fontsize=11,
             fontweight="bold", pad=18)
ax.text(0, 1.02, f"Daily long-short, sector- and dollar-neutral; 5 bps per rupee traded. After-cost Sharpe "
        f"{mA['net Sharpe']:+.2f}, before costs {mA['gross Sharpe']:+.2f}, daily turnover {mA['daily turnover (two-sided)']:.0%}.",
        transform=ax.transAxes, color=INK2, fontsize=8.5)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.tight_layout()
fig.savefig(OUT / "cumulative_returns.png", dpi=200)
plt.close(fig)
p("\n![Cumulative returns](cumulative_returns.png)\n")

pd.DataFrame({k: v["net"] for k, v in lines.items()} | {"Strategy gross": A_["gross"],
             "Strategy turnover": A_["turnover"]}).to_csv(OUT / "daily_returns.csv")
(OUT / "stage8_run_report.md").write_text("\n".join(report) + "\n")
print("\n".join(report))
