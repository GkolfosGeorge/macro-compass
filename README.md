# Macro Regime Analyzer

A macro cycle analysis engine in Python.  
It reads market prices and FRED series, summarises the macro environment (rates, credit, commodities, dollar, volatility) and labels it with a cycle phase, a risk mode and a macro score. **The classification is not validated** (see [Limitations](#limitations)).

---

## What it does

Most quantitative tools focus on price signals. This system works one level above — it reads the macro environment first, then derives investment implications from it.

The analyzer monitors macro signals across commodities, rates, credit, volatility, and currency markets. It classifies the current environment into one of four cycle phases and outputs a structured snapshot.

**Cycle phases detected:**
- Early Expansion
- Late Expansion
- Early Contraction
- Late Contraction

---

## Signals monitored

| Signal | Proxy | What it captures |
|---|---|---|
| Copper / Gold ratio | HG=F / GC=F | Industrial demand vs safe haven |
| Gold / Silver ratio | GC=F / SI=F | Risk appetite |
| Yield curve | 10Y − 3M | Recession probability |
| Credit spreads | HYG / LQD | Corporate stress |
| Dollar index | DX-Y.NYB | Global liquidity conditions |
| VIX | ^VIX | Market fear / complacency |
| Real yields | DFII10 (FRED); TIP ETF proxy without a FRED key | Cost of capital |
| Cu/Gold–Yield divergence | Composite | Divergence between growth and bond signals |

Shown for information only, **not part of the score or the classification**:

| Series | Source | Note |
|---|---|---|
| Earnings Yield Gap | SPY trailing P/E vs 10Y | Latest day only; `None` if Yahoo has no P/E. No history is kept because the P/E is a single value fetched today |
| 2Y yield, 10Y − 2Y | DGS2 (FRED) | |
| High-yield OAS | BAMLH0A0HYM2 (FRED) | FRED serves only ~3 years (from 2023-12): level and 1-day change, no z-score |
| SOFR − 3M T-bill | FRED | A plain rate difference, not a FRA-OIS or TED spread |

---

---

## Features

- **Macro Score (0–10)** — sum of signal votes scaled to 0–10 (maximum 8 votes); an unvalidated summary, not a forecast
- **Probit Recession Probability** — the Estrella & Mishkin (1998) coefficients applied to the daily 10Y − 3M spread. This is an approximation of the published model, not a replication (see Limitations)
- **VIX Mean Reversion model** — Ornstein-Uhlenbeck process to estimate VIX fair value and half-life
- **Stagflation detection** — 5-state inflation classifier separating deflation, disinflation, normal, inflation, and stagflation
- **Crisis timeline analysis** — pre-crisis signal behavior across 6 historical episodes (GFC 2008, Euro Crisis 2011, China Shock 2015, Q4 2018, COVID 2020, Bear Market 2022)
- **Phase confirmation without lookahead** — the confirmed cycle phase changes only after a new raw phase has lasted `PHASE_CONFIRM_WEEKS` (8) consecutive weeks, so it lags turning points by about two months. The snapshot also reports the raw phase and whether a change is pending
- **Data quality report** — `data_quality_report()` lists the last observation, age and status (ok / stale / missing) of every input series, plus daily moves beyond 8σ (e.g. futures rolls)
- **Interactive charts** (Plotly) and **print-ready charts** (Matplotlib, 300dpi)
- **Sector rotation and asset allocation text** per cycle phase — generic textbook guidance, not validated

---

## Quickstart

```bash
git clone https://github.com/GkolfosGeorge/macro-compass.git
cd macro-compass
pip install -r requirements.txt
```

```python
from macro_analyzer import MacroAnalyzer
from macro_report import print_macro_snapshot

# Load data (downloads automatically via yfinance)
ma = MacroAnalyzer()
ma.load(start="2000-01-01")

# Current snapshot
snap = ma.get_snapshot()
print_macro_snapshot(snap)
```

**Output** (excerpt, run on 2026-12-10):
```
  MACRO ENVIRONMENT - 10/12/2026
  Cycle Phase:    Early Contraction
  Risk Mode:      RISK OFF
  Inflation Env:  STAGFLATION
  Dollar Trend:   STRONG
  Macro Score:    1.2 / 10
```

---

## Charts

Generate all interactive charts:

```python
from macro_charts import phase_timeline, probit_recession, crisis_heatmap

phase_timeline(ma).show()
probit_recession(ma).show()
crisis_heatmap(ma).show()
```

Generate print-ready static charts (300dpi PNG):

```python
from macro_charts_print import print_all
print_all(ma, snap, save=True, output_dir="charts_print")
```

---

## FRED API (optional)

Real yields (DFII10), the 2Y yield, the high-yield OAS and the SOFR − T-bill spread come from FRED and need a free API key.  
Get one at [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html) — it takes 2 minutes. The key is read from the `FRED_API_KEY` environment variable (never put it in code or notebooks):

```python
import os
ma = MacroAnalyzer(fred_api_key=os.environ.get("FRED_API_KEY"))
```

Without a key everything that feeds the score still runs; real yields fall back to the TIP ETF proxy, and the FRED-only informational series are left empty.

The old ISM PMI (NAPM) and TED spread (TEDRATE) series are no longer used: the first was removed from FRED in 2016 and the second stopped updating in January 2022.

---

## Project structure

```
macro-compass/                     # this folder IS the repo root
├── macro_analyzer.py        # Core engine — data loading, signal computation, phase classification
├── macro_charts.py          # Interactive charts (Plotly)
├── macro_charts_print.py    # Print-ready charts (Matplotlib, 300dpi)
├── macro_report.py          # Snapshot and historical analysis reports
├── Macro_Analyzer.ipynb     # Full interactive workflow (all charts, dev reload)
├── Macro_Demo.ipynb         # End-to-end walkthrough
├── macro_daily.py           # daily snapshot + mail (python macro_daily.py)
├── macro_mail.py            # mail rendering
├── macro_claude.py          # optional commentary via the Claude CLI
├── macro_economy.py         # informational FRED figures and EUR/USD for the mail
├── macro_send.py            # SMTP sending
├── prompts/                 # commentary prompt
├── deploy/                  # workflow for the private data repository + setup notes
├── requirements.txt         # runtime + pytest (pinned)
├── requirements-dev.txt     # + nbconvert / ipykernel to run the notebooks headless
├── tests/                   # offline test suite (pytest)
├── docs/WORKLOG.md          # what was changed and why (Greek)
├── LICENSE
└── README.md
```

All modules use flat, self-contained imports (e.g. `from macro_analyzer import MacroAnalyzer`) — no package structure is required to run this repo standalone. Future integration with sibling projects (trading system, portfolio analyzer — see Roadmap) will revisit this as a proper installable package when that work starts.

---

## Related Projects

`macro-compass` is one of several personal quant projects:

- **Portfolio Analyzer** — position sizing and portfolio construction. *(Live — [portfolio-analytics-toolkit](https://github.com/GkolfosGeorge/portfolio-analytics-toolkit))*
- **Trading System — Mean Reversion** — mean reversion strategy with backtesting. It has its own market-regime detector and **does not use `macro-compass` yet**. Feeding it the macro context from this project is designed but not implemented.

## Roadmap

- [ ] Trading System — Momentum/Hype Strategy — a second regime-aware trading script, complementing the mean-reversion system by capturing speculative, hype-driven momentum and herd behavior
- [ ] Commodity Analyzer — dedicated signal engine for agricultural commodities (grains, rice, lumber, fertilizers) — energy and metals are already covered natively within `macro-compass`
- [ ] Sector Rotation Scorer — momentum-weighted sector allocation

---

## Limitations

- **The classification is not validated.** The cycle phase, risk mode, macro score, sector rotation and allocation text have not been tested against forward returns or any out-of-sample data. The probit is the only component with academic backing for recession prediction, and here it is an approximation.
- **First validation result (December 2026, in-sample, 2003–2026): not confirmed.** The confirmed contraction phase warned before 1 of 5 SPY declines of 15% or more while flagged in 38.5% of weeks; a simple 10-month trend rule warned before 2 (19% of weeks) and the probit alone before 3 (12%). After a low copper/gold z-score, copper did not beat gold and SPY did not underperform; the gold/silver idea is inconclusive (7 episodes). Criteria were fixed beforehand: see [docs/PHASE2_CRITERIA.md](docs/PHASE2_CRITERIA.md), [docs/PHASE2_RESULTS.md](docs/PHASE2_RESULTS.md) and [docs/PHASE2_INTERPRETATION.md](docs/PHASE2_INTERPRETATION.md).
- **Direction after that result:** the model's stated purpose is now warning before large declines using the probit alone (above 30%), judged only on forward data from the daily log, with the protocol fixed in [docs/PHASE3_DIRECTION.md](docs/PHASE3_DIRECTION.md). The rule was chosen after seeing the in-sample result, so that result is a hypothesis, not evidence.
- **Thresholds are in-sample.** Several cut-offs were set while looking at the full history (for example, a comment in the code records a threshold relaxed "from 13% to ~25% of bullish days"). Results on the historical sample overstate what to expect going forward.
- **Futures rolls.** The commodity series (HG=F, GC=F, SI=F, CL=F, PL=F) are continuous contracts with jumps at rolls, and CL=F went negative in April 2020. Prices at or below zero are dropped and large daily moves are reported by `data_quality_report()`, but the jumps are not corrected, so ratios and z-scores that include them are affected.
- **Confirmed phase lags.** With the default 8-week confirmation, a real turning point shows up in the confirmed phase about two months late. A shorter window reacts faster with more false switches.
- **Data sources.** Prices come from Yahoo Finance (unofficial, can be revised or missing) and rates from FRED, which publishes with a delay of one to two business days. The HY OAS history is short (since 2023-12).
- Research and education only; not investment advice.

---

## License

All rights reserved. This repository is public for portfolio and demonstration purposes only — viewing it does not grant any license to use, copy, modify, or distribute the code. See [LICENSE](LICENSE) for details.

---

## Author

**George Gkolfos**  
Quantitative Investment Systems | Macro-Driven Frameworks  
[LinkedIn](https://linkedin.com/in/giorgos-gkolfos-243122119/) · [GitHub](https://github.com/GkolfosGeorge)

---

*Built for research and educational purposes. Not financial advice.*
