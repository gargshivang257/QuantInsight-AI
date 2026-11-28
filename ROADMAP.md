# QuantInsight-AI — Feature Roadmap

> **Scope (confirmed):** Phases 1–3 only. SU-4 (Watchlist & Alerts) is permanently dropped.
> **Models:** `gemini-4-hydrogen` for main analysis, `gemini-3.5-flash-lite` for lightweight paths.
> **Last updated:** 2026-11-29

---

## Phase 1 — Foundation & Stability (Quick Wins)

All 14 items shipped in branch `fix/phase-1-stability`.

| # | Item | File(s) | Status |
|---|------|---------|--------|
| QW-1  | `@st.cache_data` on `get_stock_metrics`, `get_news`, `get_stock_history`; `@st.cache_resource` on Gemini client | `tools.py`, `agent.py` | ✅ Done |
| QW-2  | Store `results_df`, `analysis_map`, `latency` in `st.session_state` | `app.py` | ✅ Done |
| QW-3  | Real latency timer + accurate US market hours (9:30 AM – 4:00 PM ET, Mon–Fri) | `app.py` | ✅ Done |
| QW-4  | Remove Chinese "分析报告" from AI tab headers | `app.py` | ✅ Done |
| QW-5  | RSI-14 uses Wilder's EMA (`ewm(alpha=1/14, adjust=False)`) instead of SMA | `tools.py` | ✅ Done |
| QW-6  | Eliminate triple yfinance fetch — `get_stock_history()` shared by chart tab & agent | `tools.py`, `agent.py`, `app.py` | ✅ Done |
| QW-7  | Pin all dependency versions in `requirements.txt` | `requirements.txt` | ✅ Done |
| QW-8  | "Not financial advice" disclaimer in sidebar | `app.py` | ✅ Done |
| QW-9  | Structured JSON output from Gemini (`response_mime_type="application/json"`); model upgraded to `gemini-4-hydrogen` | `agent.py` | ✅ Done |
| QW-10 | Technical chart expanders collapsed by default; only first expander auto-opens | `app.py` | ✅ Done |
| QW-11 | Table: `hide_index=True`, `$`-formatted prices, uniform RSI decimals | `app.py` | ✅ Done |
| QW-12 | Empty-input no longer wipes the welcome screen; session state preserved | `app.py` | ✅ Done |
| QW-13 | News scraper scoped to `ticker + company shortName`, deduplicated, relevance-validated | `tools.py` | ✅ Done |
| QW-14 | Unified label "Risk Score" everywhere (removed "Quant Score" inconsistency) | `app.py` | ✅ Done |

**Bonus (Phase 1):**
- MA50 overlay added to Technical Terminal charts (was missing despite being advertised).
- Sidebar updated: money-bag clipart replaced with clean text header; EXECUTE ANALYSIS uses `type="primary"`.
- Sidebar accent color clash resolved via CSS override.
- Error message wording humanised ("Ticker not found" vs "Engine Failure").
- Exponential backoff (2^n seconds) replaces fixed 5s sleep in `safe_generate`.

---

## Phase 2 — Quant Core (SU-1 + SU-2)

> **Target branch:** `feature/phase-2-quant-core`

### SU-1: Portfolio Analytics Engine

**New file:** `quant_engine.py`

```
quant_engine.py
  ├── compute_returns(prices_df)                     → daily returns DataFrame
  ├── compute_portfolio_metrics(returns_df, weights) → dict
  │     ├── annualized_return   (CAGR)
  │     ├── annualized_vol      (σ√252)
  │     ├── sharpe_ratio        ((Rp − Rf) / σp)      Rf = 10yr Treasury
  │     ├── sortino_ratio       ((Rp − Rf) / σ_down)
  │     ├── max_drawdown        (peak-to-trough, with dates)
  │     └── beta                (Cov(Rp, Rm) / Var(Rm)) vs SPY
  ├── compute_correlation_matrix(returns_df)          → DataFrame
  └── compute_var(returns_df, confidence=0.95)        → float (Historical VaR)
```

**New tab in `app.py`:** `📊 Portfolio Risk`
- KPI row: Sharpe, Sortino, Max Drawdown, Beta, 95% VaR
- Cumulative return chart (portfolio vs SPY)
- Drawdown underwater chart
- Correlation heatmap (`px.imshow`)

**Libraries:** `numpy`, `pandas`, `scipy`, `plotly` — all already in stack.

**Edge cases:**
- Align assets to their common start date (latest listing date).
- Minimum 60-day history guard before Sharpe/Sortino are shown.
- Weights must sum to 1.0 — normalise silently, show user the effective weights.

---

### SU-2: AI Comparative Analysis (Upgraded)

**Modified file:** `agent.py`

Key changes:
1. **Enriched data payload** — full `quant_engine` output per asset + SPY benchmark metrics fed into prompt.
2. **Portfolio-level prompt** — single call covering all tickers; cross-asset comparison, concentration risk, diversification gaps.
3. **System prompt** — strict grounding instructions (CFA-style): only reference supplied data, no price predictions, flag data gaps.
4. **Structured output schema:**
   ```json
   {
     "portfolio_risk_score": 0-100,
     "biggest_risk":          "...",
     "diversification_note":  "...",
     "per_asset": [
       {"ticker": "...", "risk_score": 0-100, "verdict": "BUY|HOLD|SELL", "reasoning": "..."}
     ],
     "overall_recommendation": "..."
   }
   ```
5. **Replace TextBlob** with Gemini-based financial sentiment classification (no new dependencies).

---

## Phase 3 — Backtest (SU-3)

> **Target branch:** `feature/phase-3-backtest`

### SU-3: Interactive Backtest Module

**New file:** `backtest.py`

```
backtest.py
  ├── run_backtest(tickers, weights, start_date, end_date) → BacktestResult
  ├── BacktestResult (dataclass)
  │     ├── cumulative_returns   pd.Series (portfolio + SPY)
  │     ├── drawdown_series      pd.Series
  │     ├── rolling_sharpe       pd.Series (60-day window)
  │     ├── yearly_returns       pd.DataFrame (calendar heatmap data)
  │     └── summary_stats        dict (total return, CAGR, max DD, Sharpe, Sortino)
  └── Cache: @st.cache_data(ttl=3600)
```

**New tab in `app.py`:** `⏪ Backtest`
- Date range picker (default: 1 year)
- Weight sliders per ticker
- Equity curve (portfolio vs SPY, log scale toggle)
- Underwater drawdown chart
- Rolling 60-day Sharpe chart
- Calendar-year returns table (colour-coded)

**Libraries:** `numpy`, `pandas`, `plotly` — no new dependencies.

**Edge cases:**
- Survivorship bias warning for tickers with truncated history.
- Align start date to latest available date across all assets.
- Assumes buy-and-hold (no rebalancing) in v1.
- Transaction costs explicitly excluded (note in UI).

---

## Skip / Avoid (unchanged)

| Feature | Reason to Skip |
|---------|---------------|
| Real-time streaming price ticker | Streamlit re-runs entire script on each update; polling will burn yfinance rate limits and cause constant flickering. Zero analytical value. |
| User authentication / login | Tangential to quant value prop; adds massive surface area for bugs. Use SQLite per-session if persistence is needed. |
| Options chain / derivatives pricing | yfinance options data is unreliable. Half-baked implementation is worse than none. Focus on doing equity portfolio analytics well first. |
