# QuantInsight-AI

Institutional-grade quantitative portfolio analytics, risk modeling, regime detection, and grounded AI synthesis terminal built with Python, Streamlit, SciPy, scikit-learn, Plotly, and Google Gemini APIs.

**Live Terminal:** [https://quantinsight-ai.streamlit.app/](https://quantinsight-ai.streamlit.app/)

---

## Architecture

All quantitative, machine learning, backtesting, reporting, and AI grounding engines are decoupled pure-Python modules with zero Streamlit UI dependencies, enabling deterministic offline testing and CI verification.

| Module | Responsibility |
| :--- | :--- |
| `quant_engine.py` | Portfolio risk metrics (arithmetic Sharpe, Sortino, Max Drawdown, Beta, Historical/Parametric VaR, CVaR), Markowitz SLSQP optimization, Ledoit-Wolf covariance shrinkage, 1,000-path Cholesky Monte Carlo GBM, PCA factor decomposition, and historical crisis stress tests. |
| `ml_engine.py` | Causal 3-state Gaussian HMM regime detector (forward-only filtering with warmup masking), RiskMetrics EWMA volatility recursion, and chronologically split HMM-to-MLP volatility forecaster with purge-gap enforcement. |
| `backtest_engine.py` | Zero-lookahead (`shift(1)`) SMA Crossover and Wilder RSI Mean Reversion backtesting with transaction costs, normalized timestamp alignment, and HMM stress-regime cash filtering. |
| `agent.py` | Grounded Gemini API synthesis with strict JSON schema validation, automatic lite-model and deterministic heuristic fallbacks, and dynamic benchmark labeling (`SPY`, `QQQ`, `^NSEI`). |
| `tools.py` | Normalized multi-market price/metric retrieval (`yFinance`) with non-error caching and locale-aware RSS news fallback (`US` / `IN`). |
| `report_generator.py` | Printable HTML and Markdown institutional Quant Tear-Sheet generator with UTC timestamps and unified arithmetic/CAGR return reporting. |
| `app.py` | Dark-mode (`#0B0E14` / `#111622`) 7-tab Streamlit terminal (`Market`, `Charts`, `AI Analyst`, `Risk`, `Optimizer`, `Regimes`, `Backtest`) with `@st.fragment` rerun isolation, one-click presets, dynamic `US/ET` vs. `NSE/IST` session clock, and dynamic `$` / `₹` currency formatting. |

---

## Quantitative & ML Rigor (Zero-Leakage Guarantees)

- **Causal HMM Filtering:** `fit_hmm_regimes` uses forward-only filtering (no Viterbi or backward smoothing) and masks `[0, init_train)` warmup bars from out-of-sample metrics and backtest regime filtering.
- **Chronological MLP Splits & Purge Gap:** `forecast_volatility_mlp` enforces strict chronological train/test splits, fits `StandardScaler` on training data only, and maintains a `horizon`-day purge gap between training targets and test returns.
- **Strict `shift(1)` Execution:** `backtest_engine.py` shifts all trading signals and HMM stress probabilities by one bar before applying daily returns and transaction costs.
- **Cross-Market Calendar Integrity:** `compute_returns` and `validate_and_align_prices` normalize mixed `US`/`NSE` timestamps to midnight, filter non-positive prices, and compound benchmarks on their native trading calendars before aligning onto portfolio dates.

---

## Benchmarks (`before.json` vs. `after.json`)

Measured offline across 20 iterations (`python benchmarks/run_benchmarks.py --output benchmarks/after.json`, Python 3.14.4).

### Core Engine Latency

| Operation | Before p50 (ms) | After p50 (ms) | Before p95 (ms) | After p95 (ms) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `compute_portfolio_metrics` | 3.11 | 5.55 | 4.75 | 7.17 | Includes native-calendar benchmark compounding & price guards |
| `run_backtest_sma` | 5.47 | 6.64 | 6.17 | 8.58 | Includes timestamp normalization & wipeout/finite guards |
| `run_backtest_rsi` | 6.88 | 7.96 | 7.86 | 10.57 | Unified Wilder RSI engine |
| `data_retrieval_uncached` | 4.88 | 4.75 | 6.32 | 5.92 | Normalized ticker lookup |
| `data_retrieval_cached` | 0.34 | 0.32 | 0.43 | 0.45 | **14.7x speedup** over uncached retrieval |

### Quantitative, ML & Grounding Capabilities (Added in Phases 5–8)

| Metric | Before (`fbbd836`) | After (`4cea3f6`) |
| :--- | :---: | :---: |
| Markowitz SLSQP Optimization | N/A | **101.16 ms** |
| 1,000-Path Cholesky Monte Carlo GBM | N/A | **50.64 ms** |
| HMM Regime Filter Drawdown Reduction (Synthetic) | N/A | **50.97%** |
| Ledoit-Wolf OOS Volatility Delta | N/A | **+0.000133** |
| MLP vs. EWMA Volatility RMSE Delta | N/A | **+0.010414** |
| Offline AI Grounding Eval Pass Rate (11 Cases) | N/A | **100.0% (11/11)** |

---

## Verification & CI

- **Offline Test Suite:** 64 passing `pytest` tests covering math/numerical stability, zero-leakage perturbations, cross-market alignment, 11-case AI grounding, and `streamlit.testing.v1.AppTest` UI state transitions.
- **CI Pipeline (`.github/workflows/ci.yml`):** Automated `ruff check .` and `pytest -v` on every push and pull request.
- **Live Availability (`.github/workflows/keep-alive.yml`):** 12-hour Playwright health check verifying the deployed Streamlit Cloud terminal renders without `[data-testid="stException"]`.

---

## Local Setup

```bash
git clone [https://github.com/gargshivang257/QuantInsight-AI.git](https://github.com/gargshivang257/QuantInsight-AI.git)
cd QuantInsight-AI
pip install -r requirements.txt
```

Set your Gemini API key in `.env` or `.streamlit/secrets.toml` (optional—the terminal falls back cleanly to deterministic heuristic synthesis when unset):

```toml
# .streamlit/secrets.toml
GEMINI_API_KEY = "your_api_key_here"
```

Run the terminal, linter, and offline test suite:

```bash
streamlit run app.py
ruff check .
pytest -v
```