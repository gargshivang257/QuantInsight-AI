"""Benchmarking harness for QuantInsight-AI.

Measures P50 and P95 latency (over 20 iterations by default) for core portfolio
analytics, strategy backtesting (SMA Crossover & RSI Mean Reversion), and
uncached vs. cached market data retrieval.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Ensure repository root is importable when invoked as `python benchmarks/run_benchmarks.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Silence Streamlit's "No runtime found, using MemoryCacheStorageManager" warning in CLI runs
import streamlit as _st  # noqa: F401

logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)

import tools
from backtest_engine import run_strategy_backtest
from ml_engine import fit_hmm_regimes, forecast_volatility_mlp
from quant_engine import (
    compare_covariance_oos_volatility,
    compute_portfolio_metrics,
    compute_returns,
    optimize_portfolio,
    run_monte_carlo_gbm,
)
from tests.test_grounding_eval import evaluate_ai_grounding_pass_rate

TRADING_DAYS_5Y = 252 * 5
DEFAULT_ITERATIONS = 20
SYNTHETIC_TICKERS = ("AAPL", "MSFT", "NVDA", "TSLA", "AMZN")


def _get_git_commit() -> str:
    """Return the current short Git commit SHA, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _generate_synthetic_5y_data(
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Generate deterministic 5-year daily close prices and OHLCV for synthetic assets."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=TRADING_DAYS_5Y, freq="B")

    # Correlated market factor + idiosyncratic asset noise (GBM)
    market_rets = rng.normal(0.0004, 0.011, size=TRADING_DAYS_5Y)
    spy_prices = pd.Series(
        400.0 * np.cumprod(1.0 + market_rets),
        index=dates,
        name="SPY",
    )

    asset_specs = [
        ("AAPL", 130.0, 1.15, 0.012),
        ("MSFT", 220.0, 1.05, 0.011),
        ("NVDA", 15.0, 1.65, 0.022),
        ("TSLA", 240.0, 1.55, 0.026),
        ("AMZN", 160.0, 1.20, 0.015),
    ]

    close_data: dict[str, np.ndarray] = {}
    for ticker, start_px, beta, idio_vol in asset_specs:
        daily_rets = beta * market_rets + rng.normal(0.0001, idio_vol, size=TRADING_DAYS_5Y)
        close_data[ticker] = start_px * np.cumprod(1.0 + daily_rets)

    prices_df = pd.DataFrame(close_data, index=dates)

    # Full 5Y OHLCV DataFrame for the primary ticker (used for backtest & offline retrieval)
    aapl_close = prices_df["AAPL"].to_numpy()
    spread = np.abs(rng.normal(0.0, 0.008, size=TRADING_DAYS_5Y)) + 0.002
    ohlcv_df = pd.DataFrame(
        {
            "Open": aapl_close * (1.0 + rng.normal(0.0, 0.003, size=TRADING_DAYS_5Y)),
            "High": aapl_close * (1.0 + spread),
            "Low": aapl_close * (1.0 - spread),
            "Close": aapl_close,
            "Volume": rng.integers(30_000_000, 120_000_000, size=TRADING_DAYS_5Y),
        },
        index=dates,
    )
    return prices_df, spy_prices, ohlcv_df


def _generate_synthetic_regime_switching_prices(seed: int = 42) -> pd.Series:
    """Generate deterministic 5-year regime-switching prices (Low-Vol, Normal, High-Vol Stress)."""
    rng = np.random.default_rng(seed)
    rets = np.concatenate(
        [
            rng.normal(0.0006, 0.005, 220),
            rng.normal(0.0003, 0.012, 200),
            rng.normal(-0.0040, 0.032, 130),
            rng.normal(0.0006, 0.006, 220),
            rng.normal(0.0003, 0.012, 200),
            rng.normal(-0.0040, 0.035, 140),
            rng.normal(0.0006, 0.006, 150),
        ]
    )
    dates = pd.date_range("2021-01-04", periods=len(rets), freq="B")
    return pd.Series(100.0 * np.cumprod(1.0 + rets), index=dates, name="REGIME_SYNTH")


def _measure_iterations(fn: Any, iterations: int, warmup: int = 1) -> dict[str, float]:
    """Run `fn` for `warmup` + `iterations` calls and return P50/P95 latency in ms."""
    for _ in range(warmup):
        fn()

    samples_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)

    return {
        "p50": round(float(np.percentile(samples_ms, 50)), 4),
        "p95": round(float(np.percentile(samples_ms, 95)), 4),
    }


def _benchmark_data_retrieval_offline(
    ohlcv_df: pd.DataFrame,
    iterations: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Simulate uncached CSV/payload parsing vs. cached st.cache_data retrieval."""
    csv_payload = ohlcv_df.to_csv()

    class _MockTicker:
        def __init__(self, _ticker: str) -> None:
            self.ticker = _ticker

        def history(self, period: str = "5y") -> pd.DataFrame:
            return pd.read_csv(io.StringIO(csv_payload), index_col=0, parse_dates=True)

    original_ticker = tools.yf.Ticker
    tools.yf.Ticker = _MockTicker  # type: ignore[assignment]
    try:
        tools.get_stock_history.clear()

        def _uncached_call() -> pd.DataFrame:
            tools.get_stock_history.clear()
            return tools.get_stock_history("AAPL", period="5y")

        uncached_stats = _measure_iterations(_uncached_call, iterations=iterations, warmup=1)

        # Populate cache once, then measure warm cache hits
        tools.get_stock_history.clear()
        tools.get_stock_history("AAPL", period="5y")
        cached_stats = _measure_iterations(
            lambda: tools.get_stock_history("AAPL", period="5y"),
            iterations=iterations,
            warmup=1,
        )
    finally:
        tools.yf.Ticker = original_ticker
        tools.get_stock_history.clear()

    return uncached_stats, cached_stats


def _benchmark_data_retrieval_live(
    iterations: int,
    ticker: str = "AAPL",
) -> tuple[dict[str, float], dict[str, float]]:
    """Measure live yfinance cold-cache vs. warm-cache retrieval latency."""
    tools.get_stock_history.clear()

    def _uncached_call() -> pd.DataFrame:
        tools.get_stock_history.clear()
        df = tools.get_stock_history(ticker, period="5y")
        if df.empty:
            raise RuntimeError(f"Live yfinance returned empty data for {ticker}.")
        return df

    uncached_stats = _measure_iterations(_uncached_call, iterations=iterations, warmup=1)

    tools.get_stock_history.clear()
    tools.get_stock_history(ticker, period="5y")
    cached_stats = _measure_iterations(
        lambda: tools.get_stock_history(ticker, period="5y"),
        iterations=iterations,
        warmup=1,
    )
    tools.get_stock_history.clear()
    return uncached_stats, cached_stats


def run_benchmarks(mode: str = "offline", iterations: int = DEFAULT_ITERATIONS) -> dict[str, Any]:
    """Execute the full benchmark suite and return the structured results dict."""
    prices_df, spy_prices, primary_ohlcv = _generate_synthetic_5y_data()
    returns_df = compute_returns(prices_df)
    benchmark_returns = compute_returns(spy_prices.to_frame()).iloc[:, 0]
    weights = [1.0 / len(SYNTHETIC_TICKERS)] * len(SYNTHETIC_TICKERS)

    portfolio_stats = _measure_iterations(
        lambda: compute_portfolio_metrics(
            returns_df,
            weights=weights,
            benchmark_returns=benchmark_returns,
        ),
        iterations=iterations,
    )

    sma_stats = _measure_iterations(
        lambda: run_strategy_backtest(
            primary_ohlcv,
            strategy="SMA Crossover",
            fast_window=20,
            slow_window=50,
            transaction_cost_bps=10.0,
        ),
        iterations=iterations,
    )

    rsi_stats = _measure_iterations(
        lambda: run_strategy_backtest(
            primary_ohlcv,
            strategy="RSI Mean Reversion",
            rsi_period=14,
            oversold=30.0,
            overbought=70.0,
            transaction_cost_bps=10.0,
        ),
        iterations=iterations,
    )

    mc_stats = _measure_iterations(
        lambda: run_monte_carlo_gbm(
            returns_df,
            weights=weights,
            n_paths=1000,
            n_days=252,
            seed=42,
        ),
        iterations=iterations,
    )

    markowitz_stats = _measure_iterations(
        lambda: optimize_portfolio(
            returns_df,
            use_ledoit_wolf=False,
            n_frontier_points=30,
        ),
        iterations=iterations,
    )

    lw_oos_comparison = compare_covariance_oos_volatility(returns_df)

    regime_prices = _generate_synthetic_regime_switching_prices(seed=42)
    hmm_res = fit_hmm_regimes(regime_prices, vol_window=10, seed=42)
    hmm_bt_res = run_strategy_backtest(
        regime_prices,
        strategy="SMA Crossover",
        fast_window=20,
        slow_window=50,
        transaction_cost_bps=10.0,
        regime_stress_prob=hmm_res["regimes"]["p_stress"],
        stress_threshold=0.6,
    )
    vol_forecast_res = forecast_volatility_mlp(
        regime_prices,
        horizon=5,
        train_fraction=0.75,
        ewma_lambda=0.94,
        vol_window=10,
        seed=42,
        hmm_result=hmm_res,
    )
    ai_grounding_pass_rate = evaluate_ai_grounding_pass_rate()

    if mode == "live":
        uncached_stats, cached_stats = _benchmark_data_retrieval_live(iterations=iterations)
    else:
        uncached_stats, cached_stats = _benchmark_data_retrieval_offline(
            primary_ohlcv,
            iterations=iterations,
        )

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "git_commit": _get_git_commit(),
        "python_version": platform.python_version(),
        "mode": mode,
        "iterations": iterations,
        "latency_ms": {
            "compute_portfolio_metrics": portfolio_stats,
            "run_backtest_sma": sma_stats,
            "run_backtest_rsi": rsi_stats,
            "data_retrieval_uncached": uncached_stats,
            "data_retrieval_cached": cached_stats,
        },
        "placeholders": {
            "monte_carlo_1000_ms": mc_stats["p50"],
            "markowitz_solve_ms": markowitz_stats["p50"],
            "ledoit_wolf_oos_vol_diff": round(float(lw_oos_comparison["oos_vol_diff"]), 6),
            "hmm_drawdown_reduction_pct": round(float(hmm_bt_res["drawdown_reduction_pct"]), 4),
            "mlp_vs_ewma_rmse_delta": round(float(vol_forecast_res["mlp_vs_ewma_rmse_delta"]), 6),
            "ai_grounding_pass_rate": round(float(ai_grounding_pass_rate), 4),
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run QuantInsight-AI performance benchmarks.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/before.json"),
        help="Path to write JSON benchmark output (default: benchmarks/before.json).",
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Benchmark mode: deterministic 'offline' synthetic data or 'live' yfinance.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help=f"Timed iterations per benchmark (default: {DEFAULT_ITERATIONS}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    results = run_benchmarks(mode=args.mode, iterations=args.iterations)

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark results ({args.mode}, {args.iterations} iters) to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
