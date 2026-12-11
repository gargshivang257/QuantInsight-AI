from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tools
from quant_engine import (
    BENCHMARK_OPTIONS,
    compute_portfolio_metrics,
    compute_returns,
    get_default_risk_free_rate,
    optimize_portfolio,
    run_monte_carlo_gbm,
    run_stress_tests,
    validate_and_align_prices,
)
from report_generator import generate_tearsheet_html, generate_tearsheet_markdown


def test_benchmark_options_and_default_risk_free_rates():
    assert set(BENCHMARK_OPTIONS.keys()) == {"SPY", "QQQ", "^NSEI"}
    assert get_default_risk_free_rate("SPY") == pytest.approx(0.04)
    assert get_default_risk_free_rate("QQQ") == pytest.approx(0.04)
    assert get_default_risk_free_rate("^NSEI") == pytest.approx(0.065)
    with pytest.raises(ValueError):
        tools.get_benchmark_history("INVALID_BENCH")


def test_validate_and_align_prices_misaligned_us_india_calendars():
    # 40 business days; remove 4 India holidays from RELIANCE.NS and 3 US holidays from AAPL
    all_dates = pd.date_range("2026-01-01", periods=40, freq="B")
    india_holidays = all_dates[[3, 10, 21, 33]]
    us_holidays = all_dates[[5, 16, 28]]

    us_dates = pd.DatetimeIndex(
        [d for d in all_dates if d not in us_holidays],
        tz="US/Eastern",
    )
    in_dates = pd.DatetimeIndex(
        [d for d in all_dates if d not in india_holidays],
        tz="Asia/Kolkata",
    )

    aapl_close = pd.Series(
        180.0 + np.arange(len(us_dates), dtype=float),
        index=us_dates,
        name="Close",
    )
    reliance_ohlcv = pd.DataFrame(
        {
            "Open": 2500.0 + np.arange(len(in_dates), dtype=float),
            "Close": 2505.0 + np.arange(len(in_dates), dtype=float),
        },
        index=in_dates,
    )

    aligned_inner, dq_inner = validate_and_align_prices(
        {"AAPL": aapl_close, "RELIANCE.NS": reliance_ohlcv},
        method="inner",
        reference_date=all_dates[-1] + pd.Timedelta(days=1),
    )

    # 40 union dates - 7 distinct holiday dates = 33 aligned rows
    assert dq_inner["total_union_rows"] == 40
    assert dq_inner["aligned_rows"] == 33
    assert len(aligned_inner) == 33
    assert dq_inner["dropped_dates_count"] == 7
    assert dq_inner["dropped_pct"] == pytest.approx(17.5)
    assert aligned_inner.index.tz is None
    assert dq_inner["missing_data_pct"]["AAPL"] == pytest.approx(3 / 40 * 100.0, abs=0.05)
    assert dq_inner["missing_data_pct"]["RELIANCE.NS"] == pytest.approx(4 / 40 * 100.0, abs=0.05)
    assert dq_inner["stale_tickers"] == {}
    assert any("Misaligned trading calendars" in w for w in dq_inner["warnings"])

    # Also verify forward-fill mode preserves interior dates without NaNs
    aligned_ffill, dq_ffill = tools.validate_and_align_prices(
        {"AAPL": aapl_close, "RELIANCE.NS": reliance_ohlcv},
        method="ffill",
        reference_date=all_dates[-1] + pd.Timedelta(days=1),
    )
    assert dq_ffill["aligned_rows"] == 40
    assert not aligned_ffill.isna().any().any()
    assert any("Forward-fill applied" in w for w in dq_ffill["warnings"])


def test_validate_and_align_prices_stale_data_guardrail():
    dates = pd.date_range("2026-01-05", periods=20, freq="B")
    prices = pd.DataFrame(
        {
            "AAPL": np.linspace(190.0, 200.0, len(dates)),
            "RELIANCE.NS": np.linspace(2400.0, 2450.0, len(dates)),
        },
        index=dates,
    )

    # Reference date 2 calendar days later -> fresh (no stale warning)
    _, dq_fresh = validate_and_align_prices(
        prices,
        reference_date=dates[-1] + pd.Timedelta(days=2),
    )
    assert dq_fresh["stale_tickers"] == {}
    assert dq_fresh["warnings"] == []

    # Reference date 9 calendar days later -> stale (>4 days)
    _, dq_stale = validate_and_align_prices(
        prices,
        reference_date=dates[-1] + pd.Timedelta(days=9),
    )
    assert dq_stale["stale_tickers"] == {"AAPL": 9, "RELIANCE.NS": 9}
    assert any("Stale price data" in w and "9 calendar days" in w for w in dq_stale["warnings"])


def test_risk_free_rate_propagation_into_sharpe_and_optimization():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-02", periods=90, freq="B")
    returns_df = pd.DataFrame(
        {
            "AAPL": rng.normal(0.0010, 0.012, size=len(dates)),
            "RELIANCE.NS": rng.normal(0.0008, 0.011, size=len(dates)),
        },
        index=dates,
    )
    weights = {"AAPL": 0.5, "RELIANCE.NS": 0.5}

    m_us = compute_portfolio_metrics(returns_df, weights, risk_free_rate=0.04)
    m_in = compute_portfolio_metrics(returns_df, weights, risk_free_rate=0.065)

    assert m_us["risk_free_rate"] == pytest.approx(0.04)
    assert m_in["risk_free_rate"] == pytest.approx(0.065)
    expected_sharpe_diff = (0.065 - 0.04) / m_us["annualized_vol"]
    assert (m_us["sharpe_ratio"] - m_in["sharpe_ratio"]) == pytest.approx(
        expected_sharpe_diff, rel=1e-6
    )
    assert m_in["sortino_ratio"] < m_us["sortino_ratio"]

    opt_us = optimize_portfolio(returns_df, risk_free_rate=0.04, n_frontier_points=5)
    opt_in = optimize_portfolio(returns_df, risk_free_rate=0.065, n_frontier_points=5)
    assert opt_us["rf_rate"] == pytest.approx(0.04)
    assert opt_in["rf_rate"] == pytest.approx(0.065)
    assert opt_in["max_sharpe"]["sharpe"] < opt_us["max_sharpe"]["sharpe"]


def test_generate_tearsheet_html_and_markdown_complete_and_escaped():
    dates = pd.date_range("2020-01-02", "2022-12-30", freq="B")
    rng = np.random.default_rng(101)
    returns_df = pd.DataFrame(
        {
            "AAPL": rng.normal(0.0007, 0.015, size=len(dates)),
            "RELIANCE.NS": rng.normal(0.0006, 0.014, size=len(dates)),
        },
        index=dates,
    )
    bench_series = pd.Series(
        rng.normal(0.0005, 0.012, size=len(dates)),
        index=dates,
        name="^NSEI",
    )
    weights = {"AAPL": 0.6, "RELIANCE.NS": 0.4}

    metrics = compute_portfolio_metrics(
        returns_df,
        weights,
        benchmark_returns=bench_series,
        risk_free_rate=0.065,
    )
    opt_res = optimize_portfolio(returns_df, risk_free_rate=0.065, n_frontier_points=10)
    mc_res = run_monte_carlo_gbm(returns_df, weights, n_paths=200, n_days=60, seed=42)
    stress_res = run_stress_tests(
        returns_df,
        current_weights=weights,
        max_sharpe_weights=opt_res["max_sharpe"]["weights"],
    )
    data_quality = {
        "aligned_rows": len(dates),
        "total_union_rows": len(dates) + 12,
        "dropped_dates_count": 12,
        "dropped_pct": 1.54,
        "missing_data_pct": {"AAPL": 0.5, "RELIANCE.NS": 1.0},
        "date_range": (dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")),
        "method": "inner",
        "warnings": ["Sample calendar warning <script>alert(1)</script>"],
    }

    html_out = generate_tearsheet_html(
        portfolio_metrics=metrics,
        tickers=["AAPL", "RELIANCE.NS"],
        weights=weights,
        benchmark="^NSEI",
        risk_free_rate=0.065,
        date_range=data_quality["date_range"],
        data_quality=data_quality,
        optimization_results=opt_res,
        stress_results=stress_res,
        mc_results=mc_res,
    )
    assert html_out.startswith("<!DOCTYPE html>")
    assert "@media print" in html_out
    assert "AAPL" in html_out
    assert "RELIANCE.NS" in html_out
    assert "^NSEI (NIFTY 50)" in html_out
    assert "6.50%" in html_out
    assert "Sharpe Ratio" in html_out
    assert "Sortino Ratio" in html_out
    assert "Max Drawdown" in html_out
    assert "95% Historical VaR" in html_out
    assert "95% CVaR" in html_out
    assert "Max Sharpe" in html_out
    assert "Min Vol" in html_out
    assert "2020 COVID Crash" in html_out
    assert "2022 Rate-Hike Drawdown" in html_out
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out

    md_out = generate_tearsheet_markdown(
        portfolio_metrics=metrics,
        tickers=["AAPL", "RELIANCE.NS"],
        weights=weights,
        benchmark="^NSEI",
        risk_free_rate=0.065,
        date_range=data_quality["date_range"],
        data_quality=data_quality,
        optimization_results=opt_res,
        stress_results=stress_res,
        mc_results=mc_res,
    )
    assert "# QuantInsight-AI" in md_out
    assert "UTC*" in md_out
    assert "UTC</div>" in html_out
    assert "AAPL" in md_out
    assert "RELIANCE.NS" in md_out
    assert "^NSEI (NIFTY 50)" in md_out
    assert "6.50%" in md_out
    assert "| Sharpe Ratio |" in md_out
    assert "| Sortino Ratio |" in md_out
    assert "| Max Drawdown |" in md_out
    assert "| 95% Historical VaR (Daily) |" in md_out
    assert "95% CVaR" in md_out
    assert "| Max Sharpe |" in md_out
    assert "2020 COVID Crash" in md_out

    # Graceful rendering without optional optimization or stress results
    minimal_returns = compute_returns(
        pd.DataFrame(
            {
                "AAPL": np.linspace(100.0, 120.0, 10),
                "MSFT": np.linspace(200.0, 210.0, 10),
            },
            index=pd.date_range("2026-01-01", periods=10, freq="B"),
        )
    )
    minimal_metrics = compute_portfolio_metrics(minimal_returns, [0.5, 0.5])
    minimal_html = generate_tearsheet_html(minimal_metrics)
    minimal_md = generate_tearsheet_markdown(minimal_metrics)
    assert "Optimization results were not included" in minimal_html
    assert "Optimization results were not included" in minimal_md


def _load_currency_symbol_fn():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_currency_symbol":
            mod = ast.Module(body=[node], type_ignores=[])
            namespace: dict[str, object] = {}
            exec(compile(mod, str(app_path), "exec"), namespace)  # noqa: S102
            return namespace["_currency_symbol"]
    raise AssertionError("_currency_symbol helper not found in app.py")


def test_currency_symbol_indian_and_us_tickers():
    currency_symbol = _load_currency_symbol_fn()

    assert currency_symbol("RELIANCE.NS") == "₹"
    assert currency_symbol("tcs.ns") == "₹"
    assert currency_symbol("500325.BO") == "₹"
    assert currency_symbol("tatamotors.bo") == "₹"
    assert currency_symbol("^NSEI") == "₹"
    assert currency_symbol("^nsei") == "₹"
    assert currency_symbol("^BSESN") == "₹"
    assert currency_symbol("^bsesn") == "₹"
    assert currency_symbol("AAPL") == "$"
    assert currency_symbol("SPY") == "$"
    assert currency_symbol("BTC-USD") == "$"

