from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import agent
import tools

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

_PERIOD_DAYS = {
    "5d": 5,
    "1mo": 25,
    "3mo": 65,
    "6mo": 130,
    "1y": 252,
    "2y": 504,
    "5y": 750,
    "10y": 750,
}


def _make_synthetic_ohlcv(ticker: str, period: str = "3mo") -> pd.DataFrame:
    n = _PERIOD_DAYS.get(period, 120)
    seed = sum(ord(ch) for ch in ticker.upper())
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n, freq="B")
    rets = rng.normal(0.0005, 0.014, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(n, 1_000_000, dtype=float),
        },
        index=dates,
    )


@pytest.fixture
def offline_market_mocks(monkeypatch):
    st.cache_data.clear()
    tools.get_stock_metrics.clear()
    tools.get_stock_history.clear()
    tools.get_news_items.clear()
    tools.get_news.clear()
    agent._get_client.clear()

    def fake_ticker(sym: str):
        return SimpleNamespace(
            history=lambda period="3mo": _make_synthetic_ohlcv(sym, period=period),
            news=[
                {
                    "title": f"{sym} quarterly update",
                    "link": f"https://example.com/{sym}",
                    "publisher": "TestWire",
                }
            ],
        )

    monkeypatch.setattr(tools.yf, "Ticker", fake_ticker)
    monkeypatch.setattr(
        tools.requests,
        "get",
        lambda *_args, **_kwargs: MagicMock(status_code=404, content=b""),
    )
    monkeypatch.setattr(agent, "_get_client", MagicMock(side_effect=ValueError("offline test")))
    yield
    st.cache_data.clear()
    agent._get_client.clear()


def test_apptest_duplicate_tickers_prevent_duplicate_key_error(offline_market_mocks):
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Enter duplicate tickers differing by case/whitespace
    at.sidebar.text_input(key="tickers_input").set_value("AAPL, aapl, MSFT,  msft ")
    at.run()
    assert not at.exception

    # Weight editor should have deduplicated AAPL and MSFT only (2 rows)
    weight_keys = [k for k in at.session_state.filtered_state if k.startswith("weights_editor_")]
    assert weight_keys == ["weights_editor_AAPL_MSFT"]

    # Clicking EXECUTE ANALYSIS should also run cleanly without duplicate rows or keys
    exec_btn = next(b for b in at.sidebar.button if b.label == "EXECUTE ANALYSIS")
    exec_btn.click()
    at.run()
    assert not at.exception
    assert "results_df" in at.session_state
    assert list(at.session_state["results_df"]["Ticker"]) == ["AAPL", "MSFT"]


def test_apptest_preset_switch_clears_stale_results_and_preserves_preset_weights(offline_market_mocks):
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Load US Tech Core preset and run analysis
    us_btn = next(b for b in at.sidebar.button if b.label == "US Tech Core")
    us_btn.click()
    at.run()
    assert not at.exception
    assert at.session_state["tickers_input"] == "AAPL, MSFT, NVDA, GOOGL"
    assert at.session_state["weight_AAPL"] == pytest.approx(30.0)

    exec_btn = next(b for b in at.sidebar.button if b.label == "EXECUTE ANALYSIS")
    exec_btn.click()
    at.run()
    assert not at.exception
    assert "results_df" in at.session_state
    assert list(at.session_state["results_df"]["Ticker"]) == ["AAPL", "MSFT", "NVDA", "GOOGL"]

    # Switching to NIFTY 50 Leaders must clear stale US Tech results & update weights/benchmark/Rf
    nifty_btn = next(b for b in at.sidebar.button if b.label == "NIFTY 50 Leaders")
    nifty_btn.click()
    at.run()
    assert not at.exception
    assert "results_df" not in at.session_state
    assert at.session_state["tickers_input"] == "RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS"
    assert at.session_state["selected_benchmark"] == "^NSEI"
    assert at.session_state["risk_free_rate_pct"] == pytest.approx(6.50)
    assert at.session_state["weight_RELIANCE.NS"] == pytest.approx(30.0)
    assert at.session_state["weight_TCS.NS"] == pytest.approx(25.0)

    # Re-executing analysis uses preset weights (30/25/25/20), not equal 25/25/25/25
    exec_btn = next(b for b in at.sidebar.button if b.label == "EXECUTE ANALYSIS")
    exec_btn.click()
    at.run()
    assert not at.exception
    assert "results_df" in at.session_state
    assert list(at.session_state["results_df"]["Ticker"]) == [
        "RELIANCE.NS",
        "TCS.NS",
        "HDFCBANK.NS",
        "INFY.NS",
    ]
    assert at.session_state["analyzed_config"]["weights"]["RELIANCE.NS"] == pytest.approx(30.0)

    # Changing Chart Horizon must update reactively without getting pinned
    at.sidebar.select_slider(key="chart_horizon").set_value("6mo")
    at.run()
    assert not at.exception
    assert at.session_state["chart_horizon"] == "6mo"
    # Backtest header markdown and Risk caption reflect active Chart Horizon (6mo, ~130 bars)
    assert any("(RELIANCE.NS, 6mo)" in md.value for md in at.markdown)
    assert any("Trading Days: 129" in cap.value for cap in at.caption)


def test_apptest_rf_propagation_to_backtest_and_portfolio_metrics(offline_market_mocks, monkeypatch):
    import backtest_engine

    captured_rf: list[float] = []
    orig_backtest = backtest_engine.run_strategy_backtest

    def spy_backtest(*args, **kwargs):
        captured_rf.append(float(kwargs.get("rf_rate", -1.0)))
        return orig_backtest(*args, **kwargs)

    monkeypatch.setattr(backtest_engine, "run_strategy_backtest", spy_backtest)

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Switch benchmark to ^NSEI (defaults Rf to 6.50%) and run analysis
    at.sidebar.selectbox(key="selected_benchmark").set_value("^NSEI")
    at.run()
    assert at.session_state["risk_free_rate_pct"] == pytest.approx(6.50)

    exec_btn = next(b for b in at.sidebar.button if b.label == "EXECUTE ANALYSIS")
    exec_btn.click()
    at.run()
    assert not at.exception
    assert captured_rf and captured_rf[-1] == pytest.approx(0.065)

    # Update Risk-Free Rate explicitly to 8.00% and verify propagation into backtest & metrics
    captured_rf.clear()
    at.sidebar.number_input(key="risk_free_rate_pct").set_value(8.0)
    at.run()
    assert not at.exception
    assert captured_rf and captured_rf[-1] == pytest.approx(0.08)
    assert any("Rf: 8.00%" in cap.value for cap in at.caption)


def test_apptest_handles_none_rsi_and_ma50_without_exception(offline_market_mocks, monkeypatch):
    # Short history (<15 bars) returns rsi=None, ma50=None from tools.get_stock_metrics
    short_df = _make_synthetic_ohlcv("SHORT", period="1mo").iloc[:10]
    monkeypatch.setattr(
        tools.yf,
        "Ticker",
        lambda sym: SimpleNamespace(history=lambda period="3mo": short_df, news=[]),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    exec_btn = next(b for b in at.sidebar.button if b.label == "EXECUTE ANALYSIS")
    exec_btn.click()
    at.run()
    assert not at.exception
    mean_rsi_metric = next(m for m in at.metric if m.label == "Mean RSI")
    assert mean_rsi_metric.value == "N/A"


def test_apptest_lazy_ai_refresh_single_asset_guard_and_subset_warning(offline_market_mocks, monkeypatch):
    import agent as agent_mod

    ai_calls = []
    orig_portfolio_fn = agent_mod.run_portfolio_analysis

    def spy_portfolio(*args, **kwargs):
        ai_calls.append(kwargs.get("benchmark"))
        return orig_portfolio_fn(*args, **kwargs)

    monkeypatch.setattr(agent_mod, "run_portfolio_analysis", spy_portfolio)

    # 1. Single-ticker portfolio + Rf tweak does not synchronously re-call run_portfolio_analysis
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.sidebar.text_input(key="tickers_input").set_value("AAPL")
    at.run()
    exec_btn = next(b for b in at.sidebar.button if b.label == "EXECUTE ANALYSIS")
    exec_btn.click()
    at.run()
    assert not at.exception
    assert len(ai_calls) == 1

    # Tweaking Rf must NOT re-run run_portfolio_analysis synchronously
    at.sidebar.number_input(key="risk_free_rate_pct").set_value(7.5)
    at.run()
    assert not at.exception
    assert len(ai_calls) == 1

    # Clicking Refresh AI Synthesis triggers re-run explicitly
    refresh_btn = next(b for b in at.button if b.label == "Refresh AI Synthesis")
    refresh_btn.click()
    at.run()
    assert not at.exception
    assert len(ai_calls) == 2

    # 2. Mixed US/India + subset missing history warning
    def subset_ticker(sym: str):
        if sym == "MISSING":
            return SimpleNamespace(
                history=lambda period="3mo": (
                    _make_synthetic_ohlcv(sym, period="6mo")
                    if period == "6mo"
                    else pd.DataFrame()
                ),
                news=[],
            )
        return SimpleNamespace(
            history=lambda period="3mo": _make_synthetic_ohlcv(sym, period=period),
            news=[],
        )

    monkeypatch.setattr(tools.yf, "Ticker", subset_ticker)
    st.cache_data.clear()
    tools.get_stock_metrics.clear()
    tools.get_stock_history.clear()

    at.sidebar.text_input(key="tickers_input").set_value("AAPL, RELIANCE.NS, MISSING")
    at.run()
    exec_btn = next(b for b in at.sidebar.button if b.label == "EXECUTE ANALYSIS")
    exec_btn.click()
    at.run()
    assert not at.exception
    assert any("MISSING" in w.value and "excluded" in w.value for w in at.warning)
