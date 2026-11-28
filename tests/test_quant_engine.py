
import numpy as np
import pandas as pd
import pytest

from quant_engine import (
    TRADING_DAYS_PER_YEAR,
    compute_correlation_matrix,
    compute_portfolio_metrics,
    compute_returns,
    normalize_weights,
)


def _make_dates(n: int, tz: str | None = None) -> pd.DatetimeIndex:
    return pd.date_range("2026-01-01", periods=n, freq="B", tz=tz)


def test_compute_returns_basic_and_alignment():
    dates = _make_dates(5)
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 110.0, 121.0, 121.0, 133.1],
            "MSFT": [np.nan, 200.0, 210.0, 220.5, 220.5],
        },
        index=dates,
    )
    ret = compute_returns(prices)
  
    assert len(ret) == 3
    assert list(ret.columns) == ["AAPL", "MSFT"]
    assert pytest.approx(ret["AAPL"].iloc[0], rel=1e-6) == 0.10
    assert pytest.approx(ret["MSFT"].iloc[0], rel=1e-6) == 0.05


def test_compute_returns_ohlcv_close_without_adj_close():
    dates = _make_dates(4)
    ohlcv = pd.DataFrame(
        {
            "Open": [99.0, 101.0, 102.0, 103.0],
            "High": [101.0, 103.0, 104.0, 105.0],
            "Low": [98.0, 100.0, 101.0, 102.0],
            "Close": [100.0, 105.0, 105.0, 115.5],
            "Volume": [1000, 1100, 1200, 1300],
        },
        index=dates,
    )
    ret = compute_returns(ohlcv)
    assert list(ret.columns) == ["Close"]
    assert len(ret) == 3
    assert pytest.approx(ret["Close"].iloc[0], rel=1e-6) == 0.05
    assert pytest.approx(ret["Close"].iloc[2], rel=1e-6) == 0.10


def test_weight_normalization_and_validation():
    norm = normalize_weights([2.0, 6.0], ["AAPL", "NVDA"])
    assert np.allclose(norm, [0.25, 0.75])

    norm_dict = normalize_weights({"NVDA": 30.0, "AAPL": 10.0}, ["AAPL", "NVDA"])
    assert np.allclose(norm_dict, [0.25, 0.75])

    with pytest.raises(ValueError):
        normalize_weights([-1.0, 2.0], ["AAPL", "NVDA"])

    with pytest.raises(ValueError):
        normalize_weights([0.0, 0.0], ["AAPL", "NVDA"])


def test_portfolio_metrics_sharpe_sortino_drawdown_beta_var():
   
    dates = _make_dates(65)
    rng = np.random.default_rng(42)

    bench_rets = pd.Series(
        rng.normal(0.0005, 0.01, size=len(dates)),
        index=dates,
        name="Close",
    )
   
    ret_a = 2.0 * bench_rets + rng.normal(0.0002, 0.002, size=len(dates))
    ret_b = 0.5 * bench_rets + rng.normal(0.0001, 0.002, size=len(dates))

    returns_df = pd.DataFrame({"A": ret_a, "B": ret_b}, index=dates)

   
    metrics = compute_portfolio_metrics(
        returns_df,
        weights=[3.0, 1.0],
        benchmark_returns=bench_rets,
        rf_rate=0.04,
    )

    assert metrics["short_history"] is False
    assert metrics["warning"] is None
    assert metrics["trading_days"] == 65
    assert pytest.approx(metrics["effective_weights"]["A"], rel=1e-6) == 0.75
    assert pytest.approx(metrics["effective_weights"]["B"], rel=1e-6) == 0.25

    port_rets = 0.75 * ret_a + 0.25 * ret_b
    expected_vol = float(port_rets.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    assert pytest.approx(metrics["annualized_vol"], rel=1e-6) == expected_vol

    expected_cagr = float(((1.0 + port_rets).prod()) ** (252 / 65) - 1.0)
    assert pytest.approx(metrics["annualized_return"], rel=1e-6) == expected_cagr

    expected_sharpe = (expected_cagr - 0.04) / expected_vol
    assert pytest.approx(metrics["sharpe_ratio"], rel=1e-6) == expected_sharpe

    daily_rf = 0.04 / TRADING_DAYS_PER_YEAR
    downside = np.minimum(port_rets.to_numpy() - daily_rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    expected_sortino = (expected_cagr - 0.04) / downside_dev
    assert pytest.approx(metrics["sortino_ratio"], rel=1e-6) == expected_sortino

    expected_beta = float(
        np.cov(port_rets, bench_rets, ddof=1)[0, 1] / np.var(bench_rets, ddof=1)
    )
    assert pytest.approx(metrics["beta"], rel=1e-6) == expected_beta
    
    assert 1.4 < metrics["beta"] < 1.85

    expected_var = float(np.percentile(port_rets, 5))
    assert pytest.approx(metrics["var_95"], rel=1e-6) == expected_var


def test_max_drawdown_exact_peak_and_trough():
    dates = _make_dates(5)
   
    rets = pd.DataFrame(
        {"ASSET": [0.20, -0.25, 0.20, 0.2222222222]},
        index=dates[1:],
    )
    metrics = compute_portfolio_metrics(rets, weights=[1.0])

    assert metrics["short_history"] is True
    assert metrics["warning"] is not None
    assert pytest.approx(metrics["max_drawdown"], rel=1e-6) == -0.25
    assert metrics["max_drawdown_peak_date"] == dates[1]
    assert metrics["max_drawdown_trough_date"] == dates[2]
    assert len(metrics["drawdown_series"]) == 4


def test_tz_aware_benchmark_alignment():
    dates_naive = _make_dates(10)
    dates_ny = _make_dates(10, tz="US/Eastern")

    returns_df = pd.DataFrame(
        {"A": np.linspace(-0.02, 0.03, 10)},
        index=dates_naive,
    )
    bench = pd.Series(np.linspace(-0.01, 0.02, 10), index=dates_ny)

    metrics = compute_portfolio_metrics(returns_df, [1.0], benchmark_returns=bench)
    assert metrics["beta"] is not None
    assert pytest.approx(metrics["beta"], rel=1e-6) == 1.6666666667


def test_correlation_matrix():
    dates = _make_dates(10)
    x = np.linspace(-0.03, 0.03, 10)
    returns_df = pd.DataFrame({"X": x, "Y": 2.0 * x, "Z": -x}, index=dates)
    corr = compute_correlation_matrix(returns_df)
    assert pytest.approx(corr.loc["X", "Y"], rel=1e-6) == 1.0
    assert pytest.approx(corr.loc["X", "Z"], rel=1e-6) == -1.0
