
import numpy as np
import pandas as pd
import pytest

from quant_engine import (
    TRADING_DAYS_PER_YEAR,
    compare_covariance_oos_volatility,
    compute_correlation_matrix,
    compute_pca_decomposition,
    compute_portfolio_metrics,
    compute_returns,
    normalize_weights,
    optimize_portfolio,
    run_monte_carlo_gbm,
    run_stress_tests,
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

    expected_arith = float(port_rets.mean() * TRADING_DAYS_PER_YEAR)
    assert pytest.approx(metrics["arithmetic_annualized_return"], rel=1e-6) == expected_arith

    expected_sharpe = (expected_arith - 0.04) / expected_vol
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


def _make_synthetic_multi_asset_returns(n_days: int = 300, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    factor = rng.normal(0.0004, 0.01, size=n_days)
    return pd.DataFrame(
        {
            "TECH": 1.4 * factor + rng.normal(0.0005, 0.012, size=n_days),
            "UTIL": 0.4 * factor + rng.normal(0.0002, 0.005, size=n_days),
            "HLTH": 0.8 * factor + rng.normal(0.0003, 0.008, size=n_days),
        },
        index=dates,
    )


def test_optimize_portfolio_constraints_and_frontier():
    returns_df = _make_synthetic_multi_asset_returns(n_days=260, seed=7)
    opt = optimize_portfolio(returns_df, rf_rate=0.04, use_ledoit_wolf=False)

    assert opt["use_ledoit_wolf"] is False
    assert len(opt["efficient_frontier"]) == 30

    for key in ("max_sharpe", "min_volatility"):
        weights = opt[key]["weights"]
        assert set(weights.keys()) == {"TECH", "UTIL", "HLTH"}
        vals = np.array(list(weights.values()))
        assert np.all(vals >= -1e-9)
        assert np.all(vals <= 1.0 + 1e-9)
        assert pytest.approx(float(vals.sum()), abs=1e-6) == 1.0

    for pt in opt["efficient_frontier"]:
        fw = np.array(list(pt["weights"].values()))
        assert np.all(fw >= -1e-9)
        assert pytest.approx(float(fw.sum()), abs=1e-6) == 1.0

    assert opt["min_volatility"]["volatility"] <= opt["max_sharpe"]["volatility"] + 1e-7
    assert opt["max_sharpe"]["sharpe"] >= opt["min_volatility"]["sharpe"] - 1e-7


def test_ledoit_wolf_shrinkage_and_oos_comparison():
    returns_df = _make_synthetic_multi_asset_returns(n_days=240, seed=99)
    opt_sample = optimize_portfolio(returns_df, use_ledoit_wolf=False)
    opt_lw = optimize_portfolio(returns_df, use_ledoit_wolf=True)

    assert opt_lw["use_ledoit_wolf"] is True
    assert not np.allclose(
        opt_sample["covariance_matrix"].to_numpy(),
        opt_lw["covariance_matrix"].to_numpy(),
    )

    lw_weights = np.array(list(opt_lw["max_sharpe"]["weights"].values()))
    assert np.all(lw_weights >= -1e-9)
    assert pytest.approx(float(lw_weights.sum()), abs=1e-6) == 1.0

    oos = compare_covariance_oos_volatility(returns_df, split_ratio=0.7)
    assert oos["train_days"] == 168
    assert oos["test_days"] == 72
    assert oos["sample_oos_vol"] > 0.0
    assert oos["ledoit_wolf_oos_vol"] > 0.0
    assert pytest.approx(oos["oos_vol_diff"], abs=1e-10) == (
        oos["ledoit_wolf_oos_vol"] - oos["sample_oos_vol"]
    )


def test_monte_carlo_gbm_reproducibility_and_cvar_ordering():
    returns_df = _make_synthetic_multi_asset_returns(n_days=200, seed=11)
    weights = {"TECH": 0.4, "UTIL": 0.3, "HLTH": 0.3}

    mc_a = run_monte_carlo_gbm(returns_df, weights, n_paths=1000, n_days=252, seed=42)
    mc_b = run_monte_carlo_gbm(returns_df, weights, n_paths=1000, n_days=252, seed=42)
    mc_c = run_monte_carlo_gbm(returns_df, weights, n_paths=1000, n_days=252, seed=99)

    assert len(mc_a["days"]) == 252
    assert len(mc_a["terminal_returns"]) == 1000
    assert len(mc_a["percentile_paths"]["p5"]) == 252
    assert len(mc_a["percentile_paths"]["p50"]) == 252
    assert len(mc_a["percentile_paths"]["p95"]) == 252

    assert np.allclose(mc_a["terminal_returns"], mc_b["terminal_returns"])
    assert mc_a["var_95"] == mc_b["var_95"]
    assert mc_a["cvar_95"] == mc_b["cvar_95"]
    assert not np.allclose(mc_a["terminal_returns"], mc_c["terminal_returns"])

    assert np.all(mc_a["percentile_paths"]["p5"] <= mc_a["percentile_paths"]["p50"] + 1e-12)
    assert np.all(mc_a["percentile_paths"]["p50"] <= mc_a["percentile_paths"]["p95"] + 1e-12)
    assert mc_a["cvar_95"] <= mc_a["var_95"]


def test_monte_carlo_handles_collinear_assets():
    dates = _make_dates(60)
    base = np.linspace(-0.02, 0.02, 60)
    collinear_df = pd.DataFrame({"A": base, "B": base.copy()}, index=dates)
    mc = run_monte_carlo_gbm(collinear_df, [0.5, 0.5], n_paths=100, n_days=20, seed=5)
    assert np.all(np.isfinite(mc["terminal_returns"]))
    assert mc["cvar_95"] <= mc["var_95"]


def test_pca_decomposition_variance_sums_to_one():
    returns_df = _make_synthetic_multi_asset_returns(n_days=180, seed=21)
    pca = compute_pca_decomposition(returns_df)

    evr = pca["explained_variance_ratio"]
    assert len(evr) == 3
    assert np.all(evr >= 0.0)
    assert np.all(np.diff(evr) <= 1e-12)
    assert pytest.approx(float(np.sum(evr)), abs=1e-6) == 1.0
    assert pytest.approx(float(pca["cumulative_variance_ratio"][-1]), abs=1e-6) == 1.0

    pc1 = np.array(list(pca["top_component_loadings"].values()))
    assert pytest.approx(float(np.sum(pc1 ** 2)), abs=1e-6) == 1.0


def test_run_stress_tests_covered_and_uncovered_windows():
    # Covered case: 2020-01-02 through 2023-01-02
    dates = pd.date_range("2020-01-02", "2023-01-02", freq="B")
    ret_df = pd.DataFrame(
        {
            "RISKY": np.full(len(dates), 0.0005),
            "SAFE": np.full(len(dates), 0.0002),
        },
        index=dates,
    )
    covid_mask = (dates >= "2020-02-19") & (dates <= "2020-03-23")
    ret_df.loc[covid_mask, "RISKY"] = -0.02
    ret_df.loc[covid_mask, "SAFE"] = 0.0

    rate_mask = (dates >= "2022-01-03") & (dates <= "2022-10-12")
    ret_df.loc[rate_mask, "RISKY"] = -0.003
    ret_df.loc[rate_mask, "SAFE"] = -0.0005

    stress = run_stress_tests(
        ret_df,
        current_weights={"RISKY": 1.0, "SAFE": 0.0},
        max_sharpe_weights={"RISKY": 0.0, "SAFE": 1.0},
    )
    assert len(stress) == 2

    covid = stress[0]
    assert covid["scenario"] == "2020 COVID Crash"
    expected_covid_ret = float((1.0 - 0.02) ** covid["trading_days"] - 1.0)
    assert pytest.approx(covid["current_total_return"], rel=1e-6) == expected_covid_ret
    assert pytest.approx(covid["current_max_drawdown"], rel=1e-6) == expected_covid_ret
    assert pytest.approx(covid["max_sharpe_total_return"], abs=1e-12) == 0.0
    assert pytest.approx(covid["max_sharpe_max_drawdown"], abs=1e-12) == 0.0

    rate_hike = stress[1]
    assert rate_hike["scenario"] == "2022 Rate-Hike Drawdown"
    assert rate_hike["current_max_drawdown"] < rate_hike["max_sharpe_max_drawdown"]

    # Uncovered recent window should return empty list
    recent_df = _make_synthetic_multi_asset_returns(n_days=60, seed=3)
    assert run_stress_tests(recent_df, [0.5, 0.3, 0.2], [0.2, 0.5, 0.3]) == []


def test_compute_returns_normalizes_timestamps_and_filters_non_positive_prices():
    base = pd.date_range("2026-01-01", periods=5, freq="B")
    idx_with_times = base.tz_localize("US/Eastern") + pd.Timedelta(hours=16)
    prices = pd.DataFrame(
        {
            "A": [100.0, 0.0, 110.0, -5.0, 121.0],
            "B": [200.0, 205.0, 210.0, 215.0, 220.5],
        },
        index=idx_with_times,
    )
    ret = compute_returns(prices)
    assert ret.index.tz is None
    assert (ret.index == ret.index.normalize()).all()
    assert len(ret) == 2
    assert np.isfinite(ret.to_numpy()).all()
    assert pytest.approx(ret["A"].iloc[0], rel=1e-6) == 0.10
    assert pytest.approx(ret["A"].iloc[1], rel=1e-6) == 0.10


def test_wipeout_cagr_returns_minus_one():
    dates = _make_dates(4)
    rets = pd.DataFrame({"ASSET": [0.10, -0.20, -1.0, 0.50]}, index=dates)
    metrics = compute_portfolio_metrics(rets, weights=[1.0])
    assert metrics["annualized_return"] == pytest.approx(-1.0)
    assert metrics["cumulative_returns"].iloc[-1] == pytest.approx(-1.0)
    assert np.isfinite(metrics["max_drawdown"])


def test_benchmark_holiday_compounding_preserves_native_moves():
    # 5 business days: portfolio (e.g. India) is closed on day 2; benchmark (SPY) rallies +10% on day 2
    all_dates = pd.date_range("2026-01-05", periods=5, freq="B")
    port_dates = all_dates[[0, 1, 3, 4]]
    port_rets = pd.DataFrame({"INFY.NS": [0.01, 0.01, 0.01, 0.01]}, index=port_dates)
    bench_rets = pd.Series([0.0, 0.0, 0.10, 0.0, 0.0], index=all_dates)

    metrics = compute_portfolio_metrics(port_rets, weights=[1.0], benchmark_returns=bench_rets)
    bench_cum = metrics["benchmark_cumulative_returns"]
    assert list(bench_cum.index) == list(port_dates)
    # Day 3 onward must include the +10% holiday move from day 2!
    assert bench_cum.loc[all_dates[3]] == pytest.approx(0.10, rel=1e-9)
    assert bench_cum.loc[all_dates[4]] == pytest.approx(0.10, rel=1e-9)


def test_sharpe_consistency_across_metrics_optimizer_and_tearsheet():
    from report_generator import generate_tearsheet_markdown

    returns_df = _make_synthetic_multi_asset_returns(n_days=180, seed=42)
    opt = optimize_portfolio(returns_df, risk_free_rate=0.04, use_ledoit_wolf=False)
    max_w = opt["max_sharpe"]["weights"]
    metrics = compute_portfolio_metrics(returns_df, max_w, risk_free_rate=0.04)

    assert metrics["sharpe_ratio"] == pytest.approx(opt["max_sharpe"]["sharpe"], rel=1e-9)
    assert metrics["arithmetic_annualized_return"] == pytest.approx(opt["max_sharpe"]["return"], rel=1e-9)
    assert metrics["annualized_return"] == pytest.approx(opt["max_sharpe"]["cagr"], rel=1e-9)
    assert metrics["annualized_vol"] == pytest.approx(opt["max_sharpe"]["volatility"], rel=1e-9)

    md = generate_tearsheet_markdown(
        portfolio_metrics=metrics,
        tickers=list(returns_df.columns),
        weights=max_w,
        risk_free_rate=0.04,
        optimization_results=opt,
    )
    sharpe_str = f"{metrics['sharpe_ratio']:.2f}"
    cagr_str = f"{metrics['annualized_return'] * 100:+.2f}%"
    arith_str = f"{metrics['arithmetic_annualized_return'] * 100:+.2f}%"
    assert f"| Current Portfolio | {arith_str} | {cagr_str} |" in md
    assert f"| Max Sharpe | {arith_str} | {cagr_str} |" in md
    assert sharpe_str in md
