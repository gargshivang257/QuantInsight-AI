import numpy as np
import pandas as pd
import pytest

from backtest_engine import DEFAULT_INITIAL_CAPITAL, run_strategy_backtest


def _make_dates(n: int, tz: str | None = None) -> pd.DatetimeIndex:
    return pd.date_range("2026-01-01", periods=n, freq="B", tz=tz)


def test_zero_lookahead_bias_on_known_price_jump():
    # Days 0..4: flat at 100.0; Day 5: jumps to 120.0 (+20%); Days 6..7: rises to 132.0 (+10% on day 6)
    dates = _make_dates(8)
    prices = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 132.0, 132.0], index=dates)

    res = run_strategy_backtest(
        prices,
        strategy="SMA Crossover",
        fast_window=2,
        slow_window=4,
        transaction_cost_bps=0.0,
    )

    # On day 5, fast SMA (110) > slow SMA (105), so signal flips to 1.0 at close of day 5.
    assert res["signal"].iloc[4] == 0.0
    assert res["signal"].iloc[5] == 1.0

    # Strict anti-lookahead: position on day 5 must still be 0.0 (shifted by 1 day).
    assert res["position"].iloc[5] == 0.0
    assert res["position"].iloc[6] == 1.0

    # Strategy must NOT capture day 5's +20% jump, while Buy & Hold DOES.
    assert res["strategy_equity"].iloc[5] == pytest.approx(DEFAULT_INITIAL_CAPITAL, rel=1e-9)
    assert res["buy_hold_equity"].iloc[5] == pytest.approx(12_000.0, rel=1e-9)

    # On day 6, strategy captures the +10% move from 120 -> 132.
    assert res["strategy_equity"].iloc[6] == pytest.approx(11_000.0, rel=1e-9)


def test_transaction_costs_reduce_net_return():
    dates = _make_dates(40)
    # Sine wave guarantees multiple crossovers and trades
    t = np.linspace(0, 4 * np.pi, len(dates))
    prices = pd.Series(100.0 + 10.0 * np.sin(t), index=dates)

    res_free = run_strategy_backtest(
        prices,
        strategy="SMA Crossover",
        fast_window=3,
        slow_window=8,
        transaction_cost_bps=0.0,
    )
    res_cost = run_strategy_backtest(
        prices,
        strategy="SMA Crossover",
        fast_window=3,
        slow_window=8,
        transaction_cost_bps=25.0,
    )

    assert res_free["strategy_metrics"]["num_trades"] >= 2
    assert res_cost["strategy_equity"].iloc[-1] < res_free["strategy_equity"].iloc[-1]
    assert (
        res_cost["strategy_metrics"]["total_return_pct"]
        < res_free["strategy_metrics"]["total_return_pct"]
    )


def test_sma_crossover_produces_valid_metrics_and_trade_log():
    dates = _make_dates(90)
    t = np.linspace(0, 3 * np.pi, len(dates))
    close_vals = 100.0 + 0.3 * np.arange(len(dates)) + 8.0 * np.sin(t)
    ohlcv = pd.DataFrame(
        {
            "Open": close_vals - 0.5,
            "High": close_vals + 1.0,
            "Low": close_vals - 1.0,
            "Close": close_vals,
            "Volume": 1_000_000,
        },
        index=_make_dates(90, tz="US/Eastern"),
    )

    res = run_strategy_backtest(
        ohlcv,
        strategy="SMA Crossover",
        fast_window=5,
        slow_window=15,
        transaction_cost_bps=10.0,
    )

    assert res["strategy"] == "SMA Crossover"
    assert res["warning"] is None
    assert len(res["strategy_equity"]) == 90
    assert res["strategy_equity"].iloc[0] == pytest.approx(DEFAULT_INITIAL_CAPITAL)
    assert res["buy_hold_equity"].iloc[0] == pytest.approx(DEFAULT_INITIAL_CAPITAL)

    sm = res["strategy_metrics"]
    bm = res["buy_hold_metrics"]
    for key in (
        "total_return_pct",
        "cagr_pct",
        "annualized_vol_pct",
        "sharpe_ratio",
        "max_drawdown_pct",
        "num_trades",
        "win_rate_pct",
    ):
        assert key in sm
        assert key in bm
        assert np.isfinite(sm[key])
        assert np.isfinite(bm[key])

    assert sm["max_drawdown_pct"] <= 0.0
    assert sm["num_trades"] >= 1
    assert 0.0 <= sm["win_rate_pct"] <= 100.0

    log = res["trade_log"]
    assert list(log.columns) == ["Entry Date", "Exit Date", "Entry Price", "Exit Price", "Return %"]
    assert len(log) == sm["num_trades"]
    assert (log["Exit Date"] >= log["Entry Date"]).all()


def test_rsi_mean_reversion_produces_valid_metrics_and_trade_log():
    dates = _make_dates(80)
    # Sharp oscillations to trigger both oversold (<=30) and overbought (>=70)
    t = np.linspace(0, 6 * np.pi, len(dates))
    prices = pd.Series(100.0 + 15.0 * np.sin(t), index=dates)

    res = run_strategy_backtest(
        prices,
        strategy="RSI Mean Reversion",
        rsi_period=6,
        oversold=30.0,
        overbought=70.0,
        transaction_cost_bps=10.0,
    )

    assert res["strategy"] == "RSI Mean Reversion"
    assert len(res["strategy_equity"]) == 80
    assert res["strategy_equity"].iloc[0] == pytest.approx(DEFAULT_INITIAL_CAPITAL)
    assert res["strategy_metrics"]["num_trades"] >= 1
    assert not res["trade_log"].empty
    assert res["strategy_metrics"]["max_drawdown_pct"] <= 0.0


def test_invalid_parameters_raise_value_error():
    dates = _make_dates(30)
    prices = pd.Series(np.linspace(100.0, 120.0, 30), index=dates)

    with pytest.raises(ValueError, match="fast_window"):
        run_strategy_backtest(prices, strategy="SMA Crossover", fast_window=20, slow_window=20)

    with pytest.raises(ValueError, match="fast_window"):
        run_strategy_backtest(prices, strategy="SMA Crossover", fast_window=30, slow_window=10)

    with pytest.raises(ValueError, match="thresholds"):
        run_strategy_backtest(prices, strategy="RSI Mean Reversion", oversold=70.0, overbought=30.0)

    with pytest.raises(ValueError, match="transaction_cost_bps"):
        run_strategy_backtest(prices, transaction_cost_bps=-5.0)

    with pytest.raises(ValueError, match="Unsupported strategy"):
        run_strategy_backtest(prices, strategy="MACD")


def test_short_history_handled_gracefully():
    dates = _make_dates(10)
    prices = pd.Series(np.linspace(100.0, 110.0, 10), index=dates)

    res = run_strategy_backtest(
        prices,
        strategy="SMA Crossover",
        fast_window=20,
        slow_window=50,
    )
    assert res["warning"] is not None
    assert res["strategy_metrics"]["num_trades"] == 0
    assert res["strategy_equity"].iloc[-1] == pytest.approx(DEFAULT_INITIAL_CAPITAL)

    # Single-bar edge case
    one_bar = pd.Series([100.0], index=_make_dates(1))
    res_one = run_strategy_backtest(one_bar, strategy="SMA Crossover", fast_window=5, slow_window=10)
    assert res_one["warning"] is not None
    assert res_one["trade_log"].empty


def test_non_midnight_timestamp_alignment_and_zero_overlap_warning():
    # Prices at 16:00 US/Eastern; stress series at 15:30+05:30 with a duplicate timestamp
    base_dates = pd.date_range("2026-01-01", periods=16, freq="B")
    price_idx = base_dates.tz_localize("US/Eastern") + pd.Timedelta(hours=16)
    close_vals = [100.0 + i for i in range(10)] + [109.0, 95.0, 85.0, 75.0, 70.0, 68.0]
    prices = pd.Series(close_vals, index=price_idx)

    stress_idx = base_dates.tz_localize("Asia/Kolkata") + pd.Timedelta(hours=15, minutes=30)
    stress_vals = [0.1] * 10 + [0.9] * 6
    # Add an earlier same-day duplicate on day 10 (0.1) followed by 0.9 -> keep="last"
    dup_ts = base_dates[10].tz_localize("Asia/Kolkata") + pd.Timedelta(hours=10)
    stress_prob = pd.Series(
        [*stress_vals[:10], 0.1, *stress_vals[10:]],
        index=pd.DatetimeIndex([*stress_idx[:10], dup_ts, *stress_idx[10:]]),
    )

    res = run_strategy_backtest(
        prices,
        strategy="SMA Crossover",
        fast_window=2,
        slow_window=4,
        transaction_cost_bps=0.0,
        regime_stress_prob=stress_prob,
        stress_threshold=0.6,
    )
    assert res["warning"] is None
    assert res["position"].iloc[10] == 1.0
    assert (res["position"].iloc[11:] == 0.0).all()

    # Completely non-overlapping dates must emit a warning
    disjoint_stress = pd.Series(
        [0.9] * 5,
        index=pd.date_range("2020-01-01", periods=5, freq="B"),
    )
    with pytest.warns(UserWarning, match="zero overlapping non-null dates"):
        res_disjoint = run_strategy_backtest(
            prices,
            strategy="SMA Crossover",
            fast_window=2,
            slow_window=4,
            regime_stress_prob=disjoint_stress,
            stress_threshold=0.6,
        )
    assert res_disjoint["warning"] is not None
    assert "zero overlapping" in res_disjoint["warning"]


def test_wipeout_cagr_and_non_positive_price_filtering():
    from backtest_engine import _compute_metrics

    # Non-positive prices are filtered before pct_change so returns stay finite
    dates = _make_dates(8)
    prices = pd.Series([100.0, 0.0, -10.0, 105.0, 110.0, 115.0, 120.0, 125.0], index=dates)
    res = run_strategy_backtest(prices, strategy="SMA Crossover", fast_window=2, slow_window=3)
    assert len(res["strategy_equity"]) == 6
    assert np.isfinite(res["strategy_equity"].to_numpy()).all()
    assert np.isfinite(res["buy_hold_equity"].to_numpy()).all()

    # 100% wipeout returns -100.0% CAGR (-1.0)
    wipe_idx = _make_dates(4)
    wipe_rets = pd.Series([0.0, 0.1, -0.5, -1.0], index=wipe_idx)
    wipe_eq = pd.Series([10_000.0, 11_000.0, 5_500.0, 0.0], index=wipe_idx)
    m = _compute_metrics(wipe_eq, wipe_rets, num_trades=1, win_rate_pct=0.0, initial_capital=10_000.0, rf_rate=0.04)
    assert m["cagr_pct"] == pytest.approx(-100.0)
    assert m["total_return_pct"] == pytest.approx(-100.0)
