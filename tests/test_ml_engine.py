from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest_engine import run_backtest, run_strategy_backtest
from ml_engine import (
    ORDERED_REGIME_LABELS,
    build_regime_features,
    compute_ewma_volatility,
    fit_hmm_regimes,
    forecast_volatility_mlp,
)


def _make_regime_switching_prices(seed: int = 42, tz: str | None = None) -> pd.Series:
    """Create deterministic multi-regime synthetic prices (Low-Vol, Normal, High-Vol Stress)."""
    rng = np.random.default_rng(seed)
    rets = np.concatenate(
        [
            rng.normal(0.0006, 0.005, 180),
            rng.normal(0.0003, 0.013, 180),
            rng.normal(-0.0035, 0.032, 140),
            rng.normal(0.0006, 0.005, 180),
        ]
    )
    dates = pd.date_range("2022-01-03", periods=len(rets), freq="B", tz=tz)
    return pd.Series(100.0 * np.cumprod(1.0 + rets), index=dates, name="Close")


def test_feature_engineering_drops_nans_and_builds_causal_features():
    prices = _make_regime_switching_prices(seed=7, tz="US/Eastern")
    features = build_regime_features(prices, vol_window=10)

    assert list(features.columns) == ["close", "log_return", "realized_vol"]
    assert features.index.tz is None
    assert not features.isna().any().any()
    # First log_return drops row 0; 10-day rolling std requires 10 returns -> len(prices) - 10
    assert len(features) == len(prices) - 10
    assert (features["realized_vol"] >= 0.0).all()

    with pytest.raises(ValueError, match="vol_window"):
        build_regime_features(prices, vol_window=1)


def test_canonical_regime_ordering_by_volatility():
    prices = _make_regime_switching_prices(seed=42)
    res = fit_hmm_regimes(prices, vol_window=10, seed=42)

    regimes = res["regimes"]
    stats = res["regime_stats"]
    tmat = res["transition_matrix"]
    val = res["validation_metrics"]

    assert list(stats["regime_label"]) == ORDERED_REGIME_LABELS
    assert list(stats["regime_id"]) == [0, 1, 2]
    assert list(tmat.index) == ORDERED_REGIME_LABELS
    assert list(tmat.columns) == ORDERED_REGIME_LABELS
    assert np.allclose(tmat.sum(axis=1).to_numpy(), 1.0, atol=1e-6)

    # Both fitted HMM emission volatilities and empirical realized regime vols are ordered ascending
    model_vols = stats["model_annualized_vol"].to_numpy()
    emp_vols = stats["annualized_vol"].to_numpy()
    assert model_vols[0] <= model_vols[1] <= model_vols[2]
    assert emp_vols[0] <= emp_vols[1] <= emp_vols[2]

    # Warmup bars must have NaN probabilities; OOS bars satisfy probability simplex and occupancy invariants
    warmup = regimes[regimes["is_warmup"]]
    oos = regimes[~regimes["is_warmup"]]
    assert len(warmup) == val["initial_train_observations"]
    assert val["train_observations"] >= val["initial_train_observations"]
    assert len(oos) == val["oos_observations"]
    assert warmup[["p_low_vol", "p_normal", "p_stress"]].isna().all().all()
    assert (warmup["regime_id"] == -1).all()
    prob_sum = oos[["p_low_vol", "p_normal", "p_stress"]].sum(axis=1)
    assert np.allclose(prob_sum.to_numpy(), 1.0, atol=1e-6)
    assert stats["days"].sum() == val["oos_observations"]
    assert stats["occupancy_pct"].sum() == pytest.approx(100.0, abs=1e-6)
    assert np.isfinite(val["oos_log_likelihood"])
    assert val["oos_observations"] > 0
    assert 0.0 <= val["regime_persistence"] <= 1.0
    assert val["avg_regime_duration_days"] >= 1.0


def test_causality_zero_lookahead_when_future_prices_perturbed():
    prices = _make_regime_switching_prices(seed=42)
    res_orig = fit_hmm_regimes(prices, vol_window=10, seed=42)

    # Perturb all prices strictly after cutoff T (well inside out-of-sample walk-forward region)
    cutoff_pos = 350
    cutoff_date = prices.index[cutoff_pos]

    prices_perturbed = prices.copy()
    prices_perturbed.iloc[cutoff_pos + 1 :] = prices_perturbed.iloc[cutoff_pos + 1 :] * 0.25
    res_pert = fit_hmm_regimes(prices_perturbed, vol_window=10, seed=42)

    cols = ["regime_id", "p_low_vol", "p_normal", "p_stress"]
    orig_prefix = res_orig["regimes"].loc[:cutoff_date, cols]
    pert_prefix = res_pert["regimes"].loc[:cutoff_date, cols]
    pd.testing.assert_frame_equal(orig_prefix, pert_prefix, atol=1e-12, rtol=1e-12)

    # Also verify prefix truncation invariance (future observations absent altogether)
    prices_trunc = prices.iloc[: cutoff_pos + 1]
    res_trunc = fit_hmm_regimes(prices_trunc, vol_window=10, seed=42)
    trunc_prefix = res_trunc["regimes"].loc[:cutoff_date, cols]
    pd.testing.assert_frame_equal(orig_prefix, trunc_prefix, atol=1e-12, rtol=1e-12)


def test_backtest_regime_filter_preserves_shift1_and_reduces_stress_exposure():
    # Deterministic crash scenario: steady uptrend (days 0..9) followed by crash (days 10..15)
    dates = pd.date_range("2025-01-01", periods=16, freq="B")
    close_vals = [100.0 + i for i in range(10)] + [109.0, 95.0, 85.0, 75.0, 70.0, 68.0]
    prices = pd.Series(close_vals, index=dates)

    # High stress probability spikes at close of day 10 (after first drop/turbulence signal)
    stress_prob = pd.Series(0.1, index=dates)
    stress_prob.iloc[10:] = 0.90

    res_unfiltered = run_backtest(
        prices,
        strategy="SMA Crossover",
        fast_window=2,
        slow_window=4,
        transaction_cost_bps=0.0,
    )
    res_filtered = run_strategy_backtest(
        prices,
        strategy="SMA Crossover",
        fast_window=2,
        slow_window=4,
        transaction_cost_bps=0.0,
        regime_stress_prob=stress_prob,
        stress_threshold=0.6,
    )

    assert res_unfiltered["regime_filter_active"] is False
    assert res_filtered["regime_filter_active"] is True

    # Strict shift(1): stress_prob spikes on day 10 -> day 10 position stays invested,
    # and moves to cash (0.0) starting on day 11 onward!
    assert res_filtered["unfiltered_position"].iloc[10] == 1.0
    assert res_filtered["position"].iloc[10] == 1.0
    assert (res_filtered["position"].iloc[11:] == 0.0).all()

    # Filtered strategy avoids the deep crash drawdown from day 11..15
    assert abs(res_filtered["filtered_max_drawdown"]) < abs(res_filtered["unfiltered_max_drawdown"])
    assert res_filtered["drawdown_reduction_pct"] > 0.0
    assert res_filtered["strategy_equity"].iloc[-1] > res_filtered["unfiltered_equity"].iloc[-1]


def test_end_to_end_hmm_filter_reduces_drawdown_on_synthetic_regimes():
    prices = _make_regime_switching_prices(seed=42)
    hmm_res = fit_hmm_regimes(prices, vol_window=10, seed=42)
    bt = run_strategy_backtest(
        prices,
        strategy="SMA Crossover",
        fast_window=20,
        slow_window=50,
        transaction_cost_bps=10.0,
        regime_stress_prob=hmm_res["regimes"]["p_stress"],
        stress_threshold=0.6,
    )

    assert bt["regime_filter_active"] is True
    assert bt["drawdown_reduction_pct"] > 0.0
    assert abs(bt["filtered_max_drawdown"]) < abs(bt["unfiltered_max_drawdown"])


def test_ewma_volatility_causality_and_validation():
    prices = _make_regime_switching_prices(seed=42)
    ewma_orig = compute_ewma_volatility(prices, lam=0.94)

    assert ewma_orig.name == "ewma_vol"
    assert len(ewma_orig) == len(prices) - 1
    assert np.isfinite(ewma_orig).all()
    assert (ewma_orig > 0.0).all()

    # Future price perturbation after cutoff T must not affect EWMA at or before T
    cutoff_pos = 300
    cutoff_date = prices.index[cutoff_pos]
    prices_perturbed = prices.copy()
    prices_perturbed.iloc[cutoff_pos + 1 :] = prices_perturbed.iloc[cutoff_pos + 1 :] * 2.5

    ewma_pert = compute_ewma_volatility(prices_perturbed, lam=0.94)
    pd.testing.assert_series_equal(
        ewma_orig.loc[:cutoff_date],
        ewma_pert.loc[:cutoff_date],
        atol=1e-12,
        rtol=1e-12,
    )

    # Prefix truncation invariance
    ewma_trunc = compute_ewma_volatility(prices.iloc[: cutoff_pos + 1], lam=0.94)
    pd.testing.assert_series_equal(
        ewma_orig.loc[:cutoff_date],
        ewma_trunc.loc[:cutoff_date],
        atol=1e-12,
        rtol=1e-12,
    )

    with pytest.raises(ValueError, match="lam"):
        compute_ewma_volatility(prices, lam=1.0)
    with pytest.raises(ValueError, match="lam"):
        compute_ewma_volatility(prices, lam=0.0)


def test_forecast_volatility_mlp_schema_and_finite_positive_outputs():
    prices = _make_regime_switching_prices(seed=42)
    res = forecast_volatility_mlp(prices, horizon=5, train_fraction=0.75, ewma_lambda=0.94, seed=42)

    expected_keys = {
        "predictions",
        "metrics",
        "metrics_table",
        "mlp_vs_ewma_rmse_delta",
        "latest_forecast",
        "train_observations",
        "test_observations",
        "horizon_days",
        "ewma_lambda",
        "mlp_only_pipeline",
        "hmm_mlp_pipeline",
    }
    assert expected_keys.issubset(res.keys())

    preds = res["predictions"]
    assert list(preds.columns) == ["realized_vol", "ewma_pred", "mlp_only_pred", "hmm_mlp_pred"]
    assert len(preds) == res["test_observations"]
    assert res["train_observations"] > res["test_observations"] > 0
    assert np.isfinite(preds.to_numpy()).all()
    assert (preds.to_numpy() > 0.0).all()

    for model_key in ("ewma", "mlp_only", "hmm_mlp"):
        assert model_key in res["metrics"]
        assert np.isfinite(res["metrics"][model_key]["rmse"])
        assert np.isfinite(res["metrics"][model_key]["mae"])
        assert res["metrics"][model_key]["rmse"] >= 0.0
        assert res["metrics"][model_key]["mae"] >= 0.0

    assert list(res["metrics_table"].columns) == ["model", "rmse", "mae"]
    assert len(res["metrics_table"]) == 3
    assert res["mlp_vs_ewma_rmse_delta"] == pytest.approx(
        res["metrics"]["hmm_mlp"]["rmse"] - res["metrics"]["ewma"]["rmse"],
        abs=1e-12,
    )

    latest = res["latest_forecast"]
    assert latest["date"] == prices.index[-1]
    for key in ("ewma", "mlp_only", "hmm_mlp"):
        assert np.isfinite(latest[key])
        assert latest[key] > 0.0


def test_forecast_volatility_mlp_chronological_split_and_zero_scaler_leakage():
    prices = _make_regime_switching_prices(seed=42)
    res_orig = forecast_volatility_mlp(prices, horizon=5, train_fraction=0.75, seed=42)

    # Perturb prices strictly inside the final 20% test tail (far after training + purge boundary)
    test_start_date = res_orig["predictions"].index[0]
    tail_cutoff = int(len(prices) * 0.85)
    assert prices.index[tail_cutoff] > test_start_date

    prices_tail_shock = prices.copy()
    prices_tail_shock.iloc[tail_cutoff:] = prices_tail_shock.iloc[tail_cutoff:] * 3.0
    res_shock = forecast_volatility_mlp(prices_tail_shock, horizon=5, train_fraction=0.75, seed=42)

    # StandardScaler parameters and MLP weights fit strictly on train must be invariant to test tail shocks
    orig_scaler = res_orig["hmm_mlp_pipeline"].named_steps["scaler"]
    shock_scaler = res_shock["hmm_mlp_pipeline"].named_steps["scaler"]
    assert np.allclose(orig_scaler.mean_, shock_scaler.mean_, atol=1e-12, rtol=1e-12)
    assert np.allclose(orig_scaler.scale_, shock_scaler.scale_, atol=1e-12, rtol=1e-12)

    # Test predictions prior to tail_cutoff must remain identical as well
    pre_shock_date = prices.index[tail_cutoff - 10]
    pd.testing.assert_frame_equal(
        res_orig["predictions"].loc[:pre_shock_date],
        res_shock["predictions"].loc[:pre_shock_date],
        atol=1e-12,
        rtol=1e-12,
    )

    # Short series must raise ValueError cleanly
    with pytest.raises(ValueError, match="observations"):
        forecast_volatility_mlp(prices.iloc[:40])


def test_hmm_warmup_excluded_from_backtest_and_oos_metrics():
    prices = _make_regime_switching_prices(seed=42)
    res = fit_hmm_regimes(prices, vol_window=10, seed=42)
    regimes = res["regimes"]
    init_train = res["validation_metrics"]["initial_train_observations"]

    assert regimes["is_warmup"].iloc[:init_train].all()
    assert (~regimes["is_warmup"].iloc[init_train:]).all()
    assert regimes["p_stress"].iloc[:init_train].isna().all()
    assert regimes["p_stress"].iloc[init_train:].notna().all()

    # Even if an aggressive SMA strategy trades during warmup, NaN p_stress prevents in-sample filtering
    bt = run_strategy_backtest(
        prices.loc[regimes.index],
        strategy="SMA Crossover",
        fast_window=3,
        slow_window=8,
        regime_stress_prob=regimes["p_stress"],
        stress_threshold=0.0,  # Any non-NaN stress > 0 would exit to cash
    )
    warmup_dates = regimes.index[:init_train]
    pd.testing.assert_series_equal(
        bt["position"].loc[warmup_dates],
        bt["unfiltered_position"].loc[warmup_dates],
    )


def test_forecast_volatility_mlp_purge_gap_and_short_series_guard():
    prices = _make_regime_switching_prices(seed=42)

    # Large horizon on moderately short history violates n_sup >= 25 + horizon + 5
    with pytest.raises(ValueError, match="supervised observations"):
        forecast_volatility_mlp(prices.iloc[:150], horizon=40, train_fraction=0.75, seed=42)

    # Boundary-valid run with large horizon preserves exact purge gap and >=5 test samples
    res = forecast_volatility_mlp(prices.iloc[:240], horizon=20, train_fraction=0.5, seed=42)
    assert res["train_observations"] >= 25
    assert res["test_observations"] >= 5
    assert len(res["predictions"]) == res["test_observations"]

    # Verify purge gap between last training date and first test date is at least `horizon` bars
    hmm_res = fit_hmm_regimes(prices.iloc[:240], vol_window=10, seed=42)
    oos_dates = hmm_res["regimes"].index[~hmm_res["regimes"]["is_warmup"]]
    first_test_date = res["predictions"].index[0]
    first_test_pos = oos_dates.get_loc(first_test_date)
    # At least 25 training samples + 20-day purge gap before first test date
    assert first_test_pos >= 25 + 20


def test_hmm_respects_caller_train_fraction_and_short_circuits_constant_series():
    import warnings

    prices = _make_regime_switching_prices(seed=42).iloc[:210]  # 200 feature obs with vol_window=10
    res = fit_hmm_regimes(prices, vol_window=10, train_fraction=0.5, refit_step=40, seed=42)
    vm = res["validation_metrics"]
    assert vm["initial_train_observations"] == 100
    assert vm["train_observations"] > vm["initial_train_observations"]
    assert vm["oos_observations"] == 100

    # Constant series must short-circuit without ConvergenceWarning
    const_dates = pd.date_range("2025-01-01", periods=80, freq="B")
    const_prices = pd.Series(100.0, index=const_dates, name="Close")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        const_res = fit_hmm_regimes(const_prices, vol_window=10, seed=42)

    conv_warnings = [w for w in caught if "ConvergenceWarning" in w.category.__name__]
    assert conv_warnings == []
    assert const_res["warning"] is not None
    assert const_res["current_regime"]["regime_label"] == "Low-Vol"
    assert const_res["current_regime"]["p_low_vol"] == 1.0
