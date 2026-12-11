from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest_engine import run_backtest, run_strategy_backtest
from ml_engine import (
    ORDERED_REGIME_LABELS,
    build_regime_features,
    fit_hmm_regimes,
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

    # Causal probability simplex and occupancy invariants
    prob_sum = regimes[["p_low_vol", "p_normal", "p_stress"]].sum(axis=1)
    assert np.allclose(prob_sum.to_numpy(), 1.0, atol=1e-6)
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
