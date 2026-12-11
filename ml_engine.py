from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp

# Prevent joblib/loky from spawning wmic subprocess warnings on Windows during KMeans init.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from hmmlearn import _hmmc
from hmmlearn.hmm import GaussianHMM

TRADING_DAYS_PER_YEAR = 252
MIN_HMM_OBSERVATIONS = 30
DEFAULT_VOL_WINDOW = 10
DEFAULT_TRAIN_FRACTION = 0.6
DEFAULT_INITIAL_TRAIN_OBS = 90
DEFAULT_REFIT_STEP = 42

CANONICAL_LABELS: dict[int, str] = {
    0: "Low-Vol",
    1: "Normal",
    2: "High-Vol Stress",
}
ORDERED_REGIME_LABELS: list[str] = [
    CANONICAL_LABELS[0],
    CANONICAL_LABELS[1],
    CANONICAL_LABELS[2],
]
REGIME_COLORS: dict[str, str] = {
    "Low-Vol": "#00ff88",
    "Normal": "#00d4ff",
    "High-Vol Stress": "#ff4b4b",
}


def _extract_close_series(prices: pd.Series | pd.DataFrame) -> pd.Series:
    """Extract a clean, sorted, tz-naive positive Close price Series."""
    if isinstance(prices, pd.DataFrame):
        if prices.empty:
            return pd.Series(dtype=float)
        if isinstance(prices.columns, pd.MultiIndex):
            if "Close" in prices.columns.get_level_values(0):
                close_obj = prices["Close"]
                close = close_obj.iloc[:, 0] if isinstance(close_obj, pd.DataFrame) else close_obj
            else:
                raise ValueError("MultiIndex DataFrame must contain a 'Close' level.")
        elif "Close" in prices.columns:
            close = prices["Close"]
        elif prices.shape[1] == 1:
            close = prices.iloc[:, 0]
        else:
            raise ValueError("DataFrame must contain a 'Close' column.")
    elif isinstance(prices, pd.Series):
        close = prices
    else:
        raise TypeError("prices must be a pandas Series or DataFrame.")

    out = pd.to_numeric(close, errors="coerce").dropna().astype(float).copy()
    out = out[out > 0.0]
    if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    return out.sort_index()


def build_regime_features(
    prices: pd.Series | pd.DataFrame,
    vol_window: int = DEFAULT_VOL_WINDOW,
) -> pd.DataFrame:
    """Build causal daily log returns and rolling realized volatility from prices.

    Args:
        prices: Close price Series or OHLCV DataFrame.
        vol_window: Rolling window (trading days) for realized volatility (>= 2).

    Returns:
        DataFrame with columns ``['close', 'log_return', 'realized_vol']`` and NaNs dropped.
    """
    if vol_window < 2:
        raise ValueError("vol_window must be >= 2.")

    close = _extract_close_series(prices)
    if close.empty:
        return pd.DataFrame(columns=["close", "log_return", "realized_vol"])

    log_return = np.log(close / close.shift(1))
    realized_vol = log_return.rolling(window=vol_window, min_periods=vol_window).std(ddof=1)

    features = pd.DataFrame(
        {
            "close": close,
            "log_return": log_return,
            "realized_vol": realized_vol,
        },
        index=close.index,
    ).dropna()
    return features


def _fit_gaussian_hmm(x_train: np.ndarray, seed: int) -> GaussianHMM:
    """Fit a 3-state full-covariance GaussianHMM with numerical stability guards."""
    last_err: Exception | None = None
    for cov_type, min_covar in (
        ("full", 1e-3),
        ("full", 1e-2),
        ("full", 1e-1),
        ("diag", 1e-2),
    ):
        model = GaussianHMM(
            n_components=3,
            covariance_type=cov_type,
            n_iter=200,
            random_state=seed,
            min_covar=min_covar,
        )
        try:
            model.fit(x_train)
            return model
        except (ValueError, np.linalg.LinAlgError) as exc:
            last_err = exc
            continue
    raise ValueError(f"Failed to fit 3-state GaussianHMM: {last_err}") from last_err


def _state_annualized_vols(model: GaussianHMM) -> np.ndarray:
    """Extract per-state annualized return volatility from fitted HMM parameters."""
    if model.covariance_type == "full":
        ret_var = np.diagonal(model.covars_, axis1=1, axis2=2)[:, 0]
    elif model.covariance_type == "diag":
        ret_var = model.covars_[:, 0]
    elif model.covariance_type == "tied":
        ret_var = np.full(model.n_components, float(model.covars_[0, 0]))
    else:
        ret_var = np.asarray(model.covars_, dtype=float).ravel()

    # Features are scaled by 100.0 (percentage units); convert back to decimal annualized vol.
    ret_std_pct = np.sqrt(np.maximum(ret_var, 0.0))
    return (ret_std_pct / 100.0) * np.sqrt(TRADING_DAYS_PER_YEAR)


def _canonical_state_order(model: GaussianHMM) -> np.ndarray:
    """Return raw HMM state indices sorted ascending by annualized volatility."""
    ret_vols = _state_annualized_vols(model)
    rvol_means = np.maximum(model.means_[:, 1], 0.0) / 100.0 * np.sqrt(TRADING_DAYS_PER_YEAR)
    keys = [(float(ret_vols[i]), float(rvol_means[i]), i) for i in range(model.n_components)]
    keys.sort()
    return np.array([item[2] for item in keys], dtype=int)


def _causal_forward_filter(
    model: GaussianHMM,
    x_seq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run causal log-space forward filtering: P(S_t | X_{0:t}) and step log-likelihoods.

    Uses only observations up to index t for row t (zero look-ahead bias).
    """
    log_frameprob = model._compute_log_likelihood(x_seq)
    _, fwd_log = _hmmc.forward_log(model.startprob_, model.transmat_, log_frameprob)
    log_norm = logsumexp(fwd_log, axis=1, keepdims=True)
    probs = np.exp(fwd_log - log_norm)
    row_sums = probs.sum(axis=1, keepdims=True)
    probs = np.divide(probs, row_sums, out=np.full_like(probs, 1.0 / 3.0), where=row_sums > 0)
    step_ll = np.diff(log_norm[:, 0], prepend=0.0)
    return probs, step_ll


def _compute_avg_regime_duration(regime_ids: np.ndarray) -> float:
    """Compute average consecutive run length (in trading days) across regime segments."""
    if len(regime_ids) == 0:
        return 0.0
    changes = np.where(regime_ids[1:] != regime_ids[:-1])[0] + 1
    run_starts = np.concatenate(([0], changes))
    run_ends = np.concatenate((changes, [len(regime_ids)]))
    return float(np.mean(run_ends - run_starts))


def fit_hmm_regimes(
    prices: pd.Series | pd.DataFrame,
    vol_window: int = DEFAULT_VOL_WINDOW,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    refit_step: int | None = DEFAULT_REFIT_STEP,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a causal 3-state Gaussian HMM using expanding walk-forward + forward filtering.

    State probabilities at time ``t`` never depend on observations at ``> t``.
    Raw HMM states are canonically mapped by ascending annualized volatility into:
    ``0: Low-Vol``, ``1: Normal``, and ``2: High-Vol Stress``.

    Args:
        prices: Close price Series or OHLCV DataFrame.
        vol_window: Rolling realized volatility window in trading days.
        train_fraction: Initial in-sample fraction used when series is short or ``refit_step`` is None.
        refit_step: Expanding walk-forward refit cadence in trading days; ``None`` disables refitting
            after the initial split.
        seed: Random seed for reproducible HMM initialization.

    Returns:
        Dict with ``regimes`` DataFrame, ``transition_matrix`` DataFrame, ``regime_stats`` DataFrame,
        ``validation_metrics`` dict, ``current_regime`` dict, ``vol_window``, and ``warning``.
    """
    if not 0.2 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.2 and 0.9.")
    if refit_step is not None and refit_step < 1:
        raise ValueError("refit_step must be >= 1 or None.")

    features = build_regime_features(prices, vol_window=vol_window)
    n_obs = len(features)
    if n_obs < MIN_HMM_OBSERVATIONS:
        raise ValueError(
            f"Need at least {MIN_HMM_OBSERVATIONS} valid feature observations to fit 3-state HMM "
            f"(got {n_obs})."
        )

    # Scale to percentage units so covariance estimation is numerically well-conditioned.
    x_all = np.column_stack(
        [
            features["log_return"].to_numpy(dtype=float) * 100.0,
            features["realized_vol"].to_numpy(dtype=float) * 100.0,
        ]
    )

    if refit_step is not None and n_obs >= 150:
        # Length-invariant initial training cutoff for walk-forward causality on >=150 rows.
        init_train = DEFAULT_INITIAL_TRAIN_OBS
    else:
        init_train = int(n_obs * train_fraction)
        init_train = max(20, min(init_train, n_obs - 5))

    warning: str | None = None
    if n_obs < 120:
        warning = (
            f"Short history ({n_obs} feature days < 120); HMM regime estimates and walk-forward "
            "validation may have higher variance."
        )

    causal_probs = np.zeros((n_obs, 3), dtype=float)
    oos_step_lls: list[float] = []

    # Initial fit strictly on [0, init_train)
    init_model = _fit_gaussian_hmm(x_all[:init_train], seed=seed)
    init_order = _canonical_state_order(init_model)
    init_probs, _ = _causal_forward_filter(init_model, x_all[:init_train])
    causal_probs[:init_train] = init_probs[:, init_order]

    latest_model = init_model
    latest_order = init_order
    n_refits = 0

    step = refit_step if refit_step is not None else (n_obs - init_train)
    for block_start in range(init_train, n_obs, step):
        block_end = min(block_start + step, n_obs)
        if block_start > init_train and refit_step is not None:
            latest_model = _fit_gaussian_hmm(x_all[:block_start], seed=seed)
            latest_order = _canonical_state_order(latest_model)
            n_refits += 1

        block_probs, block_lls = _causal_forward_filter(latest_model, x_all[:block_end])
        causal_probs[block_start:block_end] = block_probs[block_start:block_end][:, latest_order]
        oos_step_lls.extend(block_lls[block_start:block_end].tolist())

    regime_ids = np.argmax(causal_probs, axis=1).astype(int)
    regime_labels = [CANONICAL_LABELS[int(rid)] for rid in regime_ids]

    regimes_df = features.copy()
    regimes_df["regime_id"] = regime_ids
    regimes_df["regime_label"] = regime_labels
    regimes_df["p_low_vol"] = causal_probs[:, 0]
    regimes_df["p_normal"] = causal_probs[:, 1]
    regimes_df["p_stress"] = causal_probs[:, 2]

    # Reorder the latest fitted transition matrix into canonical order
    ordered_transmat = latest_model.transmat_[np.ix_(latest_order, latest_order)]
    transition_matrix = pd.DataFrame(
        ordered_transmat,
        index=ORDERED_REGIME_LABELS,
        columns=ORDERED_REGIME_LABELS,
    )

    # Per-regime summary statistics
    model_vols_ordered = _state_annualized_vols(latest_model)[latest_order]
    stats_rows: list[dict[str, Any]] = []
    for rid, label in CANONICAL_LABELS.items():
        mask = regimes_df["regime_id"] == rid
        count = int(mask.sum())
        occupancy_pct = (count / n_obs) * 100.0 if n_obs > 0 else 0.0
        if count > 0:
            sub_rets = regimes_df.loc[mask, "log_return"]
            mean_ret = float(sub_rets.mean() * TRADING_DAYS_PER_YEAR)
            ann_vol = (
                float(sub_rets.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
                if count > 1
                else float(model_vols_ordered[rid])
            )
        else:
            mean_ret = 0.0
            ann_vol = 0.0

        stats_rows.append(
            {
                "regime_id": rid,
                "regime_label": label,
                "mean_return": mean_ret,
                "annualized_vol": ann_vol,
                "occupancy_pct": occupancy_pct,
                "days": count,
                "model_annualized_vol": float(model_vols_ordered[rid]),
            }
        )
    regime_stats = pd.DataFrame(stats_rows)

    # Walk-forward validation metrics
    oos_total_ll = float(np.sum(oos_step_lls)) if oos_step_lls else 0.0
    oos_mean_ll = float(np.mean(oos_step_lls)) if oos_step_lls else 0.0
    persistence = (
        float(np.mean(regime_ids[1:] == regime_ids[:-1])) if len(regime_ids) > 1 else 1.0
    )
    mean_diag_trans = float(np.mean(np.diag(ordered_transmat)))
    avg_duration = _compute_avg_regime_duration(regime_ids)

    validation_metrics = {
        "oos_log_likelihood": oos_total_ll,
        "oos_mean_log_likelihood": oos_mean_ll,
        "oos_observations": len(oos_step_lls),
        "train_observations": init_train,
        "n_refits": n_refits,
        "regime_persistence": persistence,
        "mean_diagonal_transition": mean_diag_trans,
        "avg_regime_duration_days": avg_duration,
    }

    last_row = regimes_df.iloc[-1]
    current_regime = {
        "date": regimes_df.index[-1],
        "regime_id": int(last_row["regime_id"]),
        "regime_label": str(last_row["regime_label"]),
        "p_low_vol": float(last_row["p_low_vol"]),
        "p_normal": float(last_row["p_normal"]),
        "p_stress": float(last_row["p_stress"]),
    }

    return {
        "regimes": regimes_df,
        "transition_matrix": transition_matrix,
        "regime_stats": regime_stats,
        "validation_metrics": validation_metrics,
        "current_regime": current_regime,
        "vol_window": vol_window,
        "warning": warning,
    }
