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
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from quant_engine import extract_close_series

_extract_close_series = extract_close_series

TRADING_DAYS_PER_YEAR = 252
MIN_HMM_OBSERVATIONS = 30
MIN_VOL_MLP_OBSERVATIONS = 60
DEFAULT_VOL_WINDOW = 10
DEFAULT_TRAIN_FRACTION = 0.6
DEFAULT_INITIAL_TRAIN_OBS = 90
DEFAULT_REFIT_STEP = 42
DEFAULT_EWMA_LAMBDA = 0.94
DEFAULT_VOL_HORIZON = 5
DEFAULT_MLP_TRAIN_FRACTION = 0.75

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


def _has_sufficient_hmm_variance(x_seq: np.ndarray) -> bool:
    """Return True when feature matrix has non-zero variance and >= 3 distinct rows."""
    if len(x_seq) < 3:
        return False
    if np.all(np.std(x_seq, axis=0) < 1e-10):
        return False
    return len(np.unique(np.round(x_seq, 10), axis=0)) >= 3


def fit_hmm_regimes(
    prices: pd.Series | pd.DataFrame,
    vol_window: int = DEFAULT_VOL_WINDOW,
    train_fraction: float | None = None,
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
        train_fraction: Initial in-sample fraction. When provided explicitly, overrides
            the default 90-day cutoff; when ``None``, uses 90 days on >=150 rows with
            ``refit_step`` enabled (for prefix-length invariance) or 0.6 otherwise.
        refit_step: Expanding walk-forward refit cadence in trading days; ``None`` disables refitting
            after the initial split.
        seed: Random seed for reproducible HMM initialization.

    Returns:
        Dict with ``regimes`` DataFrame, ``transition_matrix`` DataFrame, ``regime_stats`` DataFrame,
        ``validation_metrics`` dict, ``current_regime`` dict, ``vol_window``, and ``warning``.
    """
    if train_fraction is not None and not 0.2 <= train_fraction <= 0.9:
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

    if train_fraction is not None:
        init_train = max(20, min(int(n_obs * train_fraction), n_obs - 5))
    elif refit_step is not None and n_obs >= 150:
        # Length-invariant initial training cutoff for walk-forward causality on >=150 rows.
        init_train = DEFAULT_INITIAL_TRAIN_OBS
    else:
        init_train = max(20, min(int(n_obs * DEFAULT_TRAIN_FRACTION), n_obs - 5))

    warning: str | None = None
    if n_obs < 120:
        warning = (
            f"Short history ({n_obs} feature days < 120); HMM regime estimates and walk-forward "
            "validation may have higher variance."
        )

    # Short-circuit constant / zero-variance series cleanly before KMeans/GaussianHMM
    if not _has_sufficient_hmm_variance(x_all):
        regimes_df = features.copy()
        regimes_df["is_warmup"] = False
        regimes_df.iloc[:init_train, regimes_df.columns.get_loc("is_warmup")] = True
        regimes_df["regime_id"] = 0
        regimes_df["regime_label"] = CANONICAL_LABELS[0]
        regimes_df["p_low_vol"] = 1.0
        regimes_df["p_normal"] = 0.0
        regimes_df["p_stress"] = 0.0

        warmup_mask = regimes_df["is_warmup"]
        regimes_df.loc[warmup_mask, ["p_low_vol", "p_normal", "p_stress"]] = np.nan
        regimes_df.loc[warmup_mask, "regime_id"] = -1
        regimes_df.loc[warmup_mask, "regime_label"] = "Warmup"

        transition_matrix = pd.DataFrame(
            np.eye(3, dtype=float),
            index=ORDERED_REGIME_LABELS,
            columns=ORDERED_REGIME_LABELS,
        )
        n_oos = int((~warmup_mask).sum())
        stats_rows = [
            {
                "regime_id": rid,
                "regime_label": label,
                "mean_return": float(regimes_df.loc[~warmup_mask, "log_return"].mean() * TRADING_DAYS_PER_YEAR)
                if rid == 0 and n_oos > 0
                else 0.0,
                "annualized_vol": 0.0,
                "occupancy_pct": 100.0 if rid == 0 and n_oos > 0 else 0.0,
                "days": n_oos if rid == 0 else 0,
                "model_annualized_vol": 0.0,
            }
            for rid, label in CANONICAL_LABELS.items()
        ]
        last_row = regimes_df.iloc[-1]
        return {
            "regimes": regimes_df,
            "transition_matrix": transition_matrix,
            "regime_stats": pd.DataFrame(stats_rows),
            "validation_metrics": {
                "oos_log_likelihood": 0.0,
                "oos_mean_log_likelihood": 0.0,
                "oos_observations": n_oos,
                "initial_train_observations": init_train,
                "train_observations": init_train,
                "n_refits": 0,
                "regime_persistence": 1.0,
                "mean_diagonal_transition": 1.0,
                "avg_regime_duration_days": float(n_oos),
            },
            "current_regime": {
                "date": regimes_df.index[-1],
                "regime_id": int(last_row["regime_id"]),
                "regime_label": str(last_row["regime_label"]),
                "p_low_vol": float(last_row["p_low_vol"]),
                "p_normal": float(last_row["p_normal"]),
                "p_stress": float(last_row["p_stress"]),
            },
            "vol_window": vol_window,
            "warning": "Constant or zero-variance price series detected; HMM defaulted to Low-Vol state.",
        }

    causal_probs = np.zeros((n_obs, 3), dtype=float)
    oos_step_lls: list[float] = []

    # Initial fit strictly on [0, init_train)
    init_model = _fit_gaussian_hmm(x_all[:init_train], seed=seed)
    init_order = _canonical_state_order(init_model)
    init_probs, _ = _causal_forward_filter(init_model, x_all[:init_train])
    causal_probs[:init_train] = init_probs[:, init_order]

    latest_model = init_model
    latest_order = init_order
    last_train_obs = init_train
    n_refits = 0

    step = refit_step if refit_step is not None else (n_obs - init_train)
    for block_start in range(init_train, n_obs, step):
        block_end = min(block_start + step, n_obs)
        if block_start > init_train and refit_step is not None and _has_sufficient_hmm_variance(x_all[:block_start]):
            latest_model = _fit_gaussian_hmm(x_all[:block_start], seed=seed)
            latest_order = _canonical_state_order(latest_model)
            last_train_obs = block_start
            n_refits += 1

        block_probs, block_lls = _causal_forward_filter(latest_model, x_all[:block_end])
        causal_probs[block_start:block_end] = block_probs[block_start:block_end][:, latest_order]
        oos_step_lls.extend(block_lls[block_start:block_end].tolist())

    regime_ids = np.argmax(causal_probs, axis=1).astype(int)
    regime_labels = [CANONICAL_LABELS[int(rid)] for rid in regime_ids]

    regimes_df = features.copy()
    regimes_df["is_warmup"] = False
    regimes_df.iloc[:init_train, regimes_df.columns.get_loc("is_warmup")] = True
    regimes_df["regime_id"] = regime_ids
    regimes_df["regime_label"] = regime_labels
    regimes_df["p_low_vol"] = causal_probs[:, 0]
    regimes_df["p_normal"] = causal_probs[:, 1]
    regimes_df["p_stress"] = causal_probs[:, 2]

    # Exclude in-sample warmup bars [0, init_train) so zero in-sample probabilities leak
    warmup_mask = regimes_df["is_warmup"]
    regimes_df.loc[warmup_mask, ["p_low_vol", "p_normal", "p_stress"]] = np.nan
    regimes_df.loc[warmup_mask, "regime_id"] = -1
    regimes_df.loc[warmup_mask, "regime_label"] = "Warmup"

    # Reorder the latest fitted transition matrix into canonical order
    ordered_transmat = latest_model.transmat_[np.ix_(latest_order, latest_order)]
    transition_matrix = pd.DataFrame(
        ordered_transmat,
        index=ORDERED_REGIME_LABELS,
        columns=ORDERED_REGIME_LABELS,
    )

    # Per-regime summary statistics computed strictly over out-of-sample bars
    oos_mask = ~warmup_mask
    n_oos = int(oos_mask.sum())
    model_vols_ordered = _state_annualized_vols(latest_model)[latest_order]
    stats_rows: list[dict[str, Any]] = []
    for rid, label in CANONICAL_LABELS.items():
        mask = oos_mask & (regimes_df["regime_id"] == rid)
        count = int(mask.sum())
        occupancy_pct = (count / n_oos) * 100.0 if n_oos > 0 else 0.0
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

    # Walk-forward validation metrics computed strictly over out-of-sample bars
    oos_total_ll = float(np.sum(oos_step_lls)) if oos_step_lls else 0.0
    oos_mean_ll = float(np.mean(oos_step_lls)) if oos_step_lls else 0.0
    oos_regime_ids = regime_ids[init_train:]
    persistence = (
        float(np.mean(oos_regime_ids[1:] == oos_regime_ids[:-1]))
        if len(oos_regime_ids) > 1
        else 1.0
    )
    mean_diag_trans = float(np.mean(np.diag(ordered_transmat)))
    avg_duration = _compute_avg_regime_duration(oos_regime_ids)

    validation_metrics = {
        "oos_log_likelihood": oos_total_ll,
        "oos_mean_log_likelihood": oos_mean_ll,
        "oos_observations": len(oos_step_lls),
        "initial_train_observations": init_train,
        "train_observations": last_train_obs,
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


def compute_ewma_volatility(
    prices: pd.Series | pd.DataFrame,
    lam: float = DEFAULT_EWMA_LAMBDA,
) -> pd.Series:
    """Compute causal RiskMetrics EWMA annualized volatility from prices.

    Uses the recursive variance update ``sigma_t^2 = lam * sigma_{t-1}^2 + (1 - lam) * r_t^2``
    on daily log returns so that the estimate at time ``t`` depends strictly on
    observations ``<= t``.
    """
    if not 0.0 < lam < 1.0:
        raise ValueError("lam must be strictly between 0.0 and 1.0.")

    close = _extract_close_series(prices)
    if len(close) < 2:
        return pd.Series(dtype=float, name="ewma_vol")

    log_ret = np.log(close / close.shift(1)).dropna()
    if log_ret.empty:
        return pd.Series(dtype=float, name="ewma_vol")

    ewma_var = log_ret.pow(2).ewm(alpha=1.0 - lam, adjust=False).mean()
    ewma_vol = np.sqrt(np.maximum(ewma_var, 0.0)) * np.sqrt(TRADING_DAYS_PER_YEAR)
    ewma_vol.name = "ewma_vol"
    return ewma_vol


def _build_mlp_pipeline(seed: int) -> Pipeline:
    """Build a scikit-learn Pipeline with StandardScaler + two-layer MLPRegressor."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(32, 16),
                    max_iter=500,
                    early_stopping=False,
                    random_state=seed,
                ),
            ),
        ]
    )


def forecast_volatility_mlp(
    prices: pd.Series | pd.DataFrame,
    horizon: int = DEFAULT_VOL_HORIZON,
    train_fraction: float = DEFAULT_MLP_TRAIN_FRACTION,
    ewma_lambda: float = DEFAULT_EWMA_LAMBDA,
    vol_window: int = DEFAULT_VOL_WINDOW,
    seed: int = 42,
    hmm_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Forecast forward annualized realized volatility using EWMA, MLP-only, and HMM -> MLP.

    Enforces strict chronological train/test splitting with an overlapping-horizon purge gap
    so neither the target ``shift(-horizon)`` nor ``StandardScaler`` leaks future information
    into out-of-sample evaluation.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if not 0.5 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.5 and 0.9.")
    if not 0.0 < ewma_lambda < 1.0:
        raise ValueError("ewma_lambda must be strictly between 0.0 and 1.0.")

    close = _extract_close_series(prices)
    if len(close) < MIN_VOL_MLP_OBSERVATIONS:
        raise ValueError(
            f"Need at least {MIN_VOL_MLP_OBSERVATIONS} price observations for volatility "
            f"forecasting (got {len(close)})."
        )

    log_ret = np.log(close / close.shift(1)).dropna()
    ewma_vol = compute_ewma_volatility(close, lam=ewma_lambda)

    if hmm_result is None:
        hmm_result = fit_hmm_regimes(close, vol_window=vol_window, seed=seed)
    hmm_probs = hmm_result["regimes"][["p_low_vol", "p_normal", "p_stress"]]

    # Strictly causal features known at close of day t
    feature_df = pd.DataFrame(
        {
            "ret_lag_0": log_ret,
            "ret_lag_1": log_ret.shift(1),
            "ret_lag_2": log_ret.shift(2),
            "ret_lag_3": log_ret.shift(3),
            "ret_lag_4": log_ret.shift(4),
            "rvol_5d": log_ret.rolling(5, min_periods=5).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR),
            "rvol_10d": log_ret.rolling(10, min_periods=10).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR),
            "rvol_21d": log_ret.rolling(21, min_periods=21).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR),
            "ewma_vol": ewma_vol,
        },
        index=log_ret.index,
    )
    causal_df = feature_df.join(hmm_probs, how="inner").dropna()

    # Forward horizon-day annualized realized volatility target (t+1 .. t+horizon)
    if horizon == 1:
        fwd_vol = log_ret.abs() * np.sqrt(TRADING_DAYS_PER_YEAR)
    else:
        fwd_vol = (
            log_ret.rolling(horizon, min_periods=horizon).std(ddof=1)
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )
    target_vol = fwd_vol.shift(-horizon)

    supervised_df = causal_df.copy()
    supervised_df["target_vol"] = target_vol.reindex(causal_df.index)
    supervised_df = supervised_df.dropna(subset=["target_vol"])

    n_sup = len(supervised_df)
    min_sup = 25 + horizon + 5
    if n_sup < min_sup:
        raise ValueError(
            f"Need at least {min_sup} supervised observations after feature "
            f"warmup for horizon={horizon} (got {n_sup})."
        )

    split_idx = min(max(25 + horizon, int(n_sup * train_fraction)), n_sup - 5)
    # Purge `horizon` rows at the boundary so no training target overlaps test returns
    train_end = split_idx - horizon

    train_df = supervised_df.iloc[:train_end]
    test_df = supervised_df.iloc[split_idx:]

    base_cols = [
        "ret_lag_0",
        "ret_lag_1",
        "ret_lag_2",
        "ret_lag_3",
        "ret_lag_4",
        "rvol_5d",
        "rvol_10d",
        "rvol_21d",
    ]
    hmm_cols = [*base_cols, "p_low_vol", "p_normal", "p_stress"]

    y_train = train_df["target_vol"].to_numpy(dtype=float)
    y_test = test_df["target_vol"].to_numpy(dtype=float)

    mlp_only_pipe = _build_mlp_pipeline(seed=seed)
    mlp_only_pipe.fit(train_df[base_cols], y_train)

    hmm_mlp_pipe = _build_mlp_pipeline(seed=seed)
    hmm_mlp_pipe.fit(train_df[hmm_cols], y_train)

    ewma_pred = np.maximum(test_df["ewma_vol"].to_numpy(dtype=float), 1e-6)
    mlp_only_pred = np.maximum(mlp_only_pipe.predict(test_df[base_cols]), 1e-6)
    hmm_mlp_pred = np.maximum(hmm_mlp_pipe.predict(test_df[hmm_cols]), 1e-6)

    predictions_df = pd.DataFrame(
        {
            "realized_vol": y_test,
            "ewma_pred": ewma_pred,
            "mlp_only_pred": mlp_only_pred,
            "hmm_mlp_pred": hmm_mlp_pred,
        },
        index=test_df.index,
    )

    ewma_rmse = float(root_mean_squared_error(y_test, ewma_pred))
    ewma_mae = float(mean_absolute_error(y_test, ewma_pred))
    mlp_only_rmse = float(root_mean_squared_error(y_test, mlp_only_pred))
    mlp_only_mae = float(mean_absolute_error(y_test, mlp_only_pred))
    hmm_mlp_rmse = float(root_mean_squared_error(y_test, hmm_mlp_pred))
    hmm_mlp_mae = float(mean_absolute_error(y_test, hmm_mlp_pred))

    metrics = {
        "ewma": {"rmse": ewma_rmse, "mae": ewma_mae},
        "mlp_only": {"rmse": mlp_only_rmse, "mae": mlp_only_mae},
        "hmm_mlp": {"rmse": hmm_mlp_rmse, "mae": hmm_mlp_mae},
    }
    metrics_table = pd.DataFrame(
        [
            {"model": f"EWMA (λ={ewma_lambda:.2f})", "rmse": ewma_rmse, "mae": ewma_mae},
            {"model": "MLP-Only", "rmse": mlp_only_rmse, "mae": mlp_only_mae},
            {"model": "HMM -> MLP", "rmse": hmm_mlp_rmse, "mae": hmm_mlp_mae},
        ]
    )

    latest_row = causal_df.iloc[[-1]]
    latest_forecast = {
        "date": causal_df.index[-1],
        "ewma": float(np.maximum(latest_row["ewma_vol"].iloc[0], 1e-6)),
        "mlp_only": float(np.maximum(mlp_only_pipe.predict(latest_row[base_cols])[0], 1e-6)),
        "hmm_mlp": float(np.maximum(hmm_mlp_pipe.predict(latest_row[hmm_cols])[0], 1e-6)),
    }

    return {
        "predictions": predictions_df,
        "metrics": metrics,
        "metrics_table": metrics_table,
        "mlp_vs_ewma_rmse_delta": float(hmm_mlp_rmse - ewma_rmse),
        "latest_forecast": latest_forecast,
        "train_observations": len(train_df),
        "test_observations": len(test_df),
        "horizon_days": int(horizon),
        "ewma_lambda": float(ewma_lambda),
        "mlp_only_pipeline": mlp_only_pipe,
        "hmm_mlp_pipeline": hmm_mlp_pipe,
    }
