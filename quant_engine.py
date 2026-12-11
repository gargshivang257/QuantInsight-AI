from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

TRADING_DAYS_PER_YEAR = 252
MIN_HISTORY_DAYS = 60
STRESS_SCENARIOS: dict[str, tuple[str, str]] = {
    "2020 COVID Crash": ("2020-02-19", "2020-03-23"),
    "2022 Rate-Hike Drawdown": ("2022-01-03", "2022-10-12"),
}


def _extract_close_prices(prices_df: pd.DataFrame) -> pd.DataFrame:
    
    if prices_df.empty:
        return pd.DataFrame()

    if isinstance(prices_df.columns, pd.MultiIndex):
        if "Close" in prices_df.columns.get_level_values(0):
            close_df = prices_df["Close"]
        else:
            raise ValueError("MultiIndex prices_df must contain a 'Close' level.")
    elif "Close" in prices_df.columns and any(
        col in prices_df.columns for col in ("Open", "High", "Low", "Volume")
    ):
        close_df = prices_df[["Close"]]
    else:
        close_df = prices_df

    if isinstance(close_df, pd.Series):
        close_df = close_df.to_frame()

    return close_df.copy()


def _normalize_date_index(obj: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
   
    out = obj.copy()
    if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    return out


def normalize_weights(
    weights: Iterable[float] | Mapping[str, float],
    columns: Iterable[str],
) -> np.ndarray:
   
    cols = list(columns)
    if not cols:
        raise ValueError("Cannot normalize weights for empty columns.")

    if isinstance(weights, Mapping):
        raw = np.array([float(weights.get(col, 0.0)) for col in cols], dtype=float)
    else:
        raw = np.asarray(list(weights), dtype=float)
        if len(raw) != len(cols):
            raise ValueError(
                f"Weight count ({len(raw)}) does not match asset count ({len(cols)})."
            )

    if np.any(raw < 0):
        raise ValueError("Portfolio weights cannot be negative.")

    total = float(raw.sum())
    if total <= 0 or not np.isfinite(total):
        raise ValueError("Sum of portfolio weights must be positive.")

    return raw / total


def compute_returns(prices_df: pd.DataFrame) -> pd.DataFrame:
    
    close_df = _extract_close_prices(prices_df)
    if close_df.empty:
        return pd.DataFrame()

    close_df = _normalize_date_index(close_df)
    aligned = close_df.sort_index().dropna(how="any")
    if len(aligned) < 2:
        return pd.DataFrame(columns=aligned.columns)

    returns = aligned.pct_change().dropna(how="any")
    return returns


def compute_correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    
    if returns_df.empty:
        return pd.DataFrame()
    return returns_df.corr()


def compute_portfolio_metrics(
    returns_df: pd.DataFrame,
    weights: Iterable[float] | Mapping[str, float],
    benchmark_returns: pd.Series | pd.DataFrame | None = None,
    rf_rate: float = 0.04,
) -> dict:
    
    if returns_df.empty:
        raise ValueError("returns_df is empty.")

    clean_returns = _normalize_date_index(returns_df).dropna(how="any")
    if clean_returns.empty:
        raise ValueError("returns_df has no valid rows after dropping NaNs.")

    norm_weights = normalize_weights(weights, clean_returns.columns)
    effective_weights = {
        str(col): float(w) for col, w in zip(clean_returns.columns, norm_weights)
    }

    port_returns = pd.Series(
        clean_returns.to_numpy(dtype=float) @ norm_weights,
        index=clean_returns.index,
        name="Portfolio",
    )

    n_days = len(port_returns)
    short_history = n_days < MIN_HISTORY_DAYS
    warning = (
        f"Short history ({n_days} trading days < {MIN_HISTORY_DAYS}); "
        "Sharpe, Sortino, and Beta estimates may be unreliable."
        if short_history
        else None
    )

    cum_wealth = (1.0 + port_returns).cumprod()
    cumulative_returns = cum_wealth - 1.0

   
    total_wealth = float(cum_wealth.iloc[-1])
    if n_days > 0 and total_wealth > 0:
        annualized_return = float(total_wealth ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)
    else:
        annualized_return = 0.0

   
    if n_days > 1:
        annualized_vol = float(port_returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        annualized_vol = 0.0

   
    sharpe_ratio = (
        float((annualized_return - rf_rate) / annualized_vol)
        if annualized_vol > 0
        else 0.0
    )

   
    daily_rf = rf_rate / TRADING_DAYS_PER_YEAR
    downside_diff = np.minimum(port_returns.to_numpy(dtype=float) - daily_rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sortino_ratio = (
        float((annualized_return - rf_rate) / downside_dev)
        if downside_dev > 0
        else 0.0
    )

   
    running_max = cum_wealth.cummax()
    drawdown_series = (cum_wealth / running_max) - 1.0
    trough_date = drawdown_series.idxmin()
    max_drawdown = float(drawdown_series.loc[trough_date])
    peak_date = cum_wealth.loc[:trough_date].idxmax()

    
    var_95 = float(np.percentile(port_returns.to_numpy(dtype=float), 5))

   
    beta = None
    benchmark_cumulative_returns = None
    if benchmark_returns is not None:
        if isinstance(benchmark_returns, pd.DataFrame):
            if benchmark_returns.empty:
                bench_series = pd.Series(dtype=float)
            else:
                bench_series = benchmark_returns.iloc[:, 0]
        else:
            bench_series = benchmark_returns

        bench_series = _normalize_date_index(bench_series).dropna()
        if not bench_series.empty:
            aligned = pd.concat(
                [port_returns.rename("port"), bench_series.rename("bench")],
                axis=1,
                join="inner",
            ).dropna()
            if len(aligned) >= 2:
                bench_vals = aligned["bench"].to_numpy(dtype=float)
                port_vals = aligned["port"].to_numpy(dtype=float)
                bench_var = float(np.var(bench_vals, ddof=1))
                if bench_var > 0:
                    cov = float(np.cov(port_vals, bench_vals, ddof=1)[0, 1])
                    beta = float(cov / bench_var)
                benchmark_cumulative_returns = (1.0 + aligned["bench"]).cumprod() - 1.0

    return {
        "annualized_return": annualized_return,
        "annualized_vol": annualized_vol,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "max_drawdown": max_drawdown,
        "max_drawdown_peak_date": peak_date,
        "max_drawdown_trough_date": trough_date,
        "drawdown_series": drawdown_series,
        "cumulative_returns": cumulative_returns,
        "benchmark_cumulative_returns": benchmark_cumulative_returns,
        "beta": beta,
        "var_95": var_95,
        "effective_weights": effective_weights,
        "trading_days": n_days,
        "short_history": short_history,
        "warning": warning,
    }


def _clean_returns_df(returns_df: pd.DataFrame, min_rows: int = 2) -> pd.DataFrame:
    """Normalize index, sort chronologically, drop NaNs, and validate shape."""
    if returns_df.empty:
        raise ValueError("returns_df is empty.")

    clean = _normalize_date_index(returns_df).sort_index().dropna(how="any")
    if len(clean) < min_rows or clean.shape[1] < 1:
        raise ValueError(
            f"returns_df must have at least {min_rows} valid rows and 1 asset column."
        )
    return clean


def _estimate_covariance(
    clean_returns: pd.DataFrame,
    use_ledoit_wolf: bool = False,
    annualize: bool = True,
) -> np.ndarray:
    """Estimate sample or Ledoit-Wolf shrinkage covariance matrix."""
    values = clean_returns.to_numpy(dtype=float)
    if use_ledoit_wolf:
        cov = LedoitWolf().fit(values).covariance_
    else:
        cov = np.cov(values, rowvar=False, ddof=1)
        cov = np.atleast_2d(np.asarray(cov, dtype=float))

    cov = 0.5 * (cov + cov.T)
    if annualize:
        cov = cov * TRADING_DAYS_PER_YEAR
    return cov


def _make_psd_cholesky(cov_matrix: np.ndarray) -> np.ndarray:
    """Compute a Cholesky factor L (cov ~= L @ L.T), stabilizing near-singular matrices."""
    n = cov_matrix.shape[0]
    sym = 0.5 * (cov_matrix + cov_matrix.T)
    for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
        try:
            candidate = sym + jitter * np.eye(n)
            return np.linalg.cholesky(candidate)
        except np.linalg.LinAlgError:
            continue

    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, 1e-12)
    psd = (eigvecs * clipped) @ eigvecs.T
    psd = 0.5 * (psd + psd.T)
    return np.linalg.cholesky(psd)


def _clean_slsqp_weights(weights: np.ndarray) -> np.ndarray:
    """Clamp tiny numerical negatives and renormalize weights to sum exactly to 1."""
    clipped = np.clip(np.asarray(weights, dtype=float), 0.0, 1.0)
    total = float(clipped.sum())
    if total <= 0 or not np.isfinite(total):
        return np.full(len(clipped), 1.0 / len(clipped), dtype=float)
    return clipped / total


def _portfolio_stats(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    rf_rate: float,
) -> tuple[float, float, float]:
    """Return (annualized_return, annualized_vol, sharpe_ratio) for weights."""
    ret = float(weights @ mean_returns)
    var = max(float(weights @ cov_matrix @ weights), 0.0)
    vol = float(np.sqrt(var))
    sharpe = float((ret - rf_rate) / vol) if vol > 1e-12 else 0.0
    return ret, vol, sharpe


def _solve_min_vol(cov_matrix: np.ndarray, init_weights: np.ndarray) -> np.ndarray:
    """Solve long-only minimum-variance portfolio via SLSQP."""
    n_assets = len(init_weights)
    if n_assets == 1:
        return np.array([1.0], dtype=float)

    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    res = minimize(
        lambda w: float(w @ cov_matrix @ w),
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    candidate = res.x if res.success else init_weights
    return _clean_slsqp_weights(candidate)


def _solve_max_sharpe(
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    rf_rate: float,
    init_weights: np.ndarray,
) -> np.ndarray:
    """Solve long-only maximum-Sharpe portfolio via SLSQP with multi-start guard."""
    n_assets = len(init_weights)
    if n_assets == 1:
        return np.array([1.0], dtype=float)

    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)

    def neg_sharpe(w: np.ndarray) -> float:
        ret = float(w @ mean_returns)
        vol = float(np.sqrt(max(float(w @ cov_matrix @ w), 1e-16)))
        return -(ret - rf_rate) / vol

    # Multi-start: equal weights + nudged single-asset best-Sharpe corner
    vols = np.sqrt(np.maximum(np.diag(cov_matrix), 1e-16))
    asset_sharpes = (mean_returns - rf_rate) / vols
    best_idx = int(np.argmax(asset_sharpes))
    corner = np.zeros(n_assets, dtype=float)
    corner[best_idx] = 1.0
    nudged_corner = 0.85 * corner + 0.15 * init_weights

    best_w = init_weights
    best_sharpe = _portfolio_stats(best_w, mean_returns, cov_matrix, rf_rate)[2]

    for start in (init_weights, nudged_corner):
        res = minimize(
            neg_sharpe,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 500},
        )
        if res.success:
            w = _clean_slsqp_weights(res.x)
            sharpe = _portfolio_stats(w, mean_returns, cov_matrix, rf_rate)[2]
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_w = w

    return best_w


def optimize_portfolio(
    returns_df: pd.DataFrame,
    rf_rate: float = 0.04,
    use_ledoit_wolf: bool = False,
    n_frontier_points: int = 30,
) -> dict:
    """Compute Max Sharpe, Min Volatility, and Efficient Frontier portfolios via SLSQP."""
    if n_frontier_points < 2:
        raise ValueError("n_frontier_points must be at least 2.")

    clean = _clean_returns_df(returns_df, min_rows=2)
    assets = [str(c) for c in clean.columns]
    n_assets = len(assets)

    mean_returns = clean.mean().to_numpy(dtype=float) * TRADING_DAYS_PER_YEAR
    cov_matrix = _estimate_covariance(clean, use_ledoit_wolf=use_ledoit_wolf, annualize=True)
    init_weights = np.full(n_assets, 1.0 / n_assets, dtype=float)

    min_vol_w = _solve_min_vol(cov_matrix, init_weights)
    max_sharpe_w = _solve_max_sharpe(mean_returns, cov_matrix, rf_rate, min_vol_w)

    min_ret, min_vol, min_sharpe = _portfolio_stats(min_vol_w, mean_returns, cov_matrix, rf_rate)
    max_ret_s, max_vol_s, max_sharpe_s = _portfolio_stats(
        max_sharpe_w, mean_returns, cov_matrix, rf_rate
    )

    max_asset_idx = int(np.argmax(mean_returns))
    max_asset_ret = float(mean_returns[max_asset_idx])

    frontier: list[dict] = []
    if n_assets == 1 or max_asset_ret <= min_ret + 1e-9:
        for _ in range(n_frontier_points):
            frontier.append(
                {
                    "return": min_ret,
                    "volatility": min_vol,
                    "sharpe": min_sharpe,
                    "weights": {a: float(w) for a, w in zip(assets, min_vol_w)},
                }
            )
    else:
        bounds = tuple((0.0, 1.0) for _ in range(n_assets))
        targets = np.linspace(min_ret, max_asset_ret, n_frontier_points)
        prev_w = min_vol_w.copy()

        for idx, target in enumerate(targets):
            if idx == 0:
                fw = min_vol_w
            elif idx == n_frontier_points - 1:
                fw = np.zeros(n_assets, dtype=float)
                fw[max_asset_idx] = 1.0
            else:
                constraints = (
                    {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
                    {"type": "ineq", "fun": lambda w, t=target: float(w @ mean_returns - t)},
                )
                res = minimize(
                    lambda w: float(w @ cov_matrix @ w),
                    prev_w,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=constraints,
                    options={"ftol": 1e-10, "maxiter": 500},
                )
                fw = _clean_slsqp_weights(res.x) if res.success else prev_w.copy()

            prev_w = fw
            f_ret, f_vol, f_sharpe = _portfolio_stats(fw, mean_returns, cov_matrix, rf_rate)
            frontier.append(
                {
                    "return": f_ret,
                    "volatility": f_vol,
                    "sharpe": f_sharpe,
                    "weights": {a: float(w) for a, w in zip(assets, fw)},
                }
            )

    return {
        "assets": assets,
        "use_ledoit_wolf": use_ledoit_wolf,
        "rf_rate": rf_rate,
        "max_sharpe": {
            "weights": {a: float(w) for a, w in zip(assets, max_sharpe_w)},
            "return": max_ret_s,
            "volatility": max_vol_s,
            "sharpe": max_sharpe_s,
        },
        "min_volatility": {
            "weights": {a: float(w) for a, w in zip(assets, min_vol_w)},
            "return": min_ret,
            "volatility": min_vol,
            "sharpe": min_sharpe,
        },
        "efficient_frontier": frontier,
        "covariance_matrix": pd.DataFrame(cov_matrix, index=assets, columns=assets),
    }


def compare_covariance_oos_volatility(
    returns_df: pd.DataFrame,
    split_ratio: float = 0.7,
    rf_rate: float = 0.04,
) -> dict:
    """Compare out-of-sample annualized volatility: sample cov vs. Ledoit-Wolf on a split."""
    if not 0.0 < split_ratio < 1.0:
        raise ValueError("split_ratio must be strictly between 0 and 1.")

    clean = _clean_returns_df(returns_df, min_rows=4)
    split_idx = int(len(clean) * split_ratio)
    if split_idx < 2 or (len(clean) - split_idx) < 2:
        raise ValueError("Not enough rows for chronological train/test split.")

    train_df = clean.iloc[:split_idx]
    test_df = clean.iloc[split_idx:]
    assets = [str(c) for c in clean.columns]

    sample_opt = optimize_portfolio(
        train_df,
        rf_rate=rf_rate,
        use_ledoit_wolf=False,
        n_frontier_points=2,
    )
    lw_opt = optimize_portfolio(
        train_df,
        rf_rate=rf_rate,
        use_ledoit_wolf=True,
        n_frontier_points=2,
    )

    sample_w = np.array([sample_opt["min_volatility"]["weights"][a] for a in assets], dtype=float)
    lw_w = np.array([lw_opt["min_volatility"]["weights"][a] for a in assets], dtype=float)

    test_vals = test_df.to_numpy(dtype=float)
    sample_oos_rets = test_vals @ sample_w
    lw_oos_rets = test_vals @ lw_w

    sample_oos_vol = float(np.std(sample_oos_rets, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    lw_oos_vol = float(np.std(lw_oos_rets, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))

    return {
        "sample_oos_vol": sample_oos_vol,
        "ledoit_wolf_oos_vol": lw_oos_vol,
        "oos_vol_diff": float(lw_oos_vol - sample_oos_vol),
        "sample_weights": sample_opt["min_volatility"]["weights"],
        "ledoit_wolf_weights": lw_opt["min_volatility"]["weights"],
        "train_days": len(train_df),
        "test_days": len(test_df),
    }


def run_monte_carlo_gbm(
    returns_df: pd.DataFrame,
    weights: Iterable[float] | Mapping[str, float],
    n_paths: int = 1000,
    n_days: int = TRADING_DAYS_PER_YEAR,
    seed: int | None = None,
    use_ledoit_wolf: bool = False,
) -> dict:
    """Simulate Cholesky-correlated GBM portfolio paths and compute VaR/CVaR."""
    if n_paths < 1 or n_days < 1:
        raise ValueError("n_paths and n_days must be positive integers.")

    clean = _clean_returns_df(returns_df, min_rows=2)
    norm_weights = normalize_weights(weights, clean.columns)
    n_assets = len(clean.columns)

    mu_daily = clean.mean().to_numpy(dtype=float)
    cov_daily = _estimate_covariance(clean, use_ledoit_wolf=use_ledoit_wolf, annualize=False)
    chol = _make_psd_cholesky(cov_daily)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_days, n_assets))
    correlated_shocks = z @ chol.T
    drift = mu_daily - 0.5 * np.diag(cov_daily)

    cum_log_rets = np.cumsum(drift + correlated_shocks, axis=1)
    portfolio_wealth = np.exp(cum_log_rets) @ norm_weights
    portfolio_return_paths = portfolio_wealth - 1.0

    percentile_paths = {
        "p5": np.percentile(portfolio_return_paths, 5, axis=0),
        "p50": np.percentile(portfolio_return_paths, 50, axis=0),
        "p95": np.percentile(portfolio_return_paths, 95, axis=0),
    }

    terminal_returns = portfolio_return_paths[:, -1]
    var_95 = float(np.percentile(terminal_returns, 5))
    tail_losses = terminal_returns[terminal_returns <= var_95]
    cvar_95 = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var_95

    return {
        "days": np.arange(1, n_days + 1),
        "n_paths": int(n_paths),
        "n_days": int(n_days),
        "percentile_paths": percentile_paths,
        "terminal_returns": terminal_returns,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "expected_terminal_return": float(np.mean(terminal_returns)),
        "median_terminal_return": float(np.median(terminal_returns)),
    }


def compute_pca_decomposition(
    returns_df: pd.DataFrame,
    standardize: bool = True,
) -> dict:
    """Compute PCA explained variance ratios and component loadings across assets."""
    clean = _clean_returns_df(returns_df, min_rows=2)
    assets = [str(c) for c in clean.columns]
    matrix = clean.to_numpy(dtype=float)

    if standardize:
        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=1)
        safe_stds = np.where(stds > 1e-12, stds, 1.0)
        matrix = (matrix - means) / safe_stds

    pca = PCA()
    pca.fit(matrix)

    explained = np.asarray(pca.explained_variance_ratio_, dtype=float)
    labels = [f"PC{i + 1}" for i in range(len(explained))]
    loadings_df = pd.DataFrame(pca.components_, index=labels, columns=assets)

    return {
        "assets": assets,
        "explained_variance_ratio": explained,
        "cumulative_variance_ratio": np.cumsum(explained),
        "component_labels": labels,
        "loadings": loadings_df,
        "top_component_loadings": {a: float(v) for a, v in loadings_df.iloc[0].items()},
    }


def _evaluate_window_performance(window_vals: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Return (total_return, peak_to_trough_drawdown) over a return window."""
    port_rets = window_vals @ weights
    wealth = np.cumprod(1.0 + port_rets)
    total_return = float(wealth[-1] - 1.0)
    wealth_with_start = np.concatenate(([1.0], wealth))
    running_max = np.maximum.accumulate(wealth_with_start)[1:]
    drawdowns = (wealth / running_max) - 1.0
    max_drawdown = float(np.min(drawdowns))
    return total_return, max_drawdown


def run_stress_tests(
    returns_df: pd.DataFrame,
    current_weights: Iterable[float] | Mapping[str, float],
    max_sharpe_weights: Iterable[float] | Mapping[str, float],
    scenarios: Mapping[str, tuple[str, str]] | None = None,
) -> list[dict]:
    """Evaluate current vs. Max Sharpe weights over historical shock windows covered by data."""
    clean = _clean_returns_df(returns_df, min_rows=2)
    curr_w = normalize_weights(current_weights, clean.columns)
    opt_w = normalize_weights(max_sharpe_weights, clean.columns)

    active_scenarios = scenarios if scenarios is not None else STRESS_SCENARIOS
    min_date = clean.index.min()
    max_date = clean.index.max()

    results: list[dict] = []
    for name, (start_str, end_str) in active_scenarios.items():
        start_ts = pd.Timestamp(start_str)
        end_ts = pd.Timestamp(end_str)
        if min_date > start_ts + pd.Timedelta(days=3) or max_date < end_ts - pd.Timedelta(days=3):
            continue

        window_df = clean.loc[(clean.index >= start_ts) & (clean.index <= end_ts)]
        if len(window_df) < 2:
            continue

        window_vals = window_df.to_numpy(dtype=float)
        curr_ret, curr_dd = _evaluate_window_performance(window_vals, curr_w)
        opt_ret, opt_dd = _evaluate_window_performance(window_vals, opt_w)

        results.append(
            {
                "scenario": name,
                "start_date": start_str,
                "end_date": end_str,
                "trading_days": len(window_df),
                "current_total_return": curr_ret,
                "current_max_drawdown": curr_dd,
                "max_sharpe_total_return": opt_ret,
                "max_sharpe_max_drawdown": opt_dd,
            }
        )

    return results
