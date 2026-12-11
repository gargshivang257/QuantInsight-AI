from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
MIN_HISTORY_DAYS = 60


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
