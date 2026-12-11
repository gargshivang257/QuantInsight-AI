from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

TRADING_DAYS_PER_YEAR = 252
MIN_HISTORY_DAYS = 60
STALE_DATA_THRESHOLD_DAYS = 4
CALENDAR_DROP_WARNING_PCT = 5.0
BENCHMARK_OPTIONS: dict[str, dict[str, object]] = {
    "SPY": {"label": "SPY (S&P 500)", "market": "US", "default_rf": 0.04},
    "QQQ": {"label": "QQQ (NASDAQ 100)", "market": "US", "default_rf": 0.04},
    "^NSEI": {"label": "^NSEI (NIFTY 50)", "market": "IN", "default_rf": 0.065},
}
STRESS_SCENARIOS: dict[str, tuple[str, str]] = {
    "2020 COVID Crash": ("2020-02-19", "2020-03-23"),
    "2022 Rate-Hike Drawdown": ("2022-01-03", "2022-10-12"),
}


def get_default_risk_free_rate(benchmark: str) -> float:
    """Return the default annual risk-free rate for a selectable benchmark."""
    key = benchmark.strip().upper()
    entry = BENCHMARK_OPTIONS.get(key)
    if entry is not None:
        return float(entry["default_rf"])
    return 0.065 if key == "^NSEI" else 0.04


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
    if isinstance(out.index, pd.DatetimeIndex):
        idx = out.index
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        out.index = idx.normalize()
    elif len(out.index) > 0 and not pd.api.types.is_numeric_dtype(out.index):
        parsed = pd.to_datetime(out.index, errors="coerce")
        if isinstance(parsed, pd.DatetimeIndex):
            if parsed.tz is not None:
                parsed = parsed.tz_localize(None)
            out.index = parsed.normalize()
            out = out.loc[pd.notna(out.index)]
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def _normalize_calendar_index(obj: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Strip exchange timezones and normalize timestamps to midnight calendar dates."""
    out = obj.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        idx = out.index
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        out.index = idx.normalize()
    elif len(out.index) > 0 and not pd.api.types.is_numeric_dtype(out.index):
        parsed = pd.to_datetime(out.index, errors="coerce")
        if isinstance(parsed, pd.DatetimeIndex):
            if parsed.tz is not None:
                parsed = parsed.tz_localize(None)
            out.index = parsed.normalize()
    out = out.loc[pd.notna(out.index)]
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def extract_close_series(prices: pd.Series | pd.DataFrame) -> pd.Series:
    """Extract a clean, sorted, normalized, tz-naive positive Close price Series."""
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
    out = out[np.isfinite(out) & (out > 0.0)]
    return _normalize_calendar_index(out)


def compute_rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's EMA-based RSI with zero-loss / flat-series guards."""
    if period < 1:
        raise ValueError("RSI period must be >= 1.")
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_loss_zero = (avg_loss == 0.0) & (avg_gain > 0.0)
    return rsi.mask(only_loss_zero, 100.0).mask(both_zero, 50.0)


def _coerce_close_series(ticker: str, data: pd.Series | pd.DataFrame) -> pd.Series:
    """Extract a numeric Close price series from a Series or OHLCV DataFrame."""
    if isinstance(data, pd.DataFrame):
        if data.empty:
            return pd.Series(dtype=float, name=ticker)
        if "Close" in data.columns:
            series = data["Close"]
        elif data.shape[1] == 1:
            series = data.iloc[:, 0]
        else:
            raise ValueError(f"DataFrame for '{ticker}' must contain a 'Close' column.")
    elif isinstance(data, pd.Series):
        series = data
    else:
        raise TypeError(f"Unsupported price container for '{ticker}': {type(data).__name__}")

    normalized = _normalize_calendar_index(series)
    numeric = pd.to_numeric(normalized, errors="coerce")
    numeric.name = str(ticker)
    return numeric


def validate_and_align_prices(
    prices_input: Mapping[str, pd.Series | pd.DataFrame] | pd.DataFrame,
    method: str = "inner",
    reference_date: pd.Timestamp | datetime | date | str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Align multi-market price series on calendar dates and return a data_quality report.

    Args:
        prices_input: Mapping of ticker -> Close Series/OHLCV DataFrame, or a wide price DataFrame.
        method: Alignment strategy ('inner' for strict common-date join, 'ffill' for forward-fill).
        reference_date: Reference calendar date for staleness checks (defaults to today).

    Returns:
        Tuple of (aligned_prices_df, data_quality_dict).
    """
    method_norm = method.strip().lower()
    if method_norm not in ("inner", "ffill", "forward_fill"):
        raise ValueError(f"Unsupported alignment method '{method}'. Use 'inner' or 'ffill'.")

    if reference_date is not None:
        ref_ts = pd.Timestamp(reference_date)
    else:
        ref_ts = pd.Timestamp.today()
    if ref_ts.tzinfo is not None:
        ref_ts = ref_ts.tz_localize(None)
    ref_ts = ref_ts.normalize()

    warnings: list[str] = []
    missing_data_pct: dict[str, float] = {}
    stale_tickers: dict[str, int] = {}

    if isinstance(prices_input, pd.DataFrame):
        if prices_input.empty:
            return pd.DataFrame(), {
                "aligned_rows": 0,
                "total_union_rows": 0,
                "dropped_dates_count": 0,
                "dropped_pct": 0.0,
                "missing_data_pct": {},
                "date_range": None,
                "method": method_norm,
                "warnings": ["No price data available to align."],
                "stale_tickers": {},
            }
        close_df = _extract_close_prices(prices_input)
        series_map = {str(col): close_df[col] for col in close_df.columns}
    elif isinstance(prices_input, Mapping):
        series_map = {str(k): v for k, v in prices_input.items()}
    else:
        raise TypeError("prices_input must be a DataFrame or mapping of ticker to Series/DataFrame.")

    if not series_map:
        return pd.DataFrame(), {
            "aligned_rows": 0,
            "total_union_rows": 0,
            "dropped_dates_count": 0,
            "dropped_pct": 0.0,
            "missing_data_pct": {},
            "date_range": None,
            "method": method_norm,
            "warnings": ["No price data available to align."],
            "stale_tickers": {},
        }

    valid_series: dict[str, pd.Series] = {}
    for ticker, raw_obj in series_map.items():
        if raw_obj is None:
            missing_data_pct[ticker] = 100.0
            warnings.append(f"No historical price data available for {ticker}.")
            continue
        coerced = _coerce_close_series(ticker, raw_obj)
        if coerced.dropna().empty:
            missing_data_pct[ticker] = 100.0
            warnings.append(f"No historical price observations available for {ticker}.")
            continue
        valid_series[ticker] = coerced

    if not valid_series:
        return pd.DataFrame(), {
            "aligned_rows": 0,
            "total_union_rows": 0,
            "dropped_dates_count": 0,
            "dropped_pct": 0.0,
            "missing_data_pct": missing_data_pct,
            "date_range": None,
            "method": method_norm,
            "warnings": warnings or ["No valid price observations across selected tickers."],
            "stale_tickers": {},
        }

    outer_df = pd.concat(valid_series.values(), axis=1, join="outer", sort=True).sort_index()
    total_union_rows = len(outer_df)

    for ticker in valid_series:
        col_series = outer_df[ticker]
        miss_cnt = int(col_series.isna().sum())
        missing_data_pct[ticker] = (
            round((miss_cnt / total_union_rows) * 100.0, 2) if total_union_rows > 0 else 0.0
        )
        non_null = col_series.dropna()
        if not non_null.empty:
            last_dt = pd.Timestamp(non_null.index.max()).normalize()
            age_days = int((ref_ts - last_dt).days)
            if age_days > STALE_DATA_THRESHOLD_DAYS:
                stale_tickers[ticker] = age_days
                warnings.append(
                    f"Stale price data for {ticker}: latest observation is "
                    f"{last_dt.strftime('%Y-%m-%d')} ({age_days} calendar days old, "
                    f">{STALE_DATA_THRESHOLD_DAYS} days)."
                )

    if method_norm == "inner":
        aligned_df = outer_df.dropna(how="any").sort_index()
    else:
        aligned_df = outer_df.ffill().dropna(how="any").sort_index()

    aligned_rows = len(aligned_df)
    dropped_dates_count = total_union_rows - aligned_rows
    dropped_pct = (
        round((dropped_dates_count / total_union_rows) * 100.0, 2)
        if total_union_rows > 0
        else 0.0
    )

    if method_norm == "inner" and dropped_pct > CALENDAR_DROP_WARNING_PCT:
        warnings.append(
            f"Misaligned trading calendars: dropped {dropped_dates_count} of "
            f"{total_union_rows} dates ({dropped_pct:.2f}% > {CALENDAR_DROP_WARNING_PCT:.1f}%) "
            "due to holiday/timezone or listing-date mismatches."
        )
    elif method_norm in ("ffill", "forward_fill"):
        high_missing = [
            f"{t} ({pct:.1f}%)"
            for t, pct in missing_data_pct.items()
            if pct > CALENDAR_DROP_WARNING_PCT
        ]
        if high_missing:
            warnings.append(
                "Forward-fill applied across misaligned trading calendars; "
                f"raw missing dates >{CALENDAR_DROP_WARNING_PCT:.1f}%: {', '.join(high_missing)}."
            )
        elif dropped_pct > CALENDAR_DROP_WARNING_PCT:
            warnings.append(
                f"Dropped {dropped_dates_count} leading unaligned dates ({dropped_pct:.2f}%) "
                "prior to common start date."
            )

    if aligned_rows == 0 and total_union_rows > 0:
        warnings.append("No overlapping trading dates remain after calendar alignment.")

    date_range = (
        (
            pd.Timestamp(aligned_df.index.min()).strftime("%Y-%m-%d"),
            pd.Timestamp(aligned_df.index.max()).strftime("%Y-%m-%d"),
        )
        if not aligned_df.empty
        else None
    )

    data_quality = {
        "aligned_rows": aligned_rows,
        "total_union_rows": total_union_rows,
        "dropped_dates_count": dropped_dates_count,
        "dropped_pct": dropped_pct,
        "missing_data_pct": missing_data_pct,
        "date_range": date_range,
        "method": method_norm,
        "warnings": warnings,
        "stale_tickers": stale_tickers,
    }
    return aligned_df, data_quality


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

    close_df = _normalize_calendar_index(close_df)
    close_df = close_df.apply(pd.to_numeric, errors="coerce")
    close_df = close_df.where(np.isfinite(close_df) & (close_df > 0.0))
    aligned = close_df.sort_index().dropna(how="any")
    if len(aligned) < 2:
        return pd.DataFrame(columns=aligned.columns)

    returns = aligned.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="any")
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
    risk_free_rate: float | None = None,
) -> dict:

    if returns_df.empty:
        raise ValueError("returns_df is empty.")

    effective_rf = float(risk_free_rate if risk_free_rate is not None else rf_rate)
    clean_returns = _normalize_calendar_index(returns_df)
    clean_returns = clean_returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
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

    cum_wealth = (1.0 + port_returns).clip(lower=0.0).cumprod()
    cumulative_returns = cum_wealth - 1.0

    total_wealth = float(cum_wealth.iloc[-1])
    if n_days > 0:
        if total_wealth > 0:
            annualized_return = float(total_wealth ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)
        else:
            annualized_return = -1.0
    else:
        annualized_return = 0.0

    arithmetic_annualized_return = (
        float(port_returns.mean() * TRADING_DAYS_PER_YEAR) if n_days > 0 else 0.0
    )

    if n_days > 1:
        annualized_vol = float(port_returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        annualized_vol = 0.0

    sharpe_ratio = (
        float((arithmetic_annualized_return - effective_rf) / annualized_vol)
        if annualized_vol > 0
        else 0.0
    )

    daily_rf = effective_rf / TRADING_DAYS_PER_YEAR
    downside_diff = np.minimum(port_returns.to_numpy(dtype=float) - daily_rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sortino_ratio = (
        float((annualized_return - effective_rf) / downside_dev)
        if downside_dev > 0
        else 0.0
    )

    running_max = cum_wealth.cummax()
    drawdown_vals = np.where(running_max > 0.0, (cum_wealth / running_max) - 1.0, -1.0)
    drawdown_series = pd.Series(drawdown_vals, index=cum_wealth.index, name=cum_wealth.name)
    trough_date = drawdown_series.idxmin()
    max_drawdown = float(drawdown_series.loc[trough_date])
    peak_date = cum_wealth.loc[:trough_date].idxmax()

    port_vals_all = port_returns.to_numpy(dtype=float)
    var_95 = float(np.percentile(port_vals_all, 5))
    tail_losses = port_vals_all[port_vals_all <= var_95]
    cvar_95 = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var_95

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

        bench_series = _normalize_calendar_index(pd.to_numeric(bench_series, errors="coerce")).dropna()
        bench_series = bench_series[np.isfinite(bench_series)]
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

                # Compound benchmark over its full native trading calendar from aligned start onward
                bench_native = bench_series.loc[bench_series.index >= aligned.index.min()]
                bench_native_cum = (1.0 + bench_native).clip(lower=0.0).cumprod() - 1.0
                benchmark_cumulative_returns = (
                    bench_native_cum.reindex(port_returns.index).ffill().fillna(0.0)
                )

    return {
        "annualized_return": annualized_return,
        "arithmetic_annualized_return": arithmetic_annualized_return,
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
        "cvar_95": cvar_95,
        "rf_rate": effective_rf,
        "risk_free_rate": effective_rf,
        "effective_weights": effective_weights,
        "trading_days": n_days,
        "short_history": short_history,
        "warning": warning,
    }


def _clean_returns_df(returns_df: pd.DataFrame, min_rows: int = 2) -> pd.DataFrame:
    """Normalize index, sort chronologically, drop NaNs/infs, and validate shape."""
    if returns_df.empty:
        raise ValueError("returns_df is empty.")

    clean = _normalize_calendar_index(returns_df).replace([np.inf, -np.inf], np.nan).dropna(how="any")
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


def _compute_cagr_for_weights(clean_returns: pd.DataFrame, weights: np.ndarray) -> float:
    """Compute geometric CAGR for a weight vector over clean_returns."""
    port_rets = clean_returns.to_numpy(dtype=float) @ weights
    n_days = len(port_rets)
    if n_days == 0:
        return 0.0
    wealth = float(np.prod(np.maximum(1.0 + port_rets, 0.0)))
    if wealth > 0.0:
        return float(wealth ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)
    return -1.0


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
    risk_free_rate: float | None = None,
) -> dict:
    """Compute Max Sharpe, Min Volatility, and Efficient Frontier portfolios via SLSQP."""
    if n_frontier_points < 2:
        raise ValueError("n_frontier_points must be at least 2.")

    effective_rf = float(risk_free_rate if risk_free_rate is not None else rf_rate)
    clean = _clean_returns_df(returns_df, min_rows=2)
    assets = [str(c) for c in clean.columns]
    n_assets = len(assets)

    mean_returns = clean.mean().to_numpy(dtype=float) * TRADING_DAYS_PER_YEAR
    cov_matrix = _estimate_covariance(clean, use_ledoit_wolf=use_ledoit_wolf, annualize=True)
    init_weights = np.full(n_assets, 1.0 / n_assets, dtype=float)

    min_vol_w = _solve_min_vol(cov_matrix, init_weights)
    max_sharpe_w = _solve_max_sharpe(mean_returns, cov_matrix, effective_rf, min_vol_w)

    min_ret, min_vol, min_sharpe = _portfolio_stats(min_vol_w, mean_returns, cov_matrix, effective_rf)
    max_ret_s, max_vol_s, max_sharpe_s = _portfolio_stats(
        max_sharpe_w, mean_returns, cov_matrix, effective_rf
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
            f_ret, f_vol, f_sharpe = _portfolio_stats(fw, mean_returns, cov_matrix, effective_rf)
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
        "rf_rate": effective_rf,
        "risk_free_rate": effective_rf,
        "max_sharpe": {
            "weights": {a: float(w) for a, w in zip(assets, max_sharpe_w)},
            "return": max_ret_s,
            "cagr": _compute_cagr_for_weights(clean, max_sharpe_w),
            "volatility": max_vol_s,
            "sharpe": max_sharpe_s,
        },
        "min_volatility": {
            "weights": {a: float(w) for a, w in zip(assets, min_vol_w)},
            "return": min_ret,
            "cagr": _compute_cagr_for_weights(clean, min_vol_w),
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
    risk_free_rate: float | None = None,
) -> dict:
    """Compare out-of-sample annualized volatility: sample cov vs. Ledoit-Wolf on a split."""
    if not 0.0 < split_ratio < 1.0:
        raise ValueError("split_ratio must be strictly between 0 and 1.")

    effective_rf = float(risk_free_rate if risk_free_rate is not None else rf_rate)
    clean = _clean_returns_df(returns_df, min_rows=4)
    split_idx = int(len(clean) * split_ratio)
    if split_idx < 2 or (len(clean) - split_idx) < 2:
        raise ValueError("Not enough rows for chronological train/test split.")

    train_df = clean.iloc[:split_idx]
    test_df = clean.iloc[split_idx:]
    assets = [str(c) for c in clean.columns]

    sample_opt = optimize_portfolio(
        train_df,
        rf_rate=effective_rf,
        use_ledoit_wolf=False,
        n_frontier_points=2,
    )
    lw_opt = optimize_portfolio(
        train_df,
        rf_rate=effective_rf,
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
