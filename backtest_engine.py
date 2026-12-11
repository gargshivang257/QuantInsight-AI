from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
DEFAULT_INITIAL_CAPITAL = 10_000.0
DEFAULT_RF_RATE = 0.04


def _normalize_timestamp_index(obj: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Strip timezones, normalize timestamps to midnight, sort, and deduplicate."""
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
    out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def _extract_close_series(prices: pd.Series | pd.DataFrame) -> pd.Series:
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
    return _normalize_timestamp_index(out)


def compute_rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's EMA-based RSI matching tools.py (QW-5)."""
    if period < 1:
        raise ValueError("RSI period must be >= 1.")
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0, RSI is 100.0; when both == 0, RSI is 50.0
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_loss_zero = (avg_loss == 0.0) & (avg_gain > 0.0)
    rsi = rsi.mask(only_loss_zero, 100.0).mask(both_zero, 50.0)
    return rsi


def _generate_sma_signal(close: pd.Series, fast_window: int, slow_window: int) -> pd.Series:
    """Generate unshifted long-only (1.0 / 0.0) signal for SMA Crossover."""
    if fast_window < 1 or slow_window < 2:
        raise ValueError("SMA windows must be positive (fast_window >= 1, slow_window >= 2).")
    if fast_window >= slow_window:
        raise ValueError(
            f"fast_window ({fast_window}) must be strictly less than slow_window ({slow_window})."
        )

    fast_sma = close.rolling(window=fast_window, min_periods=fast_window).mean()
    slow_sma = close.rolling(window=slow_window, min_periods=slow_window).mean()

    valid = fast_sma.notna() & slow_sma.notna()
    signal = pd.Series(0.0, index=close.index, dtype=float)
    signal[valid & (fast_sma > slow_sma)] = 1.0
    return signal


def _generate_rsi_signal(
    close: pd.Series,
    rsi_period: int,
    oversold: float,
    overbought: float,
) -> pd.Series:
    """Generate unshifted long-only (1.0 / 0.0) signal for RSI Mean Reversion."""
    if rsi_period < 2:
        raise ValueError("rsi_period must be >= 2.")
    if not (0.0 <= oversold < overbought <= 100.0):
        raise ValueError(
            f"RSI thresholds must satisfy 0 <= oversold ({oversold}) < overbought ({overbought}) <= 100."
        )

    rsi = compute_rsi_wilder(close, period=rsi_period)
    raw = pd.Series(np.nan, index=close.index, dtype=float)
    raw[rsi <= oversold] = 1.0
    raw[rsi >= overbought] = 0.0
    return raw.ffill().fillna(0.0)


def _compute_metrics(
    equity: pd.Series,
    daily_returns: pd.Series,
    num_trades: int,
    win_rate_pct: float,
    initial_capital: float,
    rf_rate: float,
) -> dict:
    """Compute standardized performance metrics from an equity curve and daily returns."""
    n_return_days = max(len(daily_returns) - 1, 0)
    final_equity = float(equity.iloc[-1]) if not equity.empty else initial_capital
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0

    if n_return_days > 0:
        if final_equity > 0:
            cagr = (final_equity / initial_capital) ** (TRADING_DAYS_PER_YEAR / n_return_days) - 1.0
        else:
            cagr = -1.0
    else:
        cagr = 0.0

    active_rets = daily_returns.iloc[1:] if len(daily_returns) > 1 else pd.Series(dtype=float)
    active_rets = active_rets[np.isfinite(active_rets)]
    if len(active_rets) > 1:
        ann_vol = float(active_rets.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        ann_vol = 0.0

    sharpe = float((cagr - rf_rate) / ann_vol) if ann_vol > 0 else 0.0

    if not equity.empty:
        running_max = equity.cummax()
        drawdown = (equity / running_max) - 1.0
        max_dd_pct = float(drawdown.min() * 100.0)
    else:
        max_dd_pct = 0.0

    return {
        "total_return_pct": float(total_return_pct),
        "cagr_pct": float(cagr * 100.0),
        "annualized_vol_pct": float(ann_vol * 100.0),
        "sharpe_ratio": float(sharpe),
        "max_drawdown_pct": float(max_dd_pct),
        "num_trades": int(num_trades),
        "win_rate_pct": float(win_rate_pct),
    }


def _extract_trade_log(
    close: pd.Series,
    position: pd.Series,
    cost_rate: float,
) -> pd.DataFrame:
    """Extract discrete long-only trades from the executed (shifted) position series."""
    columns = ["Entry Date", "Exit Date", "Entry Price", "Exit Price", "Return %"]
    if len(close) < 2:
        return pd.DataFrame(columns=columns)

    pos_vals = position.to_numpy(dtype=float)
    prev_pos = np.concatenate(([0.0], pos_vals[:-1]))
    entries = np.where((pos_vals == 1.0) & (prev_pos == 0.0))[0]
    exits = np.where((pos_vals == 0.0) & (prev_pos == 1.0))[0]

    if len(entries) == 0:
        return pd.DataFrame(columns=columns)

    trades = []
    dates = close.index
    prices = close.to_numpy(dtype=float)

    for entry_idx in entries:
        # Position becomes 1.0 on entry_idx, earning close[entry_idx] / close[entry_idx - 1] - 1.
        # Entry execution price is the prior bar's close (or entry_idx close if entry_idx == 0).
        exec_entry_idx = max(entry_idx - 1, 0)
        later_exits = exits[exits > entry_idx]
        if len(later_exits) > 0:
            exit_idx = int(later_exits[0])
            exec_exit_idx = max(exit_idx - 1, entry_idx)
            cost_count = 2.0
        else:
            # Open position closed mark-to-market at the final bar
            exec_exit_idx = len(close) - 1
            cost_count = 1.0

        entry_price = float(prices[exec_entry_idx])
        exit_price = float(prices[exec_exit_idx])
        gross_ret = (exit_price / entry_price) - 1.0 if entry_price > 0 else 0.0
        net_ret_pct = (gross_ret - cost_count * cost_rate) * 100.0

        trades.append(
            {
                "Entry Date": dates[exec_entry_idx],
                "Exit Date": dates[exec_exit_idx],
                "Entry Price": round(entry_price, 4),
                "Exit Price": round(exit_price, 4),
                "Return %": round(net_ret_pct, 2),
            }
        )

    return pd.DataFrame(trades, columns=columns)


def _align_stress_series(
    regime_stress_prob: pd.Series,
    target_index: pd.Index,
) -> pd.Series:
    """Align causal stress probability series to close index with normalized tz-naive timestamps."""
    if not isinstance(regime_stress_prob, pd.Series):
        raise TypeError("regime_stress_prob must be a pandas Series or None.")
    stress = pd.to_numeric(regime_stress_prob, errors="coerce").astype(float).copy()
    stress = _normalize_timestamp_index(stress)
    return stress.reindex(target_index)


def _compute_backtest_leg(
    close: pd.Series,
    position: pd.Series,
    daily_returns: pd.Series,
    cost_rate: float,
    initial_capital: float,
    rf_rate: float,
) -> tuple[pd.Series, pd.DataFrame, dict]:
    """Compute equity curve, trade log, and metrics for a given shifted position series."""
    turnover = position.diff().abs().fillna(position.abs())
    strategy_net_returns = (position * daily_returns) - (turnover * cost_rate)
    strategy_net_returns = strategy_net_returns.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    strategy_net_returns.iloc[0] = 0.0

    equity = initial_capital * (1.0 + strategy_net_returns).clip(lower=0.0).cumprod()
    trade_log = _extract_trade_log(close, position, cost_rate)
    num_trades = len(trade_log)
    win_rate_pct = (
        float((trade_log["Return %"] > 0).mean() * 100.0) if num_trades > 0 else 0.0
    )
    metrics = _compute_metrics(
        equity,
        strategy_net_returns,
        num_trades,
        win_rate_pct,
        initial_capital,
        rf_rate,
    )
    return equity, trade_log, metrics


def run_strategy_backtest(
    prices: pd.Series | pd.DataFrame,
    strategy: str = "SMA Crossover",
    fast_window: int = 20,
    slow_window: int = 50,
    rsi_period: int = 14,
    oversold: float = 30.0,
    overbought: float = 70.0,
    transaction_cost_bps: float = 10.0,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    rf_rate: float = DEFAULT_RF_RATE,
    regime_stress_prob: pd.Series | None = None,
    stress_threshold: float = 0.6,
) -> dict:
    """Run a vectorized long-only backtest with strict 1-day anti-lookahead shift.

    Args:
        prices: Close price Series or OHLCV DataFrame (uses 'Close' column).
        strategy: 'SMA Crossover' or 'RSI Mean Reversion'.
        fast_window: Fast SMA lookback window (must be < slow_window).
        slow_window: Slow SMA lookback window.
        rsi_period: Wilder RSI lookback period.
        oversold: RSI threshold to enter long (<= oversold).
        overbought: RSI threshold to exit to cash (>= overbought).
        transaction_cost_bps: One-way transaction cost/slippage in basis points per turnover.
        initial_capital: Starting portfolio value (default $10,000).
        rf_rate: Annualized risk-free rate for Sharpe calculation.
        regime_stress_prob: Optional causal stress-state probability Series (0..1). When provided,
            moves position to cash (0.0) whenever ``shift(1)`` stress probability exceeds
            ``stress_threshold``.
        stress_threshold: Probability threshold in [0, 1] above which the regime filter exits
            to cash (default 0.6).

    Returns:
        Dict with equity curves, strategy & buy-and-hold metrics, trade log DataFrame,
        signals, regime filter comparison metrics, and any data-length warning.
    """
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps cannot be negative.")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive.")
    if not 0.0 <= stress_threshold <= 1.0:
        raise ValueError("stress_threshold must be between 0.0 and 1.0.")

    strategy_key = strategy.strip().lower()
    if strategy_key in ("sma", "sma crossover", "sma_crossover"):
        strategy_name = "SMA Crossover"
    elif strategy_key in ("rsi", "rsi mean reversion", "rsi_mean_reversion"):
        strategy_name = "RSI Mean Reversion"
    else:
        raise ValueError(
            f"Unsupported strategy '{strategy}'. Choose 'SMA Crossover' or 'RSI Mean Reversion'."
        )

    close = _extract_close_series(prices)

    # Validate strategy parameters upfront even if history is short
    if strategy_name == "SMA Crossover":
        signal = _generate_sma_signal(close, fast_window=fast_window, slow_window=slow_window)
        min_required = slow_window + 1
    else:
        signal = _generate_rsi_signal(
            close, rsi_period=rsi_period, oversold=oversold, overbought=overbought
        )
        min_required = rsi_period + 1

    if len(close) < 2:
        empty_log = pd.DataFrame(
            columns=["Entry Date", "Exit Date", "Entry Price", "Exit Price", "Return %"]
        )
        flat_eq = pd.Series(
            [initial_capital] * len(close), index=close.index, dtype=float
        )
        zero_metrics = _compute_metrics(flat_eq, pd.Series(dtype=float), 0, 0.0, initial_capital, rf_rate)
        return {
            "strategy": strategy_name,
            "strategy_equity": flat_eq,
            "buy_hold_equity": flat_eq.copy(),
            "strategy_metrics": zero_metrics,
            "buy_hold_metrics": zero_metrics.copy(),
            "trade_log": empty_log,
            "signal": signal,
            "position": signal,
            "unfiltered_position": signal,
            "unfiltered_equity": flat_eq.copy(),
            "unfiltered_metrics": zero_metrics.copy(),
            "regime_filter_active": regime_stress_prob is not None,
            "unfiltered_max_drawdown": 0.0,
            "filtered_max_drawdown": 0.0,
            "drawdown_reduction_pct": 0.0,
            "warning": "Insufficient price history (need at least 2 trading days).",
        }

    warning = None
    if len(close) < min_required:
        warning = (
            f"Short price history ({len(close)} trading days < {min_required} required for "
            f"{strategy_name} warmup); strategy may generate zero trades."
        )

    # Strict anti-lookahead rule: today's signal executes on tomorrow's return
    unfiltered_position = signal.shift(1).fillna(0.0)
    daily_returns = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    daily_returns.iloc[0] = 0.0
    cost_rate = transaction_cost_bps / 10_000.0

    unfiltered_equity, unfiltered_trade_log, unfiltered_metrics = _compute_backtest_leg(
        close=close,
        position=unfiltered_position,
        daily_returns=daily_returns,
        cost_rate=cost_rate,
        initial_capital=initial_capital,
        rf_rate=rf_rate,
    )

    if regime_stress_prob is not None:
        aligned_stress = _align_stress_series(regime_stress_prob, close.index)
        if aligned_stress.notna().sum() == 0:
            stress_warn = (
                "Regime stress series had zero overlapping non-null dates with price history; "
                "regime filter remained inactive."
            )
            warnings.warn(stress_warn, UserWarning, stacklevel=2)
            warning = f"{warning} {stress_warn}".strip() if warning else stress_warn
        lagged_stress = aligned_stress.shift(1).fillna(0.0)
        position = unfiltered_position.where(lagged_stress <= stress_threshold, 0.0)
        strategy_equity, trade_log, strategy_metrics = _compute_backtest_leg(
            close=close,
            position=position,
            daily_returns=daily_returns,
            cost_rate=cost_rate,
            initial_capital=initial_capital,
            rf_rate=rf_rate,
        )
        regime_filter_active = True
    else:
        position = unfiltered_position
        strategy_equity = unfiltered_equity
        trade_log = unfiltered_trade_log
        strategy_metrics = unfiltered_metrics
        regime_filter_active = False

    unfiltered_max_dd = float(unfiltered_metrics["max_drawdown_pct"])
    filtered_max_dd = float(strategy_metrics["max_drawdown_pct"])
    unfiltered_dd_abs = abs(unfiltered_max_dd)
    filtered_dd_abs = abs(filtered_max_dd)
    drawdown_reduction_pct = (
        ((unfiltered_dd_abs - filtered_dd_abs) / unfiltered_dd_abs) * 100.0
        if regime_filter_active and unfiltered_dd_abs > 1e-12
        else 0.0
    )

    buy_hold_equity = initial_capital * (1.0 + daily_returns).cumprod()
    bh_total_ret = (float(buy_hold_equity.iloc[-1]) / initial_capital - 1.0) * 100.0
    buy_hold_metrics = _compute_metrics(
        buy_hold_equity,
        daily_returns,
        num_trades=1,
        win_rate_pct=100.0 if bh_total_ret > 0 else 0.0,
        initial_capital=initial_capital,
        rf_rate=rf_rate,
    )

    return {
        "strategy": strategy_name,
        "strategy_equity": strategy_equity,
        "buy_hold_equity": buy_hold_equity,
        "strategy_metrics": strategy_metrics,
        "buy_hold_metrics": buy_hold_metrics,
        "trade_log": trade_log,
        "signal": signal,
        "position": position,
        "unfiltered_position": unfiltered_position,
        "unfiltered_equity": unfiltered_equity,
        "unfiltered_metrics": unfiltered_metrics,
        "regime_filter_active": regime_filter_active,
        "unfiltered_max_drawdown": unfiltered_max_dd,
        "filtered_max_drawdown": filtered_max_dd,
        "drawdown_reduction_pct": float(drawdown_reduction_pct),
        "warning": warning,
    }


run_backtest = run_strategy_backtest
