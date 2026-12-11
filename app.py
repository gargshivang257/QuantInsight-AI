

from dotenv import load_dotenv

load_dotenv()

import html
import time
from datetime import datetime
from datetime import time as dtime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objs as go
import streamlit as st

from agent import run_portfolio_analysis, run_quant_agent
from backtest_engine import run_strategy_backtest
from ml_engine import REGIME_COLORS, fit_hmm_regimes, forecast_volatility_mlp
from quant_engine import (
    BENCHMARK_OPTIONS,
    CALENDAR_DROP_WARNING_PCT,
    TRADING_DAYS_PER_YEAR,
    compare_covariance_oos_volatility,
    compute_correlation_matrix,
    compute_pca_decomposition,
    compute_portfolio_metrics,
    compute_returns,
    get_default_risk_free_rate,
    normalize_weights,
    optimize_portfolio,
    run_monte_carlo_gbm,
    run_stress_tests,
    validate_and_align_prices,
)
from report_generator import generate_tearsheet_html, generate_tearsheet_markdown
from tools import (
    get_benchmark_history,
    get_news,
    get_news_items,
    get_stock_history,
    get_stock_metrics,
)

INSTITUTIONAL_PALETTE = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]

UI_REGIME_COLORS: dict[str, tuple[str, str]] = {
    "Low-Vol": ("#10B981", "16, 185, 129"),
    "Normal": ("#F59E0B", "245, 158, 11"),
    "High-Vol Stress": ("#EF4444", "239, 68, 68"),
}

PORTFOLIO_PRESETS: dict[str, dict[str, object]] = {
    "US Tech Core": {
        "tickers": ["AAPL", "MSFT", "NVDA", "GOOGL"],
        "weights": {"AAPL": 30.0, "MSFT": 25.0, "NVDA": 25.0, "GOOGL": 20.0},
        "benchmark": "SPY",
    },
    "NIFTY 50 Leaders": {
        "tickers": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"],
        "weights": {"RELIANCE.NS": 30.0, "TCS.NS": 25.0, "HDFCBANK.NS": 25.0, "INFY.NS": 20.0},
        "benchmark": "^NSEI",
    },
    "Global Diversified": {
        "tickers": ["SPY", "QQQ", "GLD", "TLT"],
        "weights": {"SPY": 40.0, "QQQ": 25.0, "GLD": 15.0, "TLT": 20.0},
        "benchmark": "SPY",
    },
}

st.set_page_config(
    page_title="QuantInsight-AI | Institutional Terminal",
    layout="wide",
    initial_sidebar_state="expanded",
)

_TERMINAL_CSS = "\n".join(
    line.strip()
    for line in """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {
    background-color: #0B0E14;
    color: #E5E7EB;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 2.25rem !important;
    max-width: 100%;
}
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.stDeployButton, [data-testid="stDeployButton"], .stAppDeployButton { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"],
[data-testid="stDataFrame"],
.mono-num {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
}
.terminal-header {
    background: #111622;
    border: 1px solid #1F2937;
    border-radius: 6px;
    padding: 12px 18px;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
}
.terminal-brand {
    display: flex;
    align-items: baseline;
    gap: 12px;
}
.terminal-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #F9FAFB;
    margin: 0;
}
.terminal-subtitle {
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6B7280;
}
.terminal-meta {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}
.meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 4px;
    background: #0B0E14;
    border: 1px solid #1F2937;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    font-weight: 500;
    color: #D1D5DB;
}
.meta-pill-label {
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
@keyframes pulse-emerald {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65); }
    70% { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}
@keyframes pulse-amber {
    0% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.65); }
    70% { box-shadow: 0 0 0 6px rgba(245, 158, 11, 0); }
    100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0); }
}
@keyframes pulse-crimson {
    0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.65); }
    70% { box-shadow: 0 0 0 6px rgba(239, 68, 68, 0); }
    100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
}
@keyframes pulse-blue {
    0% { box-shadow: 0 0 0 0 rgba(59, 130, 246, 0.65); }
    70% { box-shadow: 0 0 0 6px rgba(59, 130, 246, 0); }
    100% { box-shadow: 0 0 0 0 rgba(59, 130, 246, 0); }
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 10px;
    border-radius: 4px;
    background: #0B0E14;
    border: 1px solid #1F2937;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.pulse-emerald { animation: pulse-emerald 2s infinite; }
.pulse-amber { animation: pulse-amber 2s infinite; }
.pulse-crimson { animation: pulse-crimson 2s infinite; }
.pulse-blue { animation: pulse-blue 2s infinite; }
.ticker-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 16px;
}
.ticker-pill {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: #111622;
    border: 1px solid #1F2937;
    border-radius: 6px;
    padding: 7px 12px;
    transition: border-color 0.18s ease, transform 0.18s ease;
}
.ticker-pill:hover {
    border-color: #3B82F6;
    transform: translateY(-1px);
}
.ticker-symbol {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 700;
    color: #F3F4F6;
    letter-spacing: 0.03em;
}
.ticker-price {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    font-weight: 500;
    color: #D1D5DB;
}
.ticker-chg {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 4px;
}
.ticker-chg-pos {
    color: #10B981;
    background: rgba(16, 185, 129, 0.12);
}
.ticker-chg-neg {
    color: #EF4444;
    background: rgba(239, 68, 68, 0.12);
}
.ticker-chg-na {
    color: #9CA3AF;
    background: rgba(156, 163, 175, 0.10);
}
div[data-testid="stMetric"] {
    background: #111622;
    border: 1px solid #1F2937;
    border-radius: 6px;
    padding: 14px 16px;
    transition: all 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    border-color: #3B82F6;
    transform: translateY(-2px);
    box-shadow: 0 4px 16px rgba(59, 130, 246, 0.10);
}
div[data-testid="stMetricLabel"] p,
div[data-testid="stMetricLabel"] {
    font-size: 11px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #9CA3AF !important;
}
div[data-testid="stMetricValue"] {
    font-size: 1.4rem !important;
    font-weight: 600 !important;
    color: #F9FAFB !important;
}
div[data-testid="stMetricDelta"] {
    font-size: 12px !important;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid #1F2937;
    background-color: transparent;
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    padding: 8px 14px;
    background-color: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    color: #9CA3AF;
    font-size: 13px;
    font-weight: 500;
    letter-spacing: 0.01em;
    transition: color 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #E5E7EB;
    background-color: rgba(31, 41, 55, 0.35);
}
.stTabs [aria-selected="true"] {
    color: #F9FAFB !important;
    border-bottom: 2px solid #3B82F6 !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #3B82F6 !important;
}
section[data-testid="stSidebar"] {
    background-color: #111622;
    border-right: 1px solid #1F2937;
}
section[data-testid="stSidebar"] .stTextInput input,
section[data-testid="stSidebar"] .stNumberInput input,
.stTextInput input,
.stNumberInput input {
    background-color: #0B0E14 !important;
    border: 1px solid #1F2937 !important;
    border-radius: 6px !important;
    color: #E5E7EB !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums;
}
section[data-testid="stSidebar"] .stTextInput input:focus,
section[data-testid="stSidebar"] .stNumberInput input:focus,
.stTextInput input:focus,
.stNumberInput input:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 1px #3B82F6 !important;
}
[data-baseweb="select"] > div {
    background-color: #0B0E14 !important;
    border-color: #1F2937 !important;
    border-radius: 6px !important;
}
.stButton > button, .stDownloadButton > button {
    background-color: #161B26;
    color: #E5E7EB;
    border: 1px solid #1F2937;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.03em;
    transition: all 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #3B82F6;
    color: #F9FAFB;
    background-color: #1B2333;
}
.stButton > button[kind="primary"] {
    background-color: #3B82F6;
    border-color: #3B82F6;
    color: #FFFFFF;
    letter-spacing: 0.06em;
}
.stButton > button[kind="primary"]:hover {
    background-color: #2563EB;
    border-color: #2563EB;
}
[data-testid="stExpander"] {
    background-color: #111622;
    border: 1px solid #1F2937;
    border-radius: 6px;
}
[data-testid="stDataFrame"] {
    border: 1px solid #1F2937;
    border-radius: 6px;
    overflow: hidden;
}
.section-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6B7280;
    margin-bottom: 6px;
}
.status-low  { color: #10B981; font-weight: 600; font-family: 'JetBrains Mono', monospace; }
.status-mod  { color: #F59E0B; font-weight: 600; font-family: 'JetBrains Mono', monospace; }
.status-high { color: #EF4444; font-weight: 600; font-family: 'JetBrains Mono', monospace; }
.welcome-panel {
    background: #111622;
    border: 1px solid #1F2937;
    border-radius: 6px;
    padding: 20px 22px;
    margin-top: 8px;
}
.welcome-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-top: 14px;
}
.welcome-card {
    background: #0B0E14;
    border: 1px solid #1F2937;
    border-radius: 6px;
    padding: 12px 14px;
}
.welcome-card-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #3B82F6;
    margin-bottom: 4px;
}
.welcome-card-desc {
    font-size: 13px;
    color: #9CA3AF;
    line-height: 1.45;
}
""".splitlines()
    if line.strip()
)
st.html(f"<style>{_TERMINAL_CSS}</style>")


def style_plotly_chart(
    fig: go.Figure,
    title: str | None = None,
    show_ranges: bool = False,
    hovermode: str = "x unified",
    spikes: bool = True,
) -> go.Figure:
    """Apply institutional dark-slate styling, configurable crosshairs, and optional range buttons."""
    layout_kwargs: dict[str, object] = {
        "template": "plotly_dark",
        "paper_bgcolor": "#111622",
        "plot_bgcolor": "#0B0E14",
        "colorway": INSTITUTIONAL_PALETTE,
        "font": {
            "family": "Inter, sans-serif",
            "color": "#E5E7EB",
            "size": 12,
        },
        "hovermode": hovermode,
        "hoverlabel": {
            "bgcolor": "#161B26",
            "bordercolor": "#374151",
            "font": {
                "family": "JetBrains Mono, monospace",
                "color": "#F3F4F6",
                "size": 11,
            },
        },
        "legend_font": {
            "family": "Inter, sans-serif",
            "color": "#9CA3AF",
            "size": 11,
        },
        "legend_bgcolor": "rgba(17, 22, 34, 0.0)",
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"family": "Inter, sans-serif", "color": "#F3F4F6", "size": 14},
            "x": 0.01,
            "xanchor": "left",
            "y": 0.97,
        }
    fig.update_layout(**layout_kwargs)
    xaxis_kwargs: dict[str, object] = {
        "gridcolor": "#1F2937",
        "zerolinecolor": "#1F2937",
        "tickfont": {"family": "JetBrains Mono, monospace", "color": "#9CA3AF", "size": 11},
        "title_font": {"family": "Inter, sans-serif", "color": "#9CA3AF", "size": 11},
        "showspikes": bool(spikes),
    }
    if spikes:
        xaxis_kwargs.update(
            {
                "spikemode": "across",
                "spikesnap": "cursor",
                "spikecolor": "#4B5563",
                "spikethickness": 1,
                "spikedash": "dot",
            }
        )
    fig.update_xaxes(**xaxis_kwargs)
    fig.update_yaxes(
        gridcolor="#1F2937",
        zerolinecolor="#1F2937",
        tickfont={"family": "JetBrains Mono, monospace", "color": "#9CA3AF", "size": 11},
        title_font={"family": "Inter, sans-serif", "color": "#9CA3AF", "size": 11},
    )
    if show_ranges:
        fig.update_xaxes(
            rangeselector={
                "bgcolor": "#161B26",
                "activecolor": "#3B82F6",
                "bordercolor": "#374151",
                "borderwidth": 1,
                "y": 1.02,
                "x": 0.0,
                "font": {"family": "JetBrains Mono, monospace", "color": "#E5E7EB", "size": 10},
                "buttons": [
                    {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
                    {"count": 3, "label": "3M", "step": "month", "stepmode": "backward"},
                    {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
                    {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
                    {"step": "all", "label": "ALL"},
                ],
            }
        )
    return fig


def _render_terminal_card(body: str, title: str | None = None, accent: str = "#3B82F6") -> None:
    """Render an institutional dark-slate notice/insight card replacing default st.info."""
    title_html = (
        f"<div style='font-family:JetBrains Mono,monospace;font-size:11px;font-weight:600;"
        f"letter-spacing:0.06em;text-transform:uppercase;color:{accent};margin-bottom:6px;'>"
        f"{html.escape(title)}</div>"
        if title
        else ""
    )
    body_html = "<br>".join(html.escape(line) for line in body.splitlines())
    st.html(
        f"<div style='background:#111622;border:1px solid #1F2937;"
        f"border-left:3px solid {accent};border-radius:6px;"
        f"padding:12px 14px;color:#E5E7EB;font-size:13px;line-height:1.55;"
        f"margin:6px 0 10px 0;'>{title_html}{body_html}</div>"
    )


def _status_pill_html(
    label: str,
    color_hex: str,
    rgb_str: str,
    pulsing: bool = True,
) -> str:
    pulse_map = {
        "#10B981": "pulse-emerald",
        "#F59E0B": "pulse-amber",
        "#EF4444": "pulse-crimson",
        "#3B82F6": "pulse-blue",
    }
    pulse_cls = pulse_map.get(color_hex.upper(), "pulse-blue") if pulsing else ""
    dot_cls = f"status-dot {pulse_cls}".strip()
    return (
        f"<span class='status-pill' style='border-color:{color_hex}44;'>"
        f"<span class='{dot_cls}' style='background:{color_hex};'></span>"
        f"<span style='color:{color_hex};'>{html.escape(label)}</span>"
        f"</span>"
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_ticker_quote(ticker: str) -> dict[str, float] | None:
    hist = get_stock_history(ticker, period="5d")
    if hist.empty or "Close" not in hist.columns:
        return None
    closes = hist["Close"].dropna()
    if closes.empty:
        return None
    latest = float(closes.iloc[-1])
    if len(closes) >= 2 and float(closes.iloc[-2]) != 0.0:
        prev = float(closes.iloc[-2])
        pct_change = ((latest - prev) / prev) * 100.0
    else:
        pct_change = 0.0
    return {"price": latest, "pct_change": pct_change}


def _currency_symbol(ticker: str) -> str:
    """Return '₹' for Indian NSE/BSE tickers and indices, '$' otherwise."""
    upper = ticker.strip().upper()
    if upper.endswith((".NS", ".BO")) or upper in {"^NSEI", "^BSESN"}:
        return "₹"
    return "$"


def _render_ticker_strip(tickers: list[str]) -> None:
    if not tickers:
        return
    pills: list[str] = []
    for ticker in tickers[:10]:
        quote = _cached_ticker_quote(ticker)
        currency = _currency_symbol(ticker)
        if quote is None:
            price_str = "N/A"
            chg_str = "--"
            chg_cls = "ticker-chg-na"
        else:
            price_str = f"{currency}{quote['price']:,.2f}"
            chg_val = quote["pct_change"]
            chg_str = f"{chg_val:+.2f}%"
            chg_cls = "ticker-chg-pos" if chg_val >= 0 else "ticker-chg-neg"
        pills.append(
            "<div class='ticker-pill'>"
            f"<span class='ticker-symbol'>{html.escape(ticker)}</span>"
            f"<span class='ticker-price'>{html.escape(price_str)}</span>"
            f"<span class='ticker-chg {chg_cls}'>{html.escape(chg_str)}</span>"
            "</div>"
        )
    st.html(f"<div class='ticker-strip'>{''.join(pills)}</div>")


class _ModelCacheMiss(Exception):
    """Internal signal so @st.cache_data skips caching None or error states."""


@st.cache_data(ttl=300, show_spinner=False)
def _cached_hmm_regimes_impl(
    symbol: str,
    period: str,
    vol_window: int,
) -> dict:
    hist = get_stock_history(symbol, period=period)
    if hist.empty or "Close" not in hist.columns or len(hist) < 40:
        raise _ModelCacheMiss("Insufficient history for HMM")
    return fit_hmm_regimes(hist, vol_window=vol_window, seed=42)


def _cached_hmm_regimes(
    ticker: str,
    period: str,
    vol_window: int,
) -> dict | None:
    symbol = (ticker or "").strip().upper()
    if not symbol:
        return None
    try:
        return _cached_hmm_regimes_impl(symbol, period, vol_window)
    except (_ModelCacheMiss, ValueError):
        return None


_cached_hmm_regimes.clear = _cached_hmm_regimes_impl.clear  # type: ignore[attr-defined]


@st.cache_data(ttl=300, show_spinner=False)
def _cached_vol_forecast_impl(
    symbol: str,
    period: str,
    vol_window: int,
    _hmm_result: dict | None = None,
) -> dict:
    hist = get_stock_history(symbol, period=period)
    if hist.empty or "Close" not in hist.columns or len(hist) < 90:
        raise _ModelCacheMiss("Insufficient history for vol forecast")
    return forecast_volatility_mlp(
        hist,
        vol_window=vol_window,
        seed=42,
        hmm_result=_hmm_result,
    )


def _cached_vol_forecast(
    ticker: str,
    period: str,
    vol_window: int,
    hmm_result: dict | None = None,
) -> dict | None:
    symbol = (ticker or "").strip().upper()
    if not symbol:
        return None
    try:
        return _cached_vol_forecast_impl(symbol, period, vol_window, _hmm_result=hmm_result)
    except (_ModelCacheMiss, ValueError):
        return None


_cached_vol_forecast.clear = _cached_vol_forecast_impl.clear  # type: ignore[attr-defined]


@st.cache_data(ttl=300, show_spinner=False)
def _cached_optimize_portfolio(
    returns_df: pd.DataFrame,
    risk_free_rate: float,
    use_ledoit_wolf: bool,
) -> tuple[dict, float]:
    t0 = time.perf_counter()
    res = optimize_portfolio(
        returns_df,
        risk_free_rate=risk_free_rate,
        use_ledoit_wolf=use_ledoit_wolf,
        n_frontier_points=30,
    )
    return res, (time.perf_counter() - t0) * 1000.0


@st.cache_data(ttl=300, show_spinner=False)
def _cached_monte_carlo(
    returns_df: pd.DataFrame,
    weights_items: tuple[tuple[str, float], ...],
    use_ledoit_wolf: bool,
) -> tuple[dict, float]:
    t0 = time.perf_counter()
    res = run_monte_carlo_gbm(
        returns_df,
        dict(weights_items),
        n_paths=1000,
        n_days=TRADING_DAYS_PER_YEAR,
        seed=42,
        use_ledoit_wolf=use_ledoit_wolf,
    )
    return res, (time.perf_counter() - t0) * 1000.0


@st.cache_data(ttl=300, show_spinner=False)
def _cached_pca(returns_df: pd.DataFrame) -> dict:
    return compute_pca_decomposition(returns_df)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_stress_tests(
    tickers: tuple[str, ...],
    active_weights_items: tuple[tuple[str, float], ...],
    max_sharpe_weights_items: tuple[tuple[str, float], ...],
) -> list[dict]:
    stress_prices_dict = {}
    for ticker in tickers:
        long_hist = get_stock_history(ticker, period="10y")
        if not long_hist.empty and "Close" in long_hist.columns:
            stress_prices_dict[ticker] = long_hist["Close"]

    if len(stress_prices_dict) != len(tickers):
        return []
    stress_aligned_df, _ = validate_and_align_prices(stress_prices_dict, method="inner")
    if stress_aligned_df.empty:
        return []
    stress_returns_df = compute_returns(stress_aligned_df)
    if stress_returns_df.empty or len(stress_returns_df) < 2:
        return []
    return run_stress_tests(
        stress_returns_df,
        dict(active_weights_items),
        dict(max_sharpe_weights_items),
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_oos_cov_comparison(returns_df: pd.DataFrame, risk_free_rate: float) -> dict:
    return compare_covariance_oos_volatility(returns_df, risk_free_rate=risk_free_rate)


_US_FIXED_HOLIDAYS = {(1, 1), (6, 19), (7, 4), (12, 25)}
_IN_FIXED_HOLIDAYS = {(1, 26), (5, 1), (8, 15), (10, 2), (12, 25)}


def _is_exchange_open(
    now_local: datetime,
    open_time: dtime,
    close_time: dtime,
    holidays: set[tuple[int, int]],
) -> bool:
    if now_local.weekday() >= 5 or (now_local.month, now_local.day) in holidays:
        return False
    return open_time <= now_local.time() < close_time


def _get_market_session(
    benchmark: str,
    tickers: list[str],
) -> tuple[str, str, bool]:
    """Return (formatted session timestamp, market status label, is_open) for US, India, or mixed."""
    india_tickers = [
        t for t in tickers
        if t.strip().upper().endswith((".NS", ".BO")) or t.strip().upper() in {"^NSEI", "^BSESN"}
    ]
    us_tickers = [t for t in tickers if t not in india_tickers]
    has_india = benchmark == "^NSEI" or bool(india_tickers)
    has_us = benchmark in ("SPY", "QQQ") or bool(us_tickers) or not has_india

    now_et = datetime.now(ZoneInfo("America/New_York"))
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    us_open = _is_exchange_open(now_et, dtime(9, 30), dtime(16, 0), _US_FIXED_HOLIDAYS)
    in_open = _is_exchange_open(now_ist, dtime(9, 15), dtime(15, 30), _IN_FIXED_HOLIDAYS)

    if has_us and has_india:
        session_str = f"{now_et.strftime('%H:%M')} ET | {now_ist.strftime('%H:%M')} IST"
        status_label = f"US {'OPEN' if us_open else 'CLOSED'} | IN {'OPEN' if in_open else 'CLOSED'}"
        return session_str, status_label, (us_open or in_open)

    if has_india:
        session_str = f"{now_ist.strftime('%Y-%m-%d %H:%M')} IST"
        status_label = "NSE/IST OPEN" if in_open else "NSE/IST CLOSED"
        return session_str, status_label, in_open

    session_str = f"{now_et.strftime('%Y-%m-%d %H:%M')} ET"
    status_label = "US/ET OPEN" if us_open else "US/ET CLOSED"
    return session_str, status_label, us_open


def _clear_weight_editor_cache() -> None:
    for key in [k for k in st.session_state if k.startswith("weights_editor_")]:
        del st.session_state[key]


def _reset_equal_weights(tickers: list[str]) -> None:
    if not tickers:
        return
    eq = round(100.0 / len(tickers), 2)
    for t in tickers:
        st.session_state[f"weight_{t}"] = eq
    _clear_weight_editor_cache()


def _apply_max_sharpe_weights(weights_map: dict[str, float]) -> None:
    for ticker, weight in weights_map.items():
        st.session_state[f"weight_{ticker}"] = round(float(weight) * 100.0, 2)
    _clear_weight_editor_cache()


def _clear_analysis_state() -> None:
    for key in (
        "results_df",
        "analysis_map",
        "latency",
        "analyzed_config",
        "portfolio_analysis",
        "portfolio_analysis_key",
    ):
        st.session_state.pop(key, None)


def _apply_preset(preset_name: str) -> None:
    preset = PORTFOLIO_PRESETS.get(preset_name)
    if not preset:
        return
    tickers = list(dict.fromkeys(str(t).strip().upper() for t in preset["tickers"]))  # type: ignore[attr-defined]
    weights = dict(preset["weights"])  # type: ignore[arg-type]
    benchmark = str(preset["benchmark"])
    st.session_state["tickers_input"] = ", ".join(tickers)
    st.session_state["selected_benchmark"] = benchmark
    st.session_state["risk_free_rate_pct"] = round(
        get_default_risk_free_rate(benchmark) * 100.0, 2
    )
    for t in tickers:
        st.session_state[f"weight_{t}"] = float(weights.get(t, round(100.0 / len(tickers), 2)))
    _clear_weight_editor_cache()
    _clear_analysis_state()


def _on_benchmark_change() -> None:
    sel = st.session_state.get("selected_benchmark", "SPY")
    st.session_state["risk_free_rate_pct"] = round(
        get_default_risk_free_rate(sel) * 100.0, 2
    )


st.session_state.setdefault("tickers_input", "AAPL, TSLA, NVDA")
st.session_state.setdefault("chart_horizon", "3mo")
st.session_state.setdefault("selected_benchmark", "SPY")
st.session_state.setdefault(
    "risk_free_rate_pct",
    round(get_default_risk_free_rate(st.session_state["selected_benchmark"]) * 100.0, 2),
)


with st.sidebar:
    st.html(
        "<div style='font-family:JetBrains Mono,monospace;font-size:15px;font-weight:700;"
        "letter-spacing:0.12em;color:#F9FAFB;margin-bottom:2px;'>QUANTINSIGHT-AI</div>"
        "<div style='font-size:11px;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;"
        "color:#3B82F6;margin-bottom:14px;'>Terminal Configuration</div>"
    )

    st.html("<div class='section-kicker'>Quick-Load Presets</div>")
    for preset_name in PORTFOLIO_PRESETS:
        st.button(
            preset_name,
            key=f"preset_{preset_name}",
            use_container_width=True,
            on_click=_apply_preset,
            args=(preset_name,),
        )

    st.markdown("---")

    tickers_input = st.text_input(
        "Asset Tickers",
        key="tickers_input",
        help="Comma-separated tickers (e.g. AAPL, NVDA, RELIANCE.NS, BTC-USD)",
    )
    timeframe = st.select_slider(
        "Chart Horizon",
        options=["1mo", "3mo", "6mo", "1y"],
        key="chart_horizon",
    )
    selected_benchmark = st.selectbox(
        "Benchmark",
        options=list(BENCHMARK_OPTIONS.keys()),
        format_func=lambda b: str(BENCHMARK_OPTIONS[b]["label"]),
        key="selected_benchmark",
        on_change=_on_benchmark_change,
        help="Benchmark index for Beta and cumulative return comparison.",
    )
    risk_free_rate_pct = st.number_input(
        "Risk-Free Rate (%)",
        min_value=0.0,
        max_value=25.0,
        step=0.25,
        format="%.2f",
        key="risk_free_rate_pct",
        help="Annual risk-free rate for Sharpe, Sortino, and Markowitz optimization (4.00% US, 6.50% ^NSEI default).",
    )
    risk_free_rate = float(risk_free_rate_pct) / 100.0

    sidebar_tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_input.split(",") if t.strip()))
    raw_weights: dict[str, float] = {}
    if sidebar_tickers:
        with st.expander("Portfolio Weights", expanded=True):
            default_w = round(100.0 / len(sidebar_tickers), 2)
            for t in sidebar_tickers:
                st.session_state.setdefault(f"weight_{t}", default_w)
            weights_df = pd.DataFrame(
                {
                    "Ticker": sidebar_tickers,
                    "Weight %": [float(st.session_state[f"weight_{t}"]) for t in sidebar_tickers],
                }
            )
            editor_key = f"weights_editor_{'_'.join(sidebar_tickers)}"
            edited_weights = st.data_editor(
                weights_df,
                key=editor_key,
                hide_index=True,
                use_container_width=True,
                disabled=["Ticker"],
                column_config={
                    "Ticker": st.column_config.TextColumn("Ticker", disabled=True),
                    "Weight %": st.column_config.NumberColumn(
                        "Weight %",
                        min_value=0.0,
                        max_value=100.0,
                        step=5.0,
                        format="%.1f",
                    ),
                },
            )
            for _, w_row in edited_weights.iterrows():
                t_sym = str(w_row["Ticker"]).strip().upper()
                raw_val = w_row["Weight %"]
                w_val = max(0.0, min(100.0, float(raw_val))) if pd.notna(raw_val) else 0.0
                raw_weights[t_sym] = w_val
                st.session_state[f"weight_{t_sym}"] = w_val
            st.button(
                "Reset Equal Weights",
                use_container_width=True,
                on_click=_reset_equal_weights,
                args=(sidebar_tickers,),
            )
            if sum(raw_weights.values()) <= 0:
                st.caption("All weights 0 — defaulting to equal weights.")

    st.markdown("---")
    analyze_btn = st.button("EXECUTE ANALYSIS", use_container_width=True, type="primary")

    st.markdown("---")

    st.caption(
        "**Not financial advice.** This tool is for educational and "
        "research purposes only. Do not make investment decisions based solely "
        "on this output."
    )


session_str, mkt_label, mkt_is_open = _get_market_session(selected_benchmark, sidebar_tickers)
mkt_color = "#10B981" if mkt_is_open else "#EF4444"
mkt_rgb = "16, 185, 129" if mkt_is_open else "239, 68, 68"
mkt_pill = _status_pill_html(mkt_label, mkt_color, mkt_rgb, pulsing=mkt_is_open)

st.html(
    "".join(
        [
            "<div class='terminal-header'>",
            "<div class='terminal-brand'>",
            "<span class='terminal-title'>QUANTINSIGHT-AI</span>",
            "<span class='terminal-subtitle'>Quantitative Portfolio &amp; Risk Terminal</span>",
            "</div>",
            "<div class='terminal-meta'>",
            "<span class='meta-pill'>",
            "<span class='meta-pill-label'>Benchmark</span>",
            f"<span>{html.escape(selected_benchmark)}</span>",
            "<span style='color:#374151;'>|</span>",
            "<span class='meta-pill-label'>Rf</span>",
            f"<span>{risk_free_rate_pct:.2f}%</span>",
            "</span>",
            "<span class='meta-pill'>",
            "<span class='meta-pill-label'>Session</span>",
            f"<span>{html.escape(session_str)}</span>",
            "</span>",
            mkt_pill,
            "</div>",
            "</div>",
        ]
    )
)

_render_ticker_strip(sidebar_tickers)


if analyze_btn:

    raw = tickers_input.strip()
    if not raw:
        st.toast("Error: No tickers provided")
      
    else:
        ticker_list = list(dict.fromkeys(t.strip().upper() for t in raw.split(",") if t.strip()))

        progress_bar = st.progress(0)
        status_text  = st.empty()

        results      = []
        analysis_map = {}
        t_start      = time.time()

        for idx, ticker in enumerate(ticker_list):
            status_text.text(f"Fetching data: {ticker} …")

            data = get_stock_metrics(ticker)

            if not data or "error" in data:
                st.warning(f"Ticker not found: **{ticker}** — skipping.")
                progress_bar.progress((idx + 1) / len(ticker_list))
                continue

            status_text.text(f"Running AI analysis: {ticker} …")

            agent_result = run_quant_agent(ticker, stock_data=data)
            analysis_map[ticker] = agent_result

            score = int(agent_result.get("risk_score", 50))
            raw_price = data.get("price")
            raw_rsi = data.get("rsi")
            raw_ma50 = data.get("ma50")

            results.append({
                "Ticker":     ticker,
                "Price":      float(raw_price) if raw_price is not None else np.nan,
                "RSI":        float(raw_rsi) if raw_rsi is not None else np.nan,
                "MA50":       float(raw_ma50) if raw_ma50 is not None else np.nan,
                "Risk Score": score,
                "News":       get_news(ticker) or "",
            })
            progress_bar.progress((idx + 1) / len(ticker_list))

        latency = time.time() - t_start

        status_text.empty()
        progress_bar.empty()

        if not results:
            st.error("Could not resolve any valid tickers. Please check your input.")
            _clear_analysis_state()
        else:
            df = pd.DataFrame(results)

            st.session_state["results_df"] = df
            st.session_state["analysis_map"] = analysis_map
            st.session_state["latency"] = latency
            st.session_state["analyzed_config"] = {
                "tickers": list(ticker_list),
                "weights": {t: float(raw_weights.get(t, 1.0)) for t in ticker_list},
            }
            st.session_state.pop("portfolio_analysis", None)
            st.session_state.pop("portfolio_analysis_key", None)


if "results_df" in st.session_state:
    analyzed_cfg = st.session_state.get("analyzed_config") or {}
    if analyzed_cfg.get("tickers") != sidebar_tickers:
        _clear_analysis_state()
        _render_terminal_card(
            "Portfolio tickers updated — click EXECUTE ANALYSIS to refresh results.",
            title="Configuration Updated",
        )


@st.fragment
def _render_ai_tab_fragment(
    df: pd.DataFrame,
    analysis_map: dict,
    portfolio_metrics: dict | None,
    corr_df: pd.DataFrame,
    cached_tf: str,
    selected_benchmark: str,
    risk_free_rate: float,
) -> None:
    st.markdown("### Portfolio-Level Grounded Synthesis")
    portfolio_out = None
    if portfolio_metrics is None:
        st.warning("Insufficient overlapping historical data to generate portfolio-level AI synthesis.")
    else:
        cache_sig = (
            tuple(df["Ticker"].tolist()),
            cached_tf,
            selected_benchmark,
            round(risk_free_rate, 6),
            tuple((k, round(v, 4)) for k, v in sorted(portfolio_metrics["effective_weights"].items())),
        )
        ticker_payload = {}
        for _, row in df.iterrows():
            t = row["Ticker"]
            a_out = analysis_map.get(t, {})
            ticker_payload[t] = {
                "price": None if pd.isna(row["Price"]) else float(row["Price"]),
                "rsi": None if pd.isna(row["RSI"]) else float(row["RSI"]),
                "ma50": None if pd.isna(row["MA50"]) else float(row["MA50"]),
                "risk_score": a_out.get("risk_score", row["Risk Score"]),
                "verdict": a_out.get("verdict", "HOLD"),
                "news": row["News"],
            }

        has_prior = "portfolio_analysis" in st.session_state
        params_changed = has_prior and st.session_state.get("portfolio_analysis_key") != cache_sig

        hdr_col, btn_col = st.columns([3, 1])
        with btn_col:
            refresh_clicked = st.button(
                "Refresh AI Synthesis",
                key="refresh_ai_synthesis",
                use_container_width=True,
                type="primary" if params_changed else "secondary",
            )

        if not has_prior or refresh_clicked:
            with st.spinner("Synthesizing portfolio-level AI analysis…"):
                st.session_state["portfolio_analysis"] = run_portfolio_analysis(
                    portfolio_metrics,
                    correlation_matrix=corr_df,
                    ticker_data=ticker_payload,
                    benchmark=selected_benchmark,
                )
                st.session_state["portfolio_analysis_key"] = cache_sig
            params_changed = False

        if params_changed:
            _render_terminal_card(
                "Portfolio parameters (Rf, weights, benchmark, or horizon) changed since the last synthesis. "
                "Click Refresh AI Synthesis to re-run with updated metrics.",
                title="Synthesis Outdated",
                accent="#F59E0B",
            )

        portfolio_out = st.session_state["portfolio_analysis"]
        p_verdict = portfolio_out.get("portfolio_verdict", "BALANCED")
        verdict_styles = {
            "BALANCED": ("#10B981", "16, 185, 129"),
            "DEFENSIVE": ("#3B82F6", "59, 130, 246"),
            "CONCENTRATED": ("#F59E0B", "245, 158, 11"),
            "AGGRESSIVE": ("#EF4444", "239, 68, 68"),
        }
        v_color, v_rgb = verdict_styles.get(p_verdict, ("#3B82F6", "59, 130, 246"))
        v_pill = _status_pill_html(p_verdict, v_color, v_rgb, pulsing=False)

        with hdr_col:
            st.markdown(
                f"**Portfolio Verdict:** &nbsp; {v_pill}",
                unsafe_allow_html=True,
            )
            if portfolio_out.get("fallback"):
                st.caption("Grounded heuristic fallback (AI API unavailable)")

        _render_terminal_card(
            str(portfolio_out.get("executive_summary", "—")),
            title="Executive Summary",
        )
        st.markdown(
            f"**Diversification Assessment:** {portfolio_out.get('diversification_assessment', '—')}"
        )

        risks = portfolio_out.get("key_risks", [])
        if risks:
            st.markdown("**Key Risks:**")
            for risk_item in risks:
                st.markdown(f"- {risk_item}")

    st.divider()
    ticker_commentary = portfolio_out.get("ticker_commentary", {}) if portfolio_out else {}

    for ticker in df["Ticker"]:
        st.markdown(f"#### Analysis Report: {ticker}")
        c1, c2 = st.columns([1, 2])

        agent_out = analysis_map.get(ticker, {})
        score = int(agent_out.get("risk_score", 50))
        verdict = agent_out.get("verdict", "HOLD")
        reasoning = agent_out.get("reasoning", {})
        is_fallback = agent_out.get("fallback", False)

        status_class = "status-low" if score < 40 else "status-mod" if score < 70 else "status-high"
        label        = "SAFE"       if score < 40 else "CAUTION"    if score < 70 else "DANGER"

        with c1:
            st.markdown(
                f"**Risk Score:** <span class='{status_class}'>{score}%</span>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"**Security Rating:** <span class='{status_class}'>{label}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"**Final Verdict:** <span class='{status_class}'>{verdict}</span>",
                unsafe_allow_html=True,
            )
            if is_fallback:
                st.caption("Heuristic fallback (AI API unavailable)")

            st.write("**Recent News:**")
            news_items = get_news_items(ticker)
            if news_items:
                for item in news_items[:5]:
                    title = item.get("title", "")
                    pub = item.get("publisher", "")
                    url = item.get("url", "")
                    if url:
                        st.caption(f"• [{title}]({url})" + (f" — *{pub}*" if pub else ""))
                    else:
                        st.caption(f"• {title}" + (f" — *{pub}*" if pub else ""))
            else:
                news_txt = df[df["Ticker"] == ticker]["News"].values[0]
                if isinstance(news_txt, str) and news_txt.strip():
                    for line in [ln.strip() for ln in news_txt.split(". ") if len(ln.strip()) > 15][:5]:
                        st.caption(f"• {line}")
                else:
                    st.caption("No news available.")

        with c2:
            st.markdown("**AI Intelligence Feed**")
            role_note = ticker_commentary.get(ticker)
            if reasoning:
                feed_lines = [
                    f"RSI: {reasoning.get('rsi_insight', '—')}",
                    f"Trend: {reasoning.get('trend_insight', '—')}",
                    f"Sentiment: {reasoning.get('sentiment_insight', '—')}",
                ]
                if role_note:
                    feed_lines.append(f"Portfolio Role: {role_note}")
                _render_terminal_card("\n".join(feed_lines), title=f"{ticker} Intelligence")
            elif role_note:
                _render_terminal_card(f"Portfolio Role: {role_note}", title=f"{ticker} Intelligence")
            else:
                _render_terminal_card("No AI reasoning available.", title=f"{ticker} Intelligence")


@st.fragment
def _render_opt_tab_fragment(
    returns_df: pd.DataFrame,
    portfolio_metrics: dict | None,
    active_weights: dict[str, float],
    risk_free_rate: float,
) -> None:
    st.markdown("### Portfolio Optimization & Risk Lab")
    if returns_df.empty or portfolio_metrics is None or len(returns_df) < 2:
        st.warning(
            "Insufficient overlapping historical return data (minimum 2 trading days) "
            "to run optimization and risk simulations."
        )
        return

    weights_items = tuple(sorted((str(k), float(v)) for k, v in active_weights.items()))
    is_multi_asset = len(returns_df.columns) >= 2

    use_ledoit_wolf = False
    markowitz_ms = 0.0
    opt_res: dict | None = None

    if not is_multi_asset:
        _render_terminal_card(
            "Add at least two valid assets to compute the Markowitz efficient frontier "
            "and multi-asset portfolio optimization.",
            title="Single-Asset Portfolio Notice",
        )
    else:
        ctrl_lw, ctrl_btn = st.columns([2, 1])
        with ctrl_lw:
            use_ledoit_wolf = st.checkbox(
                "Use Ledoit-Wolf Covariance Shrinkage",
                value=False,
                key="use_ledoit_wolf_shrinkage",
                help=(
                    "Applies Ledoit-Wolf shrinkage to stabilize covariance estimates "
                    "and reduce estimation error on noisy return histories."
                ),
            )

        opt_res, markowitz_ms = _cached_optimize_portfolio(
            returns_df,
            risk_free_rate,
            use_ledoit_wolf,
        )
        max_sharpe_info = opt_res["max_sharpe"]
        min_vol_info = opt_res["min_volatility"]
        frontier_pts = opt_res["efficient_frontier"]

        with ctrl_btn:
            if st.button(
                "Apply Max Sharpe Weights",
                type="primary",
                use_container_width=True,
            ):
                _apply_max_sharpe_weights(max_sharpe_info["weights"])
                st.rerun(scope="app")

        curr_w_arr = normalize_weights(active_weights, returns_df.columns)
        ann_means = returns_df.mean().to_numpy(dtype=float) * TRADING_DAYS_PER_YEAR
        cov_mat = opt_res["covariance_matrix"].to_numpy(dtype=float)
        curr_ret = float(curr_w_arr @ ann_means)
        curr_vol = float(np.sqrt(max(float(curr_w_arr @ cov_mat @ curr_w_arr), 0.0)))
        curr_sharpe = (curr_ret - opt_res["rf_rate"]) / curr_vol if curr_vol > 1e-12 else 0.0

        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Current Sharpe", f"{curr_sharpe:.2f}")
        o2.metric(
            "Max Sharpe",
            f"{max_sharpe_info['sharpe']:.2f}",
            delta=f"{max_sharpe_info['sharpe'] - curr_sharpe:+.2f}",
        )
        o3.metric("Max Sharpe Ann. Vol", f"{max_sharpe_info['volatility'] * 100:.2f}%")
        o4.metric("Min Volatility Ann. Vol", f"{min_vol_info['volatility'] * 100:.2f}%")

        max_w_str = " · ".join(
            f"{t}: {w * 100:.1f}%" for t, w in max_sharpe_info["weights"].items()
        )
        min_w_str = " · ".join(
            f"{t}: {w * 100:.1f}%" for t, w in min_vol_info["weights"].items()
        )
        st.caption(f"**Max Sharpe Weights:** {max_w_str}")
        st.caption(f"**Min Volatility Weights:** {min_w_str}")

        fig_ef = go.Figure()
        fig_ef.add_trace(
            go.Scatter(
                x=[pt["volatility"] * 100.0 for pt in frontier_pts],
                y=[pt["return"] * 100.0 for pt in frontier_pts],
                mode="lines+markers",
                name="Efficient Frontier",
                marker={
                    "size": 6,
                    "color": [pt["sharpe"] for pt in frontier_pts],
                    "colorscale": [[0.0, "#3B82F6"], [0.5, "#8B5CF6"], [1.0, "#10B981"]],
                },
                line={"color": "rgba(156, 163, 175, 0.45)", "width": 2},
                text=[f"Sharpe: {pt['sharpe']:.2f}" for pt in frontier_pts],
                hovertemplate=(
                    "Vol: %{x:.2f}%<br>Return: %{y:.2f}%<br>%{text}<extra>Frontier</extra>"
                ),
            )
        )
        fig_ef.add_trace(
            go.Scatter(
                x=[curr_vol * 100.0],
                y=[curr_ret * 100.0],
                mode="markers",
                name="Current Portfolio",
                marker={"size": 14, "color": "#3B82F6", "symbol": "diamond"},
                hovertemplate=(
                    f"Vol: {curr_vol * 100:.2f}%<br>Return: {curr_ret * 100:.2f}%"
                    f"<br>Sharpe: {curr_sharpe:.2f}<extra>Current</extra>"
                ),
            )
        )
        fig_ef.add_trace(
            go.Scatter(
                x=[max_sharpe_info["volatility"] * 100.0],
                y=[max_sharpe_info["return"] * 100.0],
                mode="markers",
                name="Max Sharpe",
                marker={"size": 16, "color": "#10B981", "symbol": "star"},
                hovertemplate=(
                    f"Vol: {max_sharpe_info['volatility'] * 100:.2f}%<br>"
                    f"Return: {max_sharpe_info['return'] * 100:.2f}%<br>"
                    f"Sharpe: {max_sharpe_info['sharpe']:.2f}<extra>Max Sharpe</extra>"
                ),
            )
        )
        fig_ef.add_trace(
            go.Scatter(
                x=[min_vol_info["volatility"] * 100.0],
                y=[min_vol_info["return"] * 100.0],
                mode="markers",
                name="Min Volatility",
                marker={"size": 14, "color": "#F59E0B", "symbol": "triangle-up"},
                hovertemplate=(
                    f"Vol: {min_vol_info['volatility'] * 100:.2f}%<br>"
                    f"Return: {min_vol_info['return'] * 100:.2f}%<br>"
                    f"Sharpe: {min_vol_info['sharpe']:.2f}<extra>Min Volatility</extra>"
                ),
            )
        )
        style_plotly_chart(
            fig_ef,
            title="Markowitz Efficient Frontier (Long-Only)",
            show_ranges=False,
            hovermode="closest",
            spikes=False,
        )
        fig_ef.update_layout(
            height=420,
            margin={"t": 58, "b": 56, "l": 12, "r": 12},
            xaxis_title="Annualized Volatility (%)",
            xaxis_ticksuffix="%",
            yaxis_title="Expected Annualized Return (%)",
            yaxis_ticksuffix="%",
            legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0.5, "xanchor": "center"},
        )
        st.plotly_chart(fig_ef, use_container_width=True)

    mc_res, monte_carlo_ms = _cached_monte_carlo(returns_df, weights_items, use_ledoit_wolf)

    st.markdown("#### Monte Carlo GBM Simulation (1,000 Paths × 252 Trading Days)")
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Median 1Y Return", f"{mc_res['median_terminal_return'] * 100:.2f}%")
    mc2.metric("95% Terminal VaR", f"{mc_res['var_95'] * 100:.2f}%")
    mc3.metric("95% CVaR (Expected Shortfall)", f"{mc_res['cvar_95'] * 100:.2f}%")

    mc_days = mc_res["days"]
    p5_pct = mc_res["percentile_paths"]["p5"] * 100.0
    p50_pct = mc_res["percentile_paths"]["p50"] * 100.0
    p95_pct = mc_res["percentile_paths"]["p95"] * 100.0

    fig_mc = go.Figure()
    fig_mc.add_trace(
        go.Scatter(
            x=mc_days,
            y=p95_pct,
            mode="lines",
            name="95th Percentile",
            line={"color": "#10B981", "width": 1.5, "dash": "dash"},
        )
    )
    fig_mc.add_trace(
        go.Scatter(
            x=mc_days,
            y=p5_pct,
            mode="lines",
            name="5th Percentile",
            fill="tonexty",
            fillcolor="rgba(59, 130, 246, 0.14)",
            line={"color": "#EF4444", "width": 1.5, "dash": "dash"},
        )
    )
    fig_mc.add_trace(
        go.Scatter(
            x=mc_days,
            y=p50_pct,
            mode="lines",
            name="50th Percentile (Median)",
            line={"color": "#3B82F6", "width": 2.4},
        )
    )
    style_plotly_chart(
        fig_mc,
        title="Simulated 1-Year Cumulative Return Fan Chart (%)",
        show_ranges=False,
    )
    fig_mc.update_layout(
        height=380,
        margin={"t": 58, "b": 56, "l": 12, "r": 12},
        xaxis_title="Trading Days",
        yaxis_title="Cumulative Return (%)",
        yaxis_ticksuffix="%",
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0.5, "xanchor": "center"},
    )
    st.plotly_chart(fig_mc, use_container_width=True)

    col_pca, col_stress = st.columns(2)
    with col_pca:
        st.markdown("#### PCA Variance Decomposition")
        if not is_multi_asset:
            _render_terminal_card(
                "PCA variance decomposition requires at least two assets.",
                title="Multi-Asset PCA Notice",
            )
        else:
            pca_res = _cached_pca(returns_df)
            pca_df = pd.DataFrame(
                {
                    "Component": pca_res["component_labels"],
                    "Explained Variance (%)": pca_res["explained_variance_ratio"] * 100.0,
                }
            )
            fig_pca = px.bar(
                pca_df,
                x="Component",
                y="Explained Variance (%)",
                text_auto=".1f",
                color="Explained Variance (%)",
                color_continuous_scale=[[0.0, "#1E3A8A"], [0.5, "#3B82F6"], [1.0, "#10B981"]],
            )
            style_plotly_chart(
                fig_pca,
                title="Principal Component Variance Share",
                show_ranges=False,
                hovermode="closest",
                spikes=False,
            )
            fig_pca.update_layout(
                height=340,
                margin={"t": 50, "b": 12, "l": 12, "r": 12},
                yaxis_ticksuffix="%",
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_pca, use_container_width=True)

            pc1_str = " · ".join(
                f"{a}: {v:+.2f}" for a, v in pca_res["top_component_loadings"].items()
            )
            st.caption(f"**PC1 Loadings:** {pc1_str}")

    with col_stress:
        st.markdown("#### Historical Stress-Test Comparison")
        max_w_items = (
            tuple(sorted((str(k), float(v)) for k, v in opt_res["max_sharpe"]["weights"].items()))
            if opt_res is not None
            else weights_items
        )
        stress_results = _cached_stress_tests(
            tuple(str(c) for c in returns_df.columns),
            weights_items,
            max_w_items,
        )
        if stress_results:
            stress_rows = [
                {
                    "Scenario": row["scenario"],
                    "Window": f"{row['start_date']} → {row['end_date']}",
                    "Current Return": row["current_total_return"] * 100.0,
                    "Max Sharpe Return": row["max_sharpe_total_return"] * 100.0,
                    "Current Max DD": row["current_max_drawdown"] * 100.0,
                    "Max Sharpe Max DD": row["max_sharpe_max_drawdown"] * 100.0,
                }
                for row in stress_results
            ]
            stress_df = pd.DataFrame(stress_rows)
            styled_stress = stress_df.style.format(
                {
                    "Current Return": "{:+.2f}%",
                    "Max Sharpe Return": "{:+.2f}%",
                    "Current Max DD": "{:.2f}%",
                    "Max Sharpe Max DD": "{:.2f}%",
                }
            )
            st.dataframe(styled_stress, use_container_width=True, hide_index=True)
        else:
            _render_terminal_card(
                "Overlapping price history does not cover the preset 2020 COVID Crash "
                "(2020-02-19 to 2020-03-23) or 2022 Rate-Hike Drawdown "
                "(2022-01-03 to 2022-10-12) windows.",
                title="Stress Window Coverage",
            )

    with st.expander("Compute Telemetry", expanded=False):
        tel1, tel2, tel3 = st.columns(3)
        tel1.metric("Markowitz Optimization", f"{markowitz_ms:.2f} ms" if is_multi_asset else "N/A")
        tel2.metric("Monte Carlo (1,000 paths)", f"{monte_carlo_ms:.2f} ms")
        if is_multi_asset and len(returns_df) >= 10:
            oos_cmp = _cached_oos_cov_comparison(returns_df, risk_free_rate)
            tel3.metric(
                "Ledoit-Wolf OOS Vol Diff",
                f"{oos_cmp['oos_vol_diff'] * 100:+.2f}%",
            )
        else:
            tel3.metric("Ledoit-Wolf OOS Vol Diff", "N/A (<10d or 1 asset)")


@st.fragment
def _render_regime_tab_fragment(df: pd.DataFrame) -> None:
    st.markdown("### Market Regime Lab (Causal 3-State Gaussian HMM)")
    st.caption(
        "Expanding walk-forward 3-state Gaussian HMM over daily log returns and rolling realized "
        "volatility using causal forward-algorithm filtering (zero look-ahead bias)."
    )

    regime_tickers = df["Ticker"].tolist()
    if not regime_tickers:
        st.warning("No active tickers available for regime detection.")
        return

    r_ctrl1, r_ctrl2, r_ctrl3 = st.columns([1, 1, 1.2])
    with r_ctrl1:
        hmm_ticker = st.selectbox(
            "Asset",
            options=regime_tickers,
            key="hmm_ticker",
        )
    with r_ctrl2:
        hmm_horizon = st.selectbox(
            "HMM History Horizon",
            options=["1y", "2y", "5y"],
            index=1,
            key="hmm_horizon",
            help="Longer history improves walk-forward regime calibration across market cycles.",
        )
    with r_ctrl3:
        hmm_vol_window = st.slider(
            "Realized Vol Window (days)",
            min_value=5,
            max_value=30,
            value=10,
            step=1,
            key="hmm_vol_window",
        )

    hmm_res = _cached_hmm_regimes(hmm_ticker, hmm_horizon, hmm_vol_window)
    if hmm_res is None:
        st.warning(
            f"Insufficient price history (need at least 40 trading days) for {hmm_ticker} ({hmm_horizon})."
        )
        return

    if hmm_res["warning"]:
        st.warning(hmm_res["warning"])

    curr_reg = hmm_res["current_regime"]
    val_m = hmm_res["validation_metrics"]
    reg_df = hmm_res["regimes"]
    reg_label = curr_reg["regime_label"]
    reg_color, reg_rgb = UI_REGIME_COLORS.get(
        reg_label,
        (REGIME_COLORS.get(reg_label, "#3B82F6"), "59, 130, 246"),
    )
    reg_pill = _status_pill_html(reg_label, reg_color, reg_rgb, pulsing=True)

    st.markdown(
        f"**Current Regime ({pd.Timestamp(curr_reg['date']).strftime('%Y-%m-%d')}):** "
        f"&nbsp; {reg_pill}",
        unsafe_allow_html=True,
    )

    rm1, rm2, rm3, rm4 = st.columns(4)
    rm1.metric("Filtered Stress Prob", f"{curr_reg['p_stress'] * 100:.1f}%")
    rm2.metric("Low-Vol / Normal Prob", f"{curr_reg['p_low_vol'] * 100:.1f}% / {curr_reg['p_normal'] * 100:.1f}%")
    rm3.metric(
        "OOS Log-Likelihood",
        f"{val_m['oos_log_likelihood']:.1f}",
        delta=f"{val_m['oos_mean_log_likelihood']:.2f}/day",
    )
    rm4.metric(
        "Avg Regime Duration",
        f"{val_m['avg_regime_duration_days']:.1f} d",
        delta=f"Persistence {val_m['regime_persistence'] * 100:.1f}%",
    )

    sym = _currency_symbol(hmm_ticker)
    fig_reg = go.Figure()
    fig_reg.add_trace(
        go.Scatter(
            x=reg_df.index,
            y=reg_df["close"],
            mode="lines",
            name=f"{hmm_ticker} Close",
            line={"color": "#E5E7EB", "width": 2.0},
            hovertemplate=f"{sym}%{{y:,.2f}}<extra></extra>",
        )
    )

    regime_shapes: list[dict[str, object]] = []
    labels_arr = reg_df["regime_label"].to_numpy()
    dates_idx = reg_df.index
    if len(labels_arr) > 0:
        seg_start = 0
        for idx in range(1, len(labels_arr) + 1):
            if idx == len(labels_arr) or labels_arr[idx] != labels_arr[seg_start]:
                seg_label = str(labels_arr[seg_start])
                x0 = pd.Timestamp(dates_idx[seg_start])
                x1 = (
                    pd.Timestamp(dates_idx[-1]) + pd.Timedelta(days=1)
                    if idx == len(labels_arr)
                    else pd.Timestamp(dates_idx[idx])
                )
                if seg_label == "Warmup":
                    band_color = "#374151"
                    opacity = 0.08
                else:
                    band_color = UI_REGIME_COLORS.get(
                        seg_label,
                        (REGIME_COLORS.get(seg_label, "#3B82F6"), ""),
                    )[0]
                    opacity = 0.14
                regime_shapes.append(
                    {
                        "type": "rect",
                        "xref": "x",
                        "yref": "paper",
                        "x0": x0,
                        "x1": x1,
                        "y0": 0,
                        "y1": 1,
                        "fillcolor": band_color,
                        "opacity": opacity,
                        "layer": "below",
                        "line": {"width": 0},
                    }
                )
                seg_start = idx

    for r_name in REGIME_COLORS:
        r_color = UI_REGIME_COLORS.get(r_name, (REGIME_COLORS[r_name], ""))[0]
        fig_reg.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 10, "color": r_color, "symbol": "square"},
                name=r_name,
            )
        )

    style_plotly_chart(
        fig_reg,
        title=f"{hmm_ticker} Price & Causal HMM Market Regimes ({hmm_horizon})",
        show_ranges=True,
    )
    fig_reg.update_layout(
        height=440,
        margin={"t": 84, "b": 56, "l": 12, "r": 12},
        yaxis_title=f"Close Price ({sym})",
        yaxis_tickprefix=sym,
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0.5, "xanchor": "center"},
        shapes=regime_shapes,
    )
    st.plotly_chart(fig_reg, use_container_width=True)

    col_rstats, col_tmat = st.columns(2)
    with col_rstats:
        st.markdown("#### Regime Summary Table")
        stats_disp = hmm_res["regime_stats"][
            ["regime_label", "mean_return", "annualized_vol", "occupancy_pct", "days"]
        ].copy()
        stats_disp.columns = [
            "Regime",
            "Mean Return (Ann.)",
            "Ann. Volatility",
            "Occupancy %",
            "Days",
        ]
        stats_disp["Mean Return (Ann.)"] = stats_disp["Mean Return (Ann.)"] * 100.0
        stats_disp["Ann. Volatility"] = stats_disp["Ann. Volatility"] * 100.0
        styled_rstats = stats_disp.style.format(
            {
                "Mean Return (Ann.)": "{:+.2f}%",
                "Ann. Volatility": "{:.2f}%",
                "Occupancy %": "{:.1f}%",
                "Days": "{:d}",
            }
        )
        st.dataframe(styled_rstats, use_container_width=True, hide_index=True)

        init_train_obs = val_m.get("initial_train_observations", val_m["train_observations"])
        with st.expander("Walk-Forward Validation Summary", expanded=True):
            st.markdown(
                f"- **Initial Training Window:** {init_train_obs} days "
                f"(latest refit window: {val_m['train_observations']} days, expanding refits: {val_m['n_refits']})\n"
                f"- **Out-of-Sample Steps:** {val_m['oos_observations']} days\n"
                f"- **Total OOS Log-Likelihood:** `{val_m['oos_log_likelihood']:.2f}` "
                f"(mean `{val_m['oos_mean_log_likelihood']:.3f}`/day)\n"
                f"- **Regime Persistence / Stability:** `{val_m['regime_persistence'] * 100:.1f}%` "
                f"(mean transition diagonal `{val_m['mean_diagonal_transition']:.3f}`, "
                f"avg duration `{val_m['avg_regime_duration_days']:.1f}` days)"
            )

    with col_tmat:
        st.markdown("#### 3×3 Transition Probability Heatmap")
        tmat_df = hmm_res["transition_matrix"]
        fig_tmat = px.imshow(
            tmat_df,
            text_auto=".2f",
            color_continuous_scale=[[0.0, "#0B0E14"], [0.5, "#1D4ED8"], [1.0, "#10B981"]],
            zmin=0.0,
            zmax=1.0,
            labels={"x": "Next Regime", "y": "Current Regime", "color": "Prob"},
        )
        style_plotly_chart(
            fig_tmat,
            title="HMM State Transition Matrix",
            show_ranges=False,
            hovermode="closest",
            spikes=False,
        )
        fig_tmat.update_layout(
            height=350,
            margin={"t": 50, "b": 12, "l": 12, "r": 12},
        )
        st.plotly_chart(fig_tmat, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Volatility Forecast (HMM → MLP vs. RiskMetrics EWMA)")
    st.caption(
        "Chronological 75/25 out-of-sample forecast of forward 5-day annualized realized "
        "volatility using RiskMetrics EWMA (λ=0.94), MLP-Only, and combined HMM → MLP "
        "(with train-only StandardScaler)."
    )

    vol_res = _cached_vol_forecast(
        hmm_ticker,
        hmm_horizon,
        hmm_vol_window,
        hmm_result=hmm_res,
    )
    if vol_res is None:
        _render_terminal_card(
            f"Need at least ~90 trading days of history to train and evaluate the "
            f"HMM → MLP volatility forecaster for {hmm_ticker} ({hmm_horizon}).",
            title="Volatility Forecaster Warmup",
        )
    else:
        latest_vf = vol_res["latest_forecast"]
        vf1, vf2, vf3 = st.columns(3)
        vf1.metric(
            "Next-5d Vol Forecast (HMM → MLP)",
            f"{latest_vf['hmm_mlp'] * 100:.2f}%",
            delta=f"{(latest_vf['hmm_mlp'] - latest_vf['ewma']) * 100:+.2f}% vs EWMA",
            delta_color="off",
        )
        vf2.metric(
            "Next-5d EWMA Baseline (λ = 0.94)",
            f"{latest_vf['ewma'] * 100:.2f}%",
        )
        vf3.metric(
            "Next-5d MLP-Only Forecast",
            f"{latest_vf['mlp_only'] * 100:.2f}%",
            delta=f"OOS Window: {vol_res['test_observations']}d",
            delta_color="off",
        )

        oos_preds = vol_res["predictions"]
        fig_vol = go.Figure()
        fig_vol.add_trace(
            go.Scatter(
                x=oos_preds.index,
                y=oos_preds["realized_vol"] * 100.0,
                mode="lines",
                name="OOS Realized Vol (5d fwd)",
                line={"color": "#E5E7EB", "width": 1.8},
            )
        )
        fig_vol.add_trace(
            go.Scatter(
                x=oos_preds.index,
                y=oos_preds["ewma_pred"] * 100.0,
                mode="lines",
                name="EWMA (λ=0.94)",
                line={"color": "#F59E0B", "width": 1.8, "dash": "dot"},
            )
        )
        fig_vol.add_trace(
            go.Scatter(
                x=oos_preds.index,
                y=oos_preds["hmm_mlp_pred"] * 100.0,
                mode="lines",
                name="HMM → MLP",
                line={"color": "#3B82F6", "width": 2.2},
            )
        )
        style_plotly_chart(
            fig_vol,
            title=f"{hmm_ticker} Out-of-Sample Annualized Volatility Forecast ({hmm_horizon})",
            show_ranges=True,
        )
        fig_vol.update_layout(
            height=400,
            margin={"t": 84, "b": 56, "l": 12, "r": 12},
            yaxis_title="Annualized Volatility (%)",
            yaxis_ticksuffix="%",
            legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0.5, "xanchor": "center"},
        )
        st.plotly_chart(fig_vol, use_container_width=True)

        eval_df = vol_res["metrics_table"].copy()
        eval_df.columns = ["Model", "OOS RMSE (% pts)", "OOS MAE (% pts)"]
        eval_df["OOS RMSE (% pts)"] = eval_df["OOS RMSE (% pts)"] * 100.0
        eval_df["OOS MAE (% pts)"] = eval_df["OOS MAE (% pts)"] * 100.0
        styled_eval = eval_df.style.format(
            {
                "OOS RMSE (% pts)": "{:.2f}%",
                "OOS MAE (% pts)": "{:.2f}%",
            }
        )
        st.dataframe(styled_eval, use_container_width=True, hide_index=True)
        st.caption(
            f"Train samples: {vol_res['train_observations']}d | "
            f"Out-of-sample test samples: {vol_res['test_observations']}d | "
            f"HMM → MLP vs. EWMA RMSE delta: "
            f"{vol_res['mlp_vs_ewma_rmse_delta'] * 100:+.2f}% pts"
        )


@st.fragment
def _render_backtest_tab_fragment(
    df: pd.DataFrame,
    cached_tf: str,
    risk_free_rate: float,
) -> None:
    st.markdown("### Strategy Backtesting Engine")
    st.caption(
        "Vectorized long-only backtest with strict 1-day anti-lookahead shift "
        "(today's signal executes on tomorrow's return) and turnover transaction costs."
    )

    available_tickers = df["Ticker"].tolist()
    if not available_tickers:
        st.warning("No active tickers available to backtest.")
        return

    ctrl1, ctrl2, ctrl3 = st.columns([1, 1.5, 1])
    with ctrl1:
        bt_ticker = st.selectbox(
            "Ticker",
            options=available_tickers,
            key="bt_ticker",
        )
    with ctrl2:
        bt_strategy = st.selectbox(
            "Strategy",
            options=["SMA Crossover", "RSI Mean Reversion"],
            key="bt_strategy",
        )
    with ctrl3:
        bt_cost_bps = st.slider(
            "Transaction Cost (bps)",
            min_value=0,
            max_value=50,
            value=10,
            step=1,
            key="bt_cost_bps",
        )

    param_valid = True
    fast_w, slow_w = 20, 50
    rsi_p, rsi_os, rsi_ob = 14, 30, 70

    if bt_strategy == "SMA Crossover":
        p1, p2 = st.columns(2)
        with p1:
            fast_w = st.slider("Fast SMA Window", min_value=5, max_value=50, value=20, step=1, key="bt_fast_sma")
        with p2:
            slow_w = st.slider("Slow SMA Window", min_value=10, max_value=200, value=50, step=5, key="bt_slow_sma")
        if fast_w >= slow_w:
            st.error("Fast SMA window must be strictly less than Slow SMA window.")
            param_valid = False
    else:
        p1, p2, p3 = st.columns(3)
        with p1:
            rsi_p = st.slider("RSI Period", min_value=5, max_value=30, value=14, step=1, key="bt_rsi_period")
        with p2:
            rsi_os = st.slider("Oversold Buy Threshold", min_value=10, max_value=45, value=30, step=1, key="bt_rsi_os")
        with p3:
            rsi_ob = st.slider("Overbought Exit Threshold", min_value=55, max_value=90, value=70, step=1, key="bt_rsi_ob")
        if rsi_os >= rsi_ob:
            st.error("Oversold threshold must be strictly less than Overbought threshold.")
            param_valid = False

    f_col1, f_col2 = st.columns([1.4, 1])
    with f_col1:
        use_regime_filter = st.checkbox(
            "Enable HMM Regime Filter (Go to Cash in Stress)",
            value=False,
            key="bt_enable_hmm_filter",
            help=(
                "Moves strategy position to cash (0%) on day t whenever the causal "
                "lagged (t-1) HMM High-Vol Stress probability exceeds the threshold."
            ),
        )
    with f_col2:
        stress_thresh = st.slider(
            "Stress Probability Threshold",
            min_value=0.20,
            max_value=0.95,
            value=0.60,
            step=0.05,
            key="bt_stress_threshold",
            disabled=not use_regime_filter,
        )

    if not param_valid:
        return

    bt_hist = get_stock_history(bt_ticker, period=cached_tf)
    if bt_hist.empty or "Close" not in bt_hist.columns:
        st.warning(f"No historical price data available for {bt_ticker} ({cached_tf}).")
        return

    if bt_strategy == "SMA Crossover" and slow_w >= len(bt_hist):
        st.warning(
            f"Slow SMA window ({slow_w}) >= available price bars ({len(bt_hist)} "
            f"for {cached_tf}); increase Chart Horizon or lower Slow SMA window "
            f"below {len(bt_hist)} to generate crossover signals."
        )

    regime_stress_series = None
    if use_regime_filter:
        hmm_period = "2y" if cached_tf in ("1mo", "3mo", "6mo", "1y") else "5y"
        hmm_bt_res = _cached_hmm_regimes(bt_ticker, hmm_period, 10)
        if hmm_bt_res is None:
            st.warning(
                f"Insufficient history to calibrate HMM regime filter for {bt_ticker}; "
                "running unfiltered backtest."
            )
        else:
            regime_stress_series = hmm_bt_res["regimes"]["p_stress"]

    bt_res = run_strategy_backtest(
        bt_hist,
        strategy=bt_strategy,
        fast_window=fast_w,
        slow_window=slow_w,
        rsi_period=rsi_p,
        oversold=float(rsi_os),
        overbought=float(rsi_ob),
        transaction_cost_bps=float(bt_cost_bps),
        rf_rate=risk_free_rate,
        regime_stress_prob=regime_stress_series,
        stress_threshold=float(stress_thresh),
    )

    if bt_res["warning"]:
        st.warning(bt_res["warning"])

    s_m = bt_res["strategy_metrics"]
    b_m = bt_res["buy_hold_metrics"]
    u_m = bt_res["unfiltered_metrics"]

    st.markdown(f"**{bt_strategy} vs. Buy & Hold ({bt_ticker}, {cached_tf})**")
    if bt_res["regime_filter_active"]:
        st.caption(
            f"HMM Regime Filter Comparison (Threshold: P(Stress) > {stress_thresh:.2f}, 1-day lagged)"
        )
        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("Unfiltered Max DD", f"{bt_res['unfiltered_max_drawdown']:.2f}%")
        fc2.metric(
            "Filtered Max DD",
            f"{bt_res['filtered_max_drawdown']:.2f}%",
            delta=f"Reduction {bt_res['drawdown_reduction_pct']:+.1f}%",
        )
        fc3.metric("Unfiltered Sharpe", f"{u_m['sharpe_ratio']:.2f}")
        fc4.metric(
            "Filtered Sharpe",
            f"{s_m['sharpe_ratio']:.2f}",
            delta=f"{s_m['sharpe_ratio'] - u_m['sharpe_ratio']:+.2f}",
        )

    st.caption("Strategy Performance" + (" (Filtered)" if bt_res["regime_filter_active"] else ""))
    s1, s2, s3 = st.columns(3)
    s1.metric("Total Return", f"{s_m['total_return_pct']:.2f}%", delta=f"{s_m['total_return_pct'] - b_m['total_return_pct']:+.2f}% vs B&H")
    s2.metric("CAGR", f"{s_m['cagr_pct']:.2f}%")
    s3.metric("Sharpe Ratio", f"{s_m['sharpe_ratio']:.2f}")
    s4, s5, s6 = st.columns(3)
    s4.metric("Max Drawdown", f"{s_m['max_drawdown_pct']:.2f}%")
    s5.metric("Win Rate", f"{s_m['win_rate_pct']:.1f}%")
    s6.metric("Total Trades", f"{s_m['num_trades']}")

    st.caption("Buy & Hold Benchmark")
    b1, b2, b3 = st.columns(3)
    b1.metric("B&H Return", f"{b_m['total_return_pct']:.2f}%")
    b2.metric("B&H CAGR", f"{b_m['cagr_pct']:.2f}%")
    b3.metric("B&H Sharpe", f"{b_m['sharpe_ratio']:.2f}")
    b4, b5, b6 = st.columns(3)
    b4.metric("B&H Max DD", f"{b_m['max_drawdown_pct']:.2f}%")
    b5.metric("B&H Win Rate", f"{b_m['win_rate_pct']:.1f}%")
    b6.metric("B&H Trades", f"{b_m['num_trades']}")

    bt_sym = _currency_symbol(bt_ticker)
    fig_bt = go.Figure()
    strat_eq = bt_res["strategy_equity"]
    bh_eq = bt_res["buy_hold_equity"]
    fig_bt.add_trace(go.Scatter(
        x=strat_eq.index,
        y=strat_eq.values,
        mode="lines",
        name=(
            f"{bt_strategy} (HMM Filtered {bt_sym})"
            if bt_res["regime_filter_active"]
            else f"{bt_strategy} ({bt_sym})"
        ),
        line={"color": "#3B82F6", "width": 2.2},
        hovertemplate=f"{bt_sym}%{{y:,.2f}}<extra></extra>",
    ))
    if bt_res["regime_filter_active"]:
        unfilt_eq = bt_res["unfiltered_equity"]
        fig_bt.add_trace(go.Scatter(
            x=unfilt_eq.index,
            y=unfilt_eq.values,
            mode="lines",
            name=f"{bt_strategy} (Unfiltered {bt_sym})",
            line={"color": "#8B5CF6", "width": 1.8, "dash": "dash"},
            hovertemplate=f"{bt_sym}%{{y:,.2f}}<extra></extra>",
        ))
    fig_bt.add_trace(go.Scatter(
        x=bh_eq.index,
        y=bh_eq.values,
        mode="lines",
        name=f"Buy & Hold ({bt_sym})",
        line={"color": "#F59E0B", "width": 1.8, "dash": "dot"},
        hovertemplate=f"{bt_sym}%{{y:,.2f}}<extra></extra>",
    ))
    style_plotly_chart(
        fig_bt,
        title=f"Equity Curve ({bt_sym}10,000 Initial Capital) — {bt_ticker}",
        show_ranges=True,
    )
    fig_bt.update_layout(
        height=420,
        margin={"t": 84, "b": 56, "l": 12, "r": 12},
        yaxis_title=f"Portfolio Value ({bt_sym})",
        yaxis_tickprefix=bt_sym,
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0.5, "xanchor": "center"},
    )
    st.plotly_chart(fig_bt, use_container_width=True)

    trade_log = bt_res["trade_log"]
    with st.expander(f"Trade Log ({len(trade_log)} trades)", expanded=False):
        if trade_log.empty:
            _render_terminal_card(
                "No trades executed during this period with the current parameters.",
                title="Trade Log",
            )
        else:
            log_disp = trade_log.copy()
            log_disp["Entry Date"] = pd.to_datetime(log_disp["Entry Date"]).dt.strftime("%Y-%m-%d")
            log_disp["Exit Date"] = pd.to_datetime(log_disp["Exit Date"]).dt.strftime("%Y-%m-%d")
            styled_log = log_disp.style.format({
                "Entry Price": f"{bt_sym}{{:,.2f}}",
                "Exit Price": f"{bt_sym}{{:,.2f}}",
                "Return %": "{:+.2f}%",
            })
            st.dataframe(styled_log, use_container_width=True, hide_index=True)


if "results_df" in st.session_state:
    df           = st.session_state["results_df"]
    analysis_map = st.session_state["analysis_map"]
    latency      = st.session_state.get("latency", 0.0)
    cached_tf    = timeframe

    hdr_left, export_slot = st.columns([4, 1])
    with hdr_left:
        st.markdown("### Portfolio Intelligence")
    m1, m2, m3, m4 = st.columns(4)

    avg_risk   = df["Risk Score"].mean()
    mean_rsi_val = df["RSI"].dropna().mean()
    mean_rsi_str = f"{mean_rsi_val:.2f}" if pd.notna(mean_rsi_val) else "N/A"

    m1.metric("Coverage",        f"{len(df)} assets")
    m2.metric("Mean RSI",        mean_rsi_str)
    m3.metric("Aggregate Risk",  f"{avg_risk:.1f}%")
    m4.metric("Engine Latency",  f"{latency:.1f}s")

    # Pre-compute portfolio metrics & correlation matrix once for AI Synthesis + Portfolio Risk tabs
    prices_dict = {}
    missing_history_tickers: list[str] = []
    for ticker in df["Ticker"]:
        hist = get_stock_history(ticker, period=cached_tf)
        if not hist.empty and "Close" in hist.columns:
            prices_dict[ticker] = hist["Close"]
        else:
            missing_history_tickers.append(str(ticker))

    if missing_history_tickers:
        st.warning(
            f"Historical price data unavailable for {', '.join(missing_history_tickers)} "
            f"({cached_tf}); excluded from portfolio return and risk calculations."
        )

    returns_df = pd.DataFrame()
    portfolio_metrics = None
    corr_df = pd.DataFrame()
    data_quality: dict | None = None
    active_weights: dict[str, float] = {}
    opt_res: dict | None = None
    mc_res: dict | None = None
    stress_results: list[dict] = []

    if prices_dict:
        aligned_prices_df, data_quality = validate_and_align_prices(prices_dict, method="inner")
        if not aligned_prices_df.empty:
            returns_df = compute_returns(aligned_prices_df)
        if not returns_df.empty:
            bench_hist = get_benchmark_history(selected_benchmark, period=cached_tf)
            bench_returns = None
            if not bench_hist.empty and "Close" in bench_hist.columns:
                bench_aligned_df, _ = validate_and_align_prices(
                    {selected_benchmark: bench_hist["Close"]},
                    method="inner",
                )
                if not bench_aligned_df.empty:
                    bench_ret_df = compute_returns(bench_aligned_df)
                    if not bench_ret_df.empty:
                        bench_returns = bench_ret_df[selected_benchmark]

            if bench_returns is None:
                data_quality["warnings"].append(
                    f"Benchmark data unavailable for {selected_benchmark}; Beta will be N/A."
                )
            else:
                common_idx = returns_df.index.intersection(bench_returns.index)
                union_len = len(returns_df.index.union(bench_returns.index))
                dropped_bench = union_len - len(common_idx)
                if union_len > 0:
                    bench_drop_pct = (dropped_bench / union_len) * 100.0
                    if bench_drop_pct > CALENDAR_DROP_WARNING_PCT:
                        data_quality["warnings"].append(
                            f"Benchmark ({selected_benchmark}) calendar mismatch: {dropped_bench} of "
                            f"{union_len} return dates ({bench_drop_pct:.1f}% > "
                            f"{CALENDAR_DROP_WARNING_PCT:.1f}%) do not overlap with portfolio days."
                        )

            snapshot_weights = (st.session_state.get("analyzed_config") or {}).get("weights") or {}
            active_weights = {
                t: raw_weights.get(t, snapshot_weights.get(t, 1.0))
                for t in returns_df.columns
            }
            if sum(active_weights.values()) <= 0:
                active_weights = {t: 1.0 for t in returns_df.columns}

            portfolio_metrics = compute_portfolio_metrics(
                returns_df,
                active_weights,
                benchmark_returns=bench_returns,
                risk_free_rate=risk_free_rate,
            )
            corr_df = compute_correlation_matrix(returns_df)

    if data_quality:
        for dq_warn in data_quality.get("warnings", []):
            st.warning(f"**Data Integrity Guardrail:** {dq_warn}")
        if not data_quality.get("warnings") and data_quality.get("dropped_dates_count", 0) > 0:
            _render_terminal_card(
                f"Calendar alignment ({data_quality['method']}): "
                f"{data_quality['aligned_rows']} aligned trading days "
                f"({data_quality['dropped_dates_count']} non-overlapping dates dropped).",
                title="Calendar Alignment",
            )

    tab_market, tab_tech, tab_ai, tab_risk, tab_opt, tab_regime, tab_backtest = st.tabs(
        [
            "Market",
            "Charts",
            "AI Analyst",
            "Risk",
            "Optimizer",
            "Regimes",
            "Backtest",
        ]
    )

    with tab_market:
        st.markdown("### Market Overview & Asset Comparison")
        col_table, col_risk = st.columns([2, 1])

        with col_table:
            display_df = df.drop(columns=["News"]).copy()
            styled = display_df.style.format(
                {"RSI": "{:.2f}", "Risk Score": "{:.0f}"},
                na_rep="N/A",
            )
            for idx, row_ticker in display_df["Ticker"].items():
                sym = _currency_symbol(str(row_ticker))
                styled = styled.format(
                    {"Price": f"{sym}{{:,.2f}}", "MA50": f"{sym}{{:,.2f}}"},
                    subset=pd.IndexSlice[[idx], ["Price", "MA50"]],
                    na_rep="N/A",
                )
            st.dataframe(styled, use_container_width=True, hide_index=True)

        with col_risk:
            fig_risk = px.bar(
                df,
                x="Ticker",
                y="Risk Score",
                color="Risk Score",
                color_continuous_scale=[[0.0, "#10B981"], [0.5, "#F59E0B"], [1.0, "#EF4444"]],
            )
            style_plotly_chart(
                fig_risk,
                title="Risk Exposure Index",
                show_ranges=False,
                hovermode="closest",
                spikes=False,
            )
            fig_risk.update_layout(
                height=320,
                margin={"t": 48, "b": 10, "l": 10, "r": 10},
                coloraxis_colorbar={"title": "Score"},
            )
            st.plotly_chart(fig_risk, use_container_width=True)

    with tab_tech:
        st.markdown("### High-Fidelity Price Action")
        for i, ticker in enumerate(df["Ticker"]):
            with st.expander(f"TECHNICAL CHART: {ticker}", expanded=(i == 0)):
                hist = get_stock_history(ticker, period=cached_tf)

                if hist.empty:
                    st.warning(f"No charting data available for {ticker} in the selected timeframe.")
                    continue

                chart_hist = hist.copy()
                if isinstance(chart_hist.index, pd.DatetimeIndex):
                    idx_vals = chart_hist.index
                    if idx_vals.tz is not None:
                        idx_vals = idx_vals.tz_localize(None)
                    chart_hist.index = idx_vals.normalize()

                tech_sym = _currency_symbol(ticker)
                fig = go.Figure(data=[go.Candlestick(
                    x=chart_hist.index,
                    open=chart_hist["Open"],
                    high=chart_hist["High"],
                    low=chart_hist["Low"],
                    close=chart_hist["Close"],
                    increasing_line_color="#10B981",
                    decreasing_line_color="#EF4444",
                    increasing_fillcolor="rgba(16, 185, 129, 0.7)",
                    decreasing_fillcolor="rgba(239, 68, 68, 0.7)",
                    name="Price",
                )])

                if len(chart_hist) >= 20:
                    fig.add_trace(go.Scatter(
                        x=chart_hist.index,
                        y=chart_hist["Close"].rolling(window=20).mean(),
                        line={"color": "#3B82F6", "width": 1.6},
                        name="MA20",
                        hovertemplate=f"{tech_sym}%{{y:,.2f}}<extra></extra>",
                    ))

                if len(chart_hist) >= 50:
                    fig.add_trace(go.Scatter(
                        x=chart_hist.index,
                        y=chart_hist["Close"].rolling(window=50).mean(),
                        line={"color": "#F59E0B", "width": 1.6, "dash": "dot"},
                        name="MA50",
                        hovertemplate=f"{tech_sym}%{{y:,.2f}}<extra></extra>",
                    ))

                style_plotly_chart(
                    fig,
                    title=f"{ticker} Price Action ({cached_tf})",
                    show_ranges=True,
                )
                if isinstance(chart_hist.index, pd.DatetimeIndex) and not chart_hist.index.dayofweek.isin([5, 6]).any():
                    fig.update_xaxes(rangebreaks=[{"bounds": ["sat", "mon"]}])
                fig.update_layout(
                    xaxis_rangeslider_visible=False,
                    height=440,
                    margin={"t": 84, "b": 56, "l": 12, "r": 12},
                    yaxis_title=f"Price ({tech_sym})",
                    yaxis_tickprefix=tech_sym,
                    legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0.5, "xanchor": "center"},
                )
                st.plotly_chart(fig, use_container_width=True)

    with tab_ai:
        _render_ai_tab_fragment(
            df=df,
            analysis_map=analysis_map,
            portfolio_metrics=portfolio_metrics,
            corr_df=corr_df,
            cached_tf=cached_tf,
            selected_benchmark=selected_benchmark,
            risk_free_rate=risk_free_rate,
        )

    with tab_risk:
        st.markdown("### Portfolio Risk & Benchmark Analytics")
        if not prices_dict:
            st.warning("Insufficient historical price data to compute portfolio risk metrics.")
        else:
            if returns_df.empty or portfolio_metrics is None:
                st.warning("Not enough overlapping trading days to compute portfolio returns.")
            else:
                metrics = portfolio_metrics

                if metrics["warning"]:
                    st.warning(metrics["warning"])

                eff_str = " · ".join(
                    f"{t}: {w * 100:.1f}%" for t, w in metrics["effective_weights"].items()
                )
                st.caption(
                    f"Effective Weights: {eff_str} | "
                    f"Benchmark: {selected_benchmark} | "
                    f"Rf: {risk_free_rate * 100:.2f}% | "
                    f"Ann. Return: {metrics['annualized_return'] * 100:.2f}% | "
                    f"Ann. Vol: {metrics['annualized_vol'] * 100:.2f}% | "
                    f"Trading Days: {metrics['trading_days']}"
                )

                k1, k2, k3 = st.columns(3)
                k1.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")
                k2.metric("Sortino Ratio", f"{metrics['sortino_ratio']:.2f}")
                k3.metric("Max Drawdown", f"{metrics['max_drawdown'] * 100:.2f}%")
                k4, k5 = st.columns(2)
                k4.metric(
                    f"Beta (vs {selected_benchmark})",
                    f"{metrics['beta']:.2f}" if metrics["beta"] is not None else "N/A",
                )
                k5.metric("95% Historical VaR", f"{metrics['var_95'] * 100:.2f}%")

                col_cum, col_dd = st.columns(2)
                with col_cum:
                    fig_cum = go.Figure()
                    port_cum = metrics["cumulative_returns"] * 100
                    fig_cum.add_trace(go.Scatter(
                        x=port_cum.index,
                        y=port_cum.values,
                        mode="lines",
                        name="Portfolio",
                        line={"color": "#3B82F6", "width": 2.2},
                    ))
                    if metrics["benchmark_cumulative_returns"] is not None:
                        bench_cum = metrics["benchmark_cumulative_returns"] * 100
                        fig_cum.add_trace(go.Scatter(
                            x=bench_cum.index,
                            y=bench_cum.values,
                            mode="lines",
                            name=selected_benchmark,
                            line={"color": "#F59E0B", "width": 1.8, "dash": "dot"},
                        ))
                    style_plotly_chart(
                        fig_cum,
                        title=f"Cumulative Return: Portfolio vs {selected_benchmark} (%)",
                        show_ranges=True,
                    )
                    fig_cum.update_layout(
                        height=380,
                        margin={"t": 84, "b": 56, "l": 12, "r": 12},
                        yaxis_title="Return (%)",
                        yaxis_ticksuffix="%",
                        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "x": 0.5, "xanchor": "center"},
                    )
                    st.plotly_chart(fig_cum, use_container_width=True)

                with col_dd:
                    dd_pct = metrics["drawdown_series"] * 100
                    fig_dd = go.Figure()
                    fig_dd.add_trace(go.Scatter(
                        x=dd_pct.index,
                        y=dd_pct.values,
                        mode="lines",
                        fill="tozeroy",
                        name="Drawdown",
                        line={"color": "#EF4444", "width": 1.6},
                        fillcolor="rgba(239, 68, 68, 0.18)",
                    ))
                    style_plotly_chart(
                        fig_dd,
                        title="Underwater Drawdown (%)",
                        show_ranges=True,
                    )
                    fig_dd.update_layout(
                        height=380,
                        margin={"t": 84, "b": 24, "l": 12, "r": 12},
                        yaxis_title="Drawdown (%)",
                        yaxis_ticksuffix="%",
                    )
                    st.plotly_chart(fig_dd, use_container_width=True)

                if len(returns_df.columns) < 2:
                    _render_terminal_card(
                        "Add at least two valid assets to compute a multi-asset return correlation matrix.",
                        title="Single-Asset Correlation Notice",
                    )
                else:
                    fig_corr = px.imshow(
                        corr_df,
                        text_auto=".2f",
                        color_continuous_scale=[[0.0, "#EF4444"], [0.5, "#111622"], [1.0, "#3B82F6"]],
                        zmin=-1,
                        zmax=1,
                    )
                    style_plotly_chart(
                        fig_corr,
                        title="Asset Return Correlation Matrix",
                        show_ranges=False,
                        hovermode="closest",
                        spikes=False,
                    )
                    fig_corr.update_layout(
                        height=390,
                        margin={"t": 48, "b": 12, "l": 12, "r": 12},
                    )
                    st.plotly_chart(fig_corr, use_container_width=True)

    with tab_opt:
        _render_opt_tab_fragment(
            returns_df=returns_df,
            portfolio_metrics=portfolio_metrics,
            active_weights=active_weights,
            risk_free_rate=risk_free_rate,
        )

    with tab_regime:
        _render_regime_tab_fragment(df=df)

    with tab_backtest:
        _render_backtest_tab_fragment(
            df=df,
            cached_tf=cached_tf,
            risk_free_rate=risk_free_rate,
        )

    if portfolio_metrics is not None:
        use_lw_export = bool(st.session_state.get("use_ledoit_wolf_shrinkage", False))
        export_weights_items = tuple(sorted((str(k), float(v)) for k, v in active_weights.items()))
        if not returns_df.empty and len(returns_df) >= 2:
            if len(returns_df.columns) >= 2:
                opt_res, _ = _cached_optimize_portfolio(returns_df, risk_free_rate, use_lw_export)
            mc_res, _ = _cached_monte_carlo(returns_df, export_weights_items, use_lw_export)
            max_w_items = (
                tuple(sorted((str(k), float(v)) for k, v in opt_res["max_sharpe"]["weights"].items()))
                if opt_res is not None
                else export_weights_items
            )
            stress_results = _cached_stress_tests(
                tuple(str(c) for c in returns_df.columns),
                export_weights_items,
                max_w_items,
            )

        tearsheet_html = generate_tearsheet_html(
            portfolio_metrics=portfolio_metrics,
            tickers=list(returns_df.columns),
            weights=portfolio_metrics["effective_weights"],
            benchmark=selected_benchmark,
            risk_free_rate=risk_free_rate,
            date_range=data_quality.get("date_range") if data_quality else None,
            data_quality=data_quality,
            optimization_results=opt_res,
            stress_results=stress_results,
            mc_results=mc_res,
        )
        tearsheet_md = generate_tearsheet_markdown(
            portfolio_metrics=portfolio_metrics,
            tickers=list(returns_df.columns),
            weights=portfolio_metrics["effective_weights"],
            benchmark=selected_benchmark,
            risk_free_rate=risk_free_rate,
            date_range=data_quality.get("date_range") if data_quality else None,
            data_quality=data_quality,
            optimization_results=opt_res,
            stress_results=stress_results,
            mc_results=mc_res,
        )
        with export_slot, st.popover("Export Tear-Sheet", use_container_width=True):
            st.download_button(
                label="Download HTML Tear-Sheet",
                data=tearsheet_html,
                file_name="quantinsight_tearsheet.html",
                mime="text/html",
                use_container_width=True,
            )
            st.download_button(
                label="Download Markdown Tear-Sheet",
                data=tearsheet_md,
                file_name="quantinsight_tearsheet.md",
                mime="text/markdown",
                use_container_width=True,
            )

else:
    st.html(
        "<div class='welcome-panel'>"
        "<div class='section-kicker'>Terminal Ready</div>"
        "<h3 style='margin:0 0 6px 0;color:#F9FAFB;font-weight:600;'>Quantitative Portfolio &amp; Risk Workspace</h3>"
        "<p style='margin:0;color:#9CA3AF;font-size:14px;'>"
        "Select a quick-load preset or enter custom tickers in the sidebar, then click "
        "<strong style='color:#E5E7EB;'>EXECUTE ANALYSIS</strong> to initialize the multi-module pipeline."
        "</p>"
        "<div class='welcome-grid'>"
        "<div class='welcome-card'>"
        "<div class='welcome-card-title'>Market &amp; Technicals</div>"
        "<div class='welcome-card-desc'>Cached 5-min price feeds, Wilder EMA RSI-14, MA20/MA50 overlays, and interactive candlestick charts.</div>"
        "</div>"
        "<div class='welcome-card'>"
        "<div class='welcome-card-title'>Portfolio Risk &amp; Optimization</div>"
        "<div class='welcome-card-desc'>Markowitz efficient frontier, Ledoit-Wolf shrinkage, 1,000-path Monte Carlo GBM, PCA, and crisis stress tests.</div>"
        "</div>"
        "<div class='welcome-card'>"
        "<div class='welcome-card-title'>HMM Regimes &amp; Vol Forecast</div>"
        "<div class='welcome-card-desc'>Walk-forward causal 3-state Gaussian HMM regime filtering and HMM-to-MLP volatility forecasting vs. EWMA.</div>"
        "</div>"
        "<div class='welcome-card'>"
        "<div class='welcome-card-title'>Grounded AI &amp; Backtester</div>"
        "<div class='welcome-card-desc'>Gemini portfolio synthesis with ticker news grounding plus 1-day anti-lookahead strategy backtesting.</div>"
        "</div>"
        "</div>"
        "</div>"
    )
