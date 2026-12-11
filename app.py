

from dotenv import load_dotenv

load_dotenv()

import time
from datetime import datetime
from datetime import time as dtime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objs as go
import pytz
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

st.set_page_config(
    page_title="QuantInsight | Pro Terminal",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    /* Main Background & Font */
    .main { background-color: #0e1117; font-family: 'Inter', sans-serif; }

    /* Metric Card Styling */
    .stMetric {
        background: rgba(255, 255, 255, 0.05);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: transform 0.3s ease;
    }
    .stMetric:hover { transform: translateY(-5px); border-color: #00d4ff; }

    /* Header Gradient */
    .header-text {
        font-weight: 800;
        background: -webkit-linear-gradient(#00d4ff, #005fb8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 42px;
        line-height: 1.1;
    }

    /* Status Labels */
    .status-low  { color: #00ff88; font-weight: bold; }
    .status-mod  { color: #ffaa00; font-weight: bold; }
    .status-high { color: #ff4b4b; font-weight: bold; }

    /* Sidebar override — keep accent consistent */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_hmm_regimes(
    ticker: str,
    period: str,
    vol_window: int,
) -> dict | None:
    hist = get_stock_history(ticker, period=period)
    if hist.empty or "Close" not in hist.columns or len(hist) < 40:
        return None
    return fit_hmm_regimes(hist, vol_window=vol_window, seed=42)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_vol_forecast(
    ticker: str,
    period: str,
    vol_window: int,
) -> dict | None:
    hist = get_stock_history(ticker, period=period)
    if hist.empty or "Close" not in hist.columns or len(hist) < 90:
        return None
    try:
        return forecast_volatility_mlp(hist, vol_window=vol_window, seed=42)
    except ValueError:
        return None


def _now_et() -> datetime:
    return datetime.now(pytz.timezone("US/Eastern"))


def _market_status(now_et: datetime | None = None) -> str:
    if now_et is None:
        now_et = _now_et()
    market_open  = dtime(9, 30)
    market_close = dtime(16, 0)
    is_open = (
        now_et.weekday() < 5 and
        market_open <= now_et.time() < market_close
    )
    return "OPEN" if is_open else "CLOSED"


def _reset_equal_weights(tickers: list[str]) -> None:
    if not tickers:
        return
    eq = round(100.0 / len(tickers), 2)
    for t in tickers:
        st.session_state[f"weight_{t}"] = eq


def _apply_max_sharpe_weights(weights_map: dict[str, float]) -> None:
    for ticker, weight in weights_map.items():
        st.session_state[f"weight_{ticker}"] = round(float(weight) * 100.0, 2)


def _on_benchmark_change() -> None:
    sel = st.session_state.get("selected_benchmark", "SPY")
    st.session_state["risk_free_rate_pct"] = round(
        get_default_risk_free_rate(sel) * 100.0, 2
    )


st.session_state.setdefault("selected_benchmark", "SPY")
st.session_state.setdefault(
    "risk_free_rate_pct",
    round(get_default_risk_free_rate(st.session_state["selected_benchmark"]) * 100.0, 2),
)


with st.sidebar:
    st.markdown("## 📈 QuantInsight")
    st.markdown("<h2 style='color:#00d4ff;'>Terminal Config</h2>", unsafe_allow_html=True)

    tickers_input = st.text_input(
        "Asset Tickers",
        value="AAPL, TSLA, NVDA",
        help="Comma-separated tickers (e.g. AAPL, NVDA, RELIANCE.NS, BTC-USD)",
    )
    timeframe = st.select_slider(
        "Chart Horizon",
        options=["1mo", "3mo", "6mo", "1y"],
        value="3mo",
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

    sidebar_tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    raw_weights: dict[str, float] = {}
    if sidebar_tickers:
        with st.expander("⚖️ Portfolio Weights", expanded=True):
            default_w = round(100.0 / len(sidebar_tickers), 2)
            for t in sidebar_tickers:
                raw_weights[t] = st.number_input(
                    f"{t} weight",
                    min_value=0.0,
                    max_value=100.0,
                    value=default_w,
                    step=5.0,
                    key=f"weight_{t}",
                )
            st.button(
                "Reset Equal Weights",
                use_container_width=True,
                on_click=_reset_equal_weights,
                args=(sidebar_tickers,),
            )
            total_w = sum(raw_weights.values())
            if total_w > 0:
                eff_str = " · ".join(
                    f"{t} {w / total_w * 100:.1f}%" for t, w in raw_weights.items()
                )
                st.caption(f"Normalized: {eff_str}")
            else:
                st.caption("All weights 0 — defaulting to equal weights.")

    st.markdown("---")
    analyze_btn = st.button("⚡ EXECUTE ANALYSIS", use_container_width=True, type="primary")

    st.markdown("---")
   
    st.caption(
        "⚠️ **Not financial advice.** This tool is for educational and "
        "research purposes only. Do not make investment decisions based solely "
        "on this output."
    )


col_h1, col_h2 = st.columns([2, 1])
with col_h1:
    st.markdown('<p class="header-text">QuantInsight Pro</p>', unsafe_allow_html=True)

    now_et = _now_et()
    mkt_status = _market_status(now_et)
    mkt_color  = "#00ff88" if mkt_status == "OPEN" else "#ff4b4b"
    st.markdown(
        f"**Session:** `{now_et.strftime('%Y-%m-%d %H:%M')} ET` &nbsp;|&nbsp; "
        f"**Market:** <span style='color:{mkt_color};font-weight:bold;'>{mkt_status}</span>",
        unsafe_allow_html=True,
    )


if analyze_btn:
   
    raw = tickers_input.strip()
    if not raw:
        st.toast("Error: No tickers provided", icon="❌")
      
    else:
        ticker_list = [t.strip().upper() for t in raw.split(",") if t.strip()]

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

            results.append({
                "Ticker":     ticker,
                "Price":      float(data.get("price", 0.0)),
                "RSI":        float(data.get("rsi",   0.0)),
                "MA50":       float(data.get("ma50",  0.0)),
                "Risk Score": score,
                "News":       get_news(ticker) or "",
            })
            progress_bar.progress((idx + 1) / len(ticker_list))

        latency = time.time() - t_start   

        status_text.empty()
        progress_bar.empty()

        if not results:
            st.error("Could not resolve any valid tickers. Please check your input.")
         
            st.session_state.pop("results_df",    None)
            st.session_state.pop("analysis_map",  None)
            st.session_state.pop("latency",       None)
            st.session_state.pop("timeframe",     None)
            st.session_state.pop("portfolio_analysis", None)
            st.session_state.pop("portfolio_analysis_key", None)
        else:
            df = pd.DataFrame(results)
          
            st.session_state["results_df"]   = df
            st.session_state["analysis_map"] = analysis_map
            st.session_state["latency"]      = latency
            st.session_state["timeframe"]    = timeframe
            st.session_state.pop("portfolio_analysis", None)
            st.session_state.pop("portfolio_analysis_key", None)


if "results_df" in st.session_state:
    df           = st.session_state["results_df"]
    analysis_map = st.session_state["analysis_map"]
    latency      = st.session_state.get("latency", 0.0)
    cached_tf    = st.session_state.get("timeframe", timeframe)

   
    st.markdown("### 📊 Portfolio Intelligence")
    m1, m2, m3, m4 = st.columns(4)

    avg_risk   = df["Risk Score"].mean()
    risk_color = "normal" if avg_risk < 60 else "inverse"

    m1.metric("Coverage",        f"{len(df)} assets")
    m2.metric("Mean RSI",        f"{df['RSI'].mean():.2f}", delta_color=risk_color)
    m3.metric("Aggregate Risk",  f"{avg_risk:.1f}%")
    m4.metric("Engine Latency",  f"{latency:.1f}s")   # QW-3: real value

    # Pre-compute portfolio metrics & correlation matrix once for AI Synthesis + Portfolio Risk tabs
    prices_dict = {}
    for ticker in df["Ticker"]:
        hist = get_stock_history(ticker, period=cached_tf)
        if not hist.empty and "Close" in hist.columns:
            prices_dict[ticker] = hist["Close"]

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

            active_weights = {t: raw_weights.get(t, 1.0) for t in returns_df.columns}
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
            st.warning(f"⚠️ **Data Integrity Guardrail:** {dq_warn}")
        if not data_quality.get("warnings") and data_quality.get("dropped_dates_count", 0) > 0:
            st.info(
                f"ℹ️ Calendar alignment ({data_quality['method']}): "
                f"{data_quality['aligned_rows']} aligned trading days "
                f"({data_quality['dropped_dates_count']} non-overlapping dates dropped)."
            )

    export_slot = st.container()

    tab_market, tab_tech, tab_ai, tab_risk, tab_opt, tab_regime, tab_backtest = st.tabs(
        [
            "📈 Market View",
            "📉 Technical Terminal",
            "🤖 AI Quant Reasoning",
            "📊 Portfolio Risk",
            "🧪 Portfolio Optimization & Risk Lab",
            "🧠 Market Regime Lab (HMM)",
            "⏪ Strategy Backtest",
        ]
    )

    with tab_market:
        col_table, col_risk = st.columns([2, 1])

        with col_table:
            st.markdown("**Active Asset Comparison**")

            display_df = df.drop(columns=["News"]).copy()
            styled = display_df.style.format({
                "Price":      "${:.2f}",
                "RSI":        "{:.2f}",
                "MA50":       "${:.2f}",
                "Risk Score": "{:.0f}",
            })
            st.dataframe(styled, use_container_width=True, hide_index=True)

        with col_risk:
            fig_risk = px.bar(
                df, x="Ticker", y="Risk Score",
                color="Risk Score",
                color_continuous_scale="RdYlGn_r",
                title="Risk Exposure Index",
            )
            fig_risk.update_layout(
                template="plotly_dark",
                height=300,
                margin={"t": 40, "b": 0, "l": 0, "r": 0},
                coloraxis_colorbar={"title": "Risk Score"},
            )
            st.plotly_chart(fig_risk, use_container_width=True)

    with tab_tech:
        st.markdown("**High-Fidelity Price Action**")
        for i, ticker in enumerate(df["Ticker"]):
            
            with st.expander(f"TECHNICAL CHART: {ticker}", expanded=(i == 0)):

                
                hist = get_stock_history(ticker, period=cached_tf)

                if hist.empty:
                    st.warning(f"No charting data available for {ticker} in the selected timeframe.")
                    continue

                fig = go.Figure(data=[go.Candlestick(
                    x=hist.index,
                    open=hist["Open"], high=hist["High"],
                    low=hist["Low"],   close=hist["Close"],
                    name="Price",
                )])

                
                if len(hist) >= 20:
                    fig.add_trace(go.Scatter(
                        x=hist.index,
                        y=hist["Close"].rolling(window=20).mean(),
                        line={"color": "#00d4ff", "width": 1.5},
                        name="MA20",
                    ))

             
                if len(hist) >= 50:
                    fig.add_trace(go.Scatter(
                        x=hist.index,
                        y=hist["Close"].rolling(window=50).mean(),
                        line={"color": "#ffaa00", "width": 1.5, "dash": "dot"},
                        name="MA50",
                    ))

                fig.update_layout(
                    template="plotly_dark",
                    xaxis_rangeslider_visible=False,
                    height=420,
                    margin={"t": 10, "b": 0, "l": 10, "r": 10},
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
                )
                st.plotly_chart(fig, use_container_width=True)

   
    with tab_ai:
        st.markdown("### 🧠 Portfolio-Level Grounded Synthesis")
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
            if (
                "portfolio_analysis" not in st.session_state
                or st.session_state.get("portfolio_analysis_key") != cache_sig
            ):
                ticker_payload = {}
                for _, row in df.iterrows():
                    t = row["Ticker"]
                    a_out = analysis_map.get(t, {})
                    ticker_payload[t] = {
                        "price": row["Price"],
                        "rsi": row["RSI"],
                        "ma50": row["MA50"],
                        "risk_score": a_out.get("risk_score", row["Risk Score"]),
                        "verdict": a_out.get("verdict", "HOLD"),
                        "news": row["News"],
                    }
                with st.spinner("Synthesizing portfolio-level AI analysis…"):
                    st.session_state["portfolio_analysis"] = run_portfolio_analysis(
                        portfolio_metrics,
                        correlation_matrix=corr_df,
                        ticker_data=ticker_payload,
                    )
                    st.session_state["portfolio_analysis_key"] = cache_sig

            portfolio_out = st.session_state["portfolio_analysis"]
            p_verdict = portfolio_out.get("portfolio_verdict", "BALANCED")
            verdict_colors = {
                "BALANCED": "#00ff88",
                "DEFENSIVE": "#00d4ff",
                "CONCENTRATED": "#ffaa00",
                "AGGRESSIVE": "#ff4b4b",
            }
            v_color = verdict_colors.get(p_verdict, "#00d4ff")

            st.markdown(
                f"**Portfolio Verdict:** "
                f"<span style='background:{v_color}22; color:{v_color}; border:1px solid {v_color}; "
                f"padding:2px 10px; border-radius:6px; font-weight:700;'>{p_verdict}</span>",
                unsafe_allow_html=True,
            )
            if portfolio_out.get("fallback"):
                st.caption("⚠️ Grounded heuristic fallback (AI API unavailable)")

            st.info(f"**Executive Summary:** {portfolio_out.get('executive_summary', '—')}")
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
                    st.caption("⚠️ Heuristic fallback (AI API unavailable)")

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
                        for line in [l.strip() for l in news_txt.split(". ") if len(l.strip()) > 15][:5]:
                            st.caption(f"• {line}")
                    else:
                        st.caption("No news available.")

            with c2:
                st.markdown("**🤖 AI Intelligence Feed**")
                role_note = ticker_commentary.get(ticker)
                if reasoning:
                    feed_body = (
                        f"**RSI:** {reasoning.get('rsi_insight', '—')}\n\n"
                        f"**Trend:** {reasoning.get('trend_insight', '—')}\n\n"
                        f"**Sentiment:** {reasoning.get('sentiment_insight', '—')}"
                    )
                    if role_note:
                        feed_body += f"\n\n**Portfolio Role:** {role_note}"
                    st.info(feed_body)
                elif role_note:
                    st.info(f"**Portfolio Role:** {role_note}")
                else:
                    st.info("No AI reasoning available.")

    with tab_risk:
        st.markdown("**Portfolio Risk & Benchmark Analytics**")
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

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")
                k2.metric("Sortino Ratio", f"{metrics['sortino_ratio']:.2f}")
                k3.metric("Max Drawdown", f"{metrics['max_drawdown'] * 100:.2f}%")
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
                        line={"color": "#00d4ff", "width": 2},
                    ))
                    if metrics["benchmark_cumulative_returns"] is not None:
                        bench_cum = metrics["benchmark_cumulative_returns"] * 100
                        fig_cum.add_trace(go.Scatter(
                            x=bench_cum.index,
                            y=bench_cum.values,
                            mode="lines",
                            name=selected_benchmark,
                            line={"color": "#ffaa00", "width": 2, "dash": "dot"},
                        ))
                    fig_cum.update_layout(
                        title=f"Cumulative Return: Portfolio vs {selected_benchmark} (%)",
                        template="plotly_dark",
                        height=360,
                        margin={"t": 40, "b": 10, "l": 10, "r": 10},
                        yaxis_title="Return (%)",
                        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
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
                        line={"color": "#ff4b4b", "width": 1.5},
                        fillcolor="rgba(255, 75, 75, 0.25)",
                    ))
                    fig_dd.update_layout(
                        title="Underwater Drawdown (%)",
                        template="plotly_dark",
                        height=360,
                        margin={"t": 40, "b": 10, "l": 10, "r": 10},
                        yaxis_title="Drawdown (%)",
                    )
                    st.plotly_chart(fig_dd, use_container_width=True)

                corr_df = compute_correlation_matrix(returns_df)
                fig_corr = px.imshow(
                    corr_df,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Asset Return Correlation Matrix",
                )
                fig_corr.update_layout(
                    template="plotly_dark",
                    height=380,
                    margin={"t": 40, "b": 10, "l": 10, "r": 10},
                )
                st.plotly_chart(fig_corr, use_container_width=True)

    with tab_opt:
        st.markdown("### 🧪 Portfolio Optimization & Risk Lab")
        if returns_df.empty or portfolio_metrics is None or len(returns_df) < 2:
            st.warning(
                "Insufficient overlapping historical return data (minimum 2 trading days) "
                "to run optimization and risk simulations."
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

            t_opt_start = time.perf_counter()
            opt_res = optimize_portfolio(
                returns_df,
                risk_free_rate=risk_free_rate,
                use_ledoit_wolf=use_ledoit_wolf,
                n_frontier_points=30,
            )
            markowitz_ms = (time.perf_counter() - t_opt_start) * 1000.0

            max_sharpe_info = opt_res["max_sharpe"]
            min_vol_info = opt_res["min_volatility"]
            frontier_pts = opt_res["efficient_frontier"]

            with ctrl_btn:
                st.button(
                    "Apply Max Sharpe Weights",
                    on_click=_apply_max_sharpe_weights,
                    args=(max_sharpe_info["weights"],),
                    type="primary",
                    use_container_width=True,
                )

            # Compute Current portfolio coordinates on the same annualized mean/cov basis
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

            # 1. Interactive Plotly Efficient Frontier Scatter
            fig_ef = go.Figure()
            fig_ef.add_trace(
                go.Scatter(
                    x=[pt["volatility"] * 100.0 for pt in frontier_pts],
                    y=[pt["return"] * 100.0 for pt in frontier_pts],
                    mode="lines+markers",
                    name="Efficient Frontier",
                    marker={"size": 6, "color": [pt["sharpe"] for pt in frontier_pts], "colorscale": "Viridis"},
                    line={"color": "rgba(255, 255, 255, 0.35)", "width": 2},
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
                    marker={"size": 14, "color": "#00d4ff", "symbol": "diamond"},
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
                    marker={"size": 16, "color": "#00ff88", "symbol": "star"},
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
                    marker={"size": 14, "color": "#ffaa00", "symbol": "triangle-up"},
                    hovertemplate=(
                        f"Vol: {min_vol_info['volatility'] * 100:.2f}%<br>"
                        f"Return: {min_vol_info['return'] * 100:.2f}%<br>"
                        f"Sharpe: {min_vol_info['sharpe']:.2f}<extra>Min Volatility</extra>"
                    ),
                )
            )
            fig_ef.update_layout(
                title="Markowitz Efficient Frontier (Long-Only)",
                template="plotly_dark",
                height=420,
                margin={"t": 45, "b": 10, "l": 10, "r": 10},
                xaxis_title="Annualized Volatility (%)",
                yaxis_title="Expected Annualized Return (%)",
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
            )
            st.plotly_chart(fig_ef, use_container_width=True)

            # 2. Vectorized Monte Carlo GBM (1,000 paths x 252 trading days)
            t_mc_start = time.perf_counter()
            mc_res = run_monte_carlo_gbm(
                returns_df,
                active_weights,
                n_paths=1000,
                n_days=TRADING_DAYS_PER_YEAR,
                seed=42,
                use_ledoit_wolf=use_ledoit_wolf,
            )
            monte_carlo_ms = (time.perf_counter() - t_mc_start) * 1000.0

            st.markdown("#### 🎲 Monte Carlo GBM Simulation (1,000 Paths × 252 Trading Days)")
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
                    line={"color": "#00ff88", "width": 1.5, "dash": "dash"},
                )
            )
            fig_mc.add_trace(
                go.Scatter(
                    x=mc_days,
                    y=p5_pct,
                    mode="lines",
                    name="5th Percentile",
                    fill="tonexty",
                    fillcolor="rgba(0, 212, 255, 0.16)",
                    line={"color": "#ff4b4b", "width": 1.5, "dash": "dash"},
                )
            )
            fig_mc.add_trace(
                go.Scatter(
                    x=mc_days,
                    y=p50_pct,
                    mode="lines",
                    name="50th Percentile (Median)",
                    line={"color": "#00d4ff", "width": 2.5},
                )
            )
            fig_mc.update_layout(
                title="Simulated 1-Year Cumulative Return Fan Chart (%)",
                template="plotly_dark",
                height=380,
                margin={"t": 45, "b": 10, "l": 10, "r": 10},
                xaxis_title="Trading Days",
                yaxis_title="Cumulative Return (%)",
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
            )
            st.plotly_chart(fig_mc, use_container_width=True)

            # 3. PCA Variance Decomposition & Historical Stress Tests
            col_pca, col_stress = st.columns(2)
            with col_pca:
                st.markdown("#### 🧬 PCA Variance Decomposition")
                pca_res = compute_pca_decomposition(returns_df)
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
                    title="Principal Component Variance Share",
                    text_auto=".1f",
                    color="Explained Variance (%)",
                    color_continuous_scale="Teal",
                )
                fig_pca.update_layout(
                    template="plotly_dark",
                    height=340,
                    margin={"t": 45, "b": 10, "l": 10, "r": 10},
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig_pca, use_container_width=True)

                pc1_str = " · ".join(
                    f"{a}: {v:+.2f}" for a, v in pca_res["top_component_loadings"].items()
                )
                st.caption(f"**PC1 Loadings:** {pc1_str}")

            with col_stress:
                st.markdown("#### ⚡ Historical Stress-Test Comparison")
                stress_prices_dict = {}
                for ticker in returns_df.columns:
                    long_hist = get_stock_history(ticker, period="10y")
                    if not long_hist.empty and "Close" in long_hist.columns:
                        stress_prices_dict[ticker] = long_hist["Close"]

                if len(stress_prices_dict) == len(returns_df.columns):
                    stress_aligned_df, _ = validate_and_align_prices(
                        stress_prices_dict,
                        method="inner",
                    )
                    stress_returns_df = (
                        compute_returns(stress_aligned_df)
                        if not stress_aligned_df.empty
                        else pd.DataFrame()
                    )
                    if not stress_returns_df.empty and len(stress_returns_df) >= 2:
                        stress_results = run_stress_tests(
                            stress_returns_df,
                            active_weights,
                            max_sharpe_info["weights"],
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
                    st.info(
                        "Overlapping price history does not cover the preset 2020 COVID Crash "
                        "(2020-02-19 to 2020-03-23) or 2022 Rate-Hike Drawdown "
                        "(2022-01-03 to 2022-10-12) windows."
                    )

            # 4. Collapsible Compute Telemetry Expander
            with st.expander("⏱️ Compute Telemetry", expanded=False):
                tel1, tel2, tel3 = st.columns(3)
                tel1.metric("Markowitz Optimization", f"{markowitz_ms:.2f} ms")
                tel2.metric("Monte Carlo (1,000 paths)", f"{monte_carlo_ms:.2f} ms")
                if len(returns_df) >= 10:
                    oos_cmp = compare_covariance_oos_volatility(
                        returns_df,
                        risk_free_rate=risk_free_rate,
                    )
                    tel3.metric(
                        "Ledoit-Wolf OOS Vol Diff",
                        f"{oos_cmp['oos_vol_diff'] * 100:+.2f}%",
                    )
                else:
                    tel3.metric("Ledoit-Wolf OOS Vol Diff", "N/A (<10d)")

    with tab_regime:
        st.markdown("### 🧠 Market Regime Lab (Causal 3-State Gaussian HMM)")
        st.caption(
            "Expanding walk-forward 3-state Gaussian HMM over daily log returns and rolling realized "
            "volatility using causal forward-algorithm filtering (zero look-ahead bias)."
        )

        regime_tickers = df["Ticker"].tolist()
        if not regime_tickers:
            st.warning("No active tickers available for regime detection.")
        else:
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
            else:
                if hmm_res["warning"]:
                    st.warning(hmm_res["warning"])

                curr_reg = hmm_res["current_regime"]
                val_m = hmm_res["validation_metrics"]
                reg_df = hmm_res["regimes"]
                reg_label = curr_reg["regime_label"]
                badge_color = REGIME_COLORS.get(reg_label, "#00d4ff")

                st.markdown(
                    f"**Current Regime ({pd.Timestamp(curr_reg['date']).strftime('%Y-%m-%d')}):** "
                    f"<span style='background:{badge_color}22; color:{badge_color}; "
                    f"border:1px solid {badge_color}; padding:3px 12px; border-radius:6px; "
                    f"font-weight:700;'>{reg_label}</span>",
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

                # Interactive price chart with causal regime background bands
                fig_reg = go.Figure()
                fig_reg.add_trace(
                    go.Scatter(
                        x=reg_df.index,
                        y=reg_df["close"],
                        mode="lines",
                        name=f"{hmm_ticker} Close",
                        line={"color": "#ffffff", "width": 2.0},
                    )
                )

                labels_arr = reg_df["regime_label"].to_numpy()
                dates_idx = reg_df.index
                if len(labels_arr) > 0:
                    seg_start = 0
                    for idx in range(1, len(labels_arr) + 1):
                        if idx == len(labels_arr) or labels_arr[idx] != labels_arr[seg_start]:
                            seg_label = str(labels_arr[seg_start])
                            x0 = dates_idx[seg_start]
                            x1 = dates_idx[min(idx, len(dates_idx) - 1)]
                            fig_reg.add_vrect(
                                x0=x0,
                                x1=x1,
                                fillcolor=REGIME_COLORS.get(seg_label, "#00d4ff"),
                                opacity=0.18,
                                layer="below",
                                line_width=0,
                            )
                            seg_start = idx

                # Legend swatches for regime bands
                for r_name, r_color in REGIME_COLORS.items():
                    fig_reg.add_trace(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="markers",
                            marker={"size": 10, "color": r_color, "symbol": "square"},
                            name=r_name,
                        )
                    )

                fig_reg.update_layout(
                    title=f"{hmm_ticker} Price & Causal HMM Market Regimes ({hmm_horizon})",
                    template="plotly_dark",
                    height=420,
                    margin={"t": 45, "b": 10, "l": 10, "r": 10},
                    yaxis_title="Close Price ($)",
                    yaxis_tickprefix="$",
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
                )
                st.plotly_chart(fig_reg, use_container_width=True)

                col_rstats, col_tmat = st.columns(2)
                with col_rstats:
                    st.markdown("#### 📊 Regime Summary Table")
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

                    with st.expander("📐 Walk-Forward Validation Summary", expanded=True):
                        st.markdown(
                            f"- **Initial Training Window:** {val_m['train_observations']} days "
                            f"(expanding refits: {val_m['n_refits']})\n"
                            f"- **Out-of-Sample Steps:** {val_m['oos_observations']} days\n"
                            f"- **Total OOS Log-Likelihood:** `{val_m['oos_log_likelihood']:.2f}` "
                            f"(mean `{val_m['oos_mean_log_likelihood']:.3f}`/day)\n"
                            f"- **Regime Persistence / Stability:** `{val_m['regime_persistence'] * 100:.1f}%` "
                            f"(mean transition diagonal `{val_m['mean_diagonal_transition']:.3f}`, "
                            f"avg duration `{val_m['avg_regime_duration_days']:.1f}` days)"
                        )

                with col_tmat:
                    st.markdown("#### 🔁 3×3 Transition Probability Heatmap")
                    tmat_df = hmm_res["transition_matrix"]
                    fig_tmat = px.imshow(
                        tmat_df,
                        text_auto=".2f",
                        color_continuous_scale="Teal",
                        zmin=0.0,
                        zmax=1.0,
                        labels={"x": "Next Regime", "y": "Current Regime", "color": "Prob"},
                        title="HMM State Transition Matrix",
                    )
                    fig_tmat.update_layout(
                        template="plotly_dark",
                        height=340,
                        margin={"t": 45, "b": 10, "l": 10, "r": 10},
                    )
                    st.plotly_chart(fig_tmat, use_container_width=True)

                st.markdown("---")
                st.markdown("#### 📈 Volatility Forecast (HMM → MLP vs. RiskMetrics EWMA)")
                st.caption(
                    "Chronological 75/25 out-of-sample forecast of forward 5-day annualized realized "
                    "volatility using RiskMetrics EWMA (λ=0.94), MLP-Only, and combined HMM → MLP "
                    "(with train-only StandardScaler)."
                )

                vol_res = _cached_vol_forecast(hmm_ticker, hmm_horizon, hmm_vol_window)
                if vol_res is None:
                    st.info(
                        f"Need at least ~90 trading days of history to train and evaluate the "
                        f"HMM → MLP volatility forecaster for {hmm_ticker} ({hmm_horizon})."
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
                            line={"color": "#ffffff", "width": 1.8},
                        )
                    )
                    fig_vol.add_trace(
                        go.Scatter(
                            x=oos_preds.index,
                            y=oos_preds["ewma_pred"] * 100.0,
                            mode="lines",
                            name="EWMA (λ=0.94)",
                            line={"color": "#ffaa00", "width": 1.8, "dash": "dot"},
                        )
                    )
                    fig_vol.add_trace(
                        go.Scatter(
                            x=oos_preds.index,
                            y=oos_preds["hmm_mlp_pred"] * 100.0,
                            mode="lines",
                            name="HMM → MLP",
                            line={"color": "#00d4ff", "width": 2.2},
                        )
                    )
                    fig_vol.update_layout(
                        title=f"{hmm_ticker} Out-of-Sample Annualized Volatility Forecast ({hmm_horizon})",
                        template="plotly_dark",
                        height=380,
                        margin={"t": 45, "b": 10, "l": 10, "r": 10},
                        yaxis_title="Annualized Volatility (%)",
                        yaxis_ticksuffix="%",
                        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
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

    with tab_backtest:
        st.markdown("### ⏪ Strategy Backtesting Engine")
        st.caption(
            "Vectorized long-only backtest with strict 1-day anti-lookahead shift "
            "(today's signal executes on tomorrow's return) and turnover transaction costs."
        )

        available_tickers = df["Ticker"].tolist()
        if not available_tickers:
            st.warning("No active tickers available to backtest.")
        else:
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

            if param_valid:
                bt_hist = get_stock_history(bt_ticker, period=cached_tf)
                if bt_hist.empty or "Close" not in bt_hist.columns:
                    st.warning(f"No historical price data available for {bt_ticker} ({cached_tf}).")
                else:
                    regime_stress_series = None
                    if use_regime_filter:
                        hmm_period = "2y" if cached_tf in ("1mo", "3mo", "6mo") else cached_tf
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
                    s1, s2, s3, s4, s5, s6 = st.columns(6)
                    s1.metric("Total Return", f"{s_m['total_return_pct']:.2f}%", delta=f"{s_m['total_return_pct'] - b_m['total_return_pct']:+.2f}% vs B&H")
                    s2.metric("CAGR", f"{s_m['cagr_pct']:.2f}%")
                    s3.metric("Sharpe Ratio", f"{s_m['sharpe_ratio']:.2f}")
                    s4.metric("Max Drawdown", f"{s_m['max_drawdown_pct']:.2f}%")
                    s5.metric("Win Rate", f"{s_m['win_rate_pct']:.1f}%")
                    s6.metric("Total Trades", f"{s_m['num_trades']}")

                    st.caption("Buy & Hold Benchmark")
                    b1, b2, b3, b4, b5, b6 = st.columns(6)
                    b1.metric("B&H Return", f"{b_m['total_return_pct']:.2f}%")
                    b2.metric("B&H CAGR", f"{b_m['cagr_pct']:.2f}%")
                    b3.metric("B&H Sharpe", f"{b_m['sharpe_ratio']:.2f}")
                    b4.metric("B&H Max DD", f"{b_m['max_drawdown_pct']:.2f}%")
                    b5.metric("B&H Win Rate", f"{b_m['win_rate_pct']:.1f}%")
                    b6.metric("B&H Trades", f"{b_m['num_trades']}")

                    fig_bt = go.Figure()
                    strat_eq = bt_res["strategy_equity"]
                    bh_eq = bt_res["buy_hold_equity"]
                    fig_bt.add_trace(go.Scatter(
                        x=strat_eq.index,
                        y=strat_eq.values,
                        mode="lines",
                        name=(
                            f"{bt_strategy} (HMM Filtered $)"
                            if bt_res["regime_filter_active"]
                            else f"{bt_strategy} ($)"
                        ),
                        line={"color": "#00d4ff", "width": 2.2},
                    ))
                    if bt_res["regime_filter_active"]:
                        unfilt_eq = bt_res["unfiltered_equity"]
                        fig_bt.add_trace(go.Scatter(
                            x=unfilt_eq.index,
                            y=unfilt_eq.values,
                            mode="lines",
                            name=f"{bt_strategy} (Unfiltered $)",
                            line={"color": "#8b949e", "width": 1.8, "dash": "dash"},
                        ))
                    fig_bt.add_trace(go.Scatter(
                        x=bh_eq.index,
                        y=bh_eq.values,
                        mode="lines",
                        name="Buy & Hold ($)",
                        line={"color": "#ffaa00", "width": 2, "dash": "dot"},
                    ))
                    fig_bt.update_layout(
                        title=f"Equity Curve ($10,000 Initial Capital) — {bt_ticker}",
                        template="plotly_dark",
                        height=400,
                        margin={"t": 45, "b": 10, "l": 10, "r": 10},
                        yaxis_title="Portfolio Value ($)",
                        yaxis_tickprefix="$",
                        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
                    )
                    st.plotly_chart(fig_bt, use_container_width=True)

                    trade_log = bt_res["trade_log"]
                    with st.expander(f"📋 Trade Log ({len(trade_log)} trades)", expanded=False):
                        if trade_log.empty:
                            st.info("No trades executed during this period with the current parameters.")
                        else:
                            log_disp = trade_log.copy()
                            log_disp["Entry Date"] = pd.to_datetime(log_disp["Entry Date"]).dt.strftime("%Y-%m-%d")
                            log_disp["Exit Date"] = pd.to_datetime(log_disp["Exit Date"]).dt.strftime("%Y-%m-%d")
                            styled_log = log_disp.style.format({
                                "Entry Price": "${:.2f}",
                                "Exit Price": "${:.2f}",
                                "Return %": "{:+.2f}%",
                            })
                            st.dataframe(styled_log, use_container_width=True, hide_index=True)

    if portfolio_metrics is not None:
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
        with export_slot:
            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    label="📄 Download Quant Tear-Sheet (HTML)",
                    data=tearsheet_html,
                    file_name="quantinsight_tearsheet.html",
                    mime="text/html",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    label="📝 Download Tear-Sheet (Markdown)",
                    data=tearsheet_md,
                    file_name="quantinsight_tearsheet.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

else:
    
    st.divider()
    st.markdown("""
        ### Welcome to the Quant Terminal
        Enter tickers in the sidebar and click **Execute** to begin analysis.

        The system will trigger:
        - 📡 Live Price Scraping (cached 5 min)
        - 📈 Technical Indicators — RSI-14 (Wilder EMA), MA20, MA50
        - 🧠 AI Risk Assessment via Gemini
        - 📰 News Sentiment (filtered to relevant headlines)
    """)
