"""
app.py — QuantInsight-AI Streamlit frontend.

Phase 1 Quick Wins applied:
  QW-1  Caching via tools.py / agent.py decorators (no changes here).
  QW-2  Results stored in st.session_state — survive widget interactions.
  QW-3  Real latency timer + accurate US market hours (9:30–16:00 ET, Mon–Fri).
  QW-4  Chinese "分析报告" header removed.
  QW-6  Single get_stock_metrics() call per ticker; get_stock_history() reused
         for charts instead of a third bare yf.Ticker().history() call.
  QW-8  "Not financial advice" disclaimer added.
  QW-9  agent output is now a dict (JSON) — no more regex extraction.
  QW-10 Technical chart expanders collapsed by default; only first expands.
  QW-11 Data table: hide_index, $-formatted price, uniform RSI decimals.
  QW-12 Empty-input bug fixed — welcome screen persists via session state.
  QW-14 Risk score label is "Risk Score" everywhere (was "Quant Score" in one
         place).
"""

from dotenv import load_dotenv
load_dotenv()

import time
from datetime import datetime, time as dtime

import streamlit as st
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import pytz

from agent import run_quant_agent
from tools import get_stock_metrics, get_stock_history, get_news


# =============================================================================
#  PAGE CONFIG & STYLING
# =============================================================================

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


# =============================================================================
#  HELPER: US Market Hours  (QW-3)
# =============================================================================

def _market_status() -> str:
    """Return 'OPEN' or 'CLOSED' based on exact NYSE/NASDAQ hours."""
    et = pytz.timezone("US/Eastern")
    now_et = datetime.now(et)
    market_open  = dtime(9, 30)   # 9:30 AM ET
    market_close = dtime(16, 0)   # 4:00 PM ET
    is_open = (
        now_et.weekday() < 5 and           # Mon–Fri
        market_open <= now_et.time() < market_close
    )
    return "OPEN" if is_open else "CLOSED"


# =============================================================================
#  SIDEBAR & CONFIG
# =============================================================================

with st.sidebar:
    st.markdown("## 📈 QuantInsight")
    st.markdown("<h2 style='color:#00d4ff;'>Terminal Config</h2>", unsafe_allow_html=True)

    tickers_input = st.text_input(
        "Asset Tickers",
        value="AAPL, TSLA, NVDA",
        help="Comma-separated tickers (e.g. BTC-USD, MSFT, SPY)",
    )
    timeframe = st.select_slider(
        "Chart Horizon",
        options=["1mo", "3mo", "6mo", "1y"],
        value="3mo",
    )

    st.markdown("---")
    analyze_btn = st.button("⚡ EXECUTE ANALYSIS", use_container_width=True, type="primary")

    st.markdown("---")
    # QW-8: Disclaimer
    st.caption(
        "⚠️ **Not financial advice.** This tool is for educational and "
        "research purposes only. Do not make investment decisions based solely "
        "on this output."
    )


# =============================================================================
#  HEADER
# =============================================================================

col_h1, col_h2 = st.columns([2, 1])
with col_h1:
    st.markdown('<p class="header-text">QuantInsight Pro</p>', unsafe_allow_html=True)
    # QW-3: Real session time + accurate market status
    mkt_status = _market_status()
    mkt_color  = "#00ff88" if mkt_status == "OPEN" else "#ff4b4b"
    st.markdown(
        f"**Session:** `{datetime.now().strftime('%Y-%m-%d %H:%M')}` &nbsp;|&nbsp; "
        f"**Market:** <span style='color:{mkt_color};font-weight:bold;'>{mkt_status}</span>",
        unsafe_allow_html=True,
    )


# =============================================================================
#  CORE ENGINE
# =============================================================================

if analyze_btn:
    # QW-12: Validate before wiping any existing state
    raw = tickers_input.strip()
    if not raw:
        st.toast("Error: No tickers provided", icon="❌")
        # Don't wipe session state — fall through to show cached results or idle
    else:
        ticker_list = [t.strip().upper() for t in raw.split(",") if t.strip()]

        progress_bar = st.progress(0)
        status_text  = st.empty()

        results      = []
        analysis_map = {}
        t_start      = time.time()   # QW-3: real latency timer

        for idx, ticker in enumerate(ticker_list):
            status_text.text(f"Fetching data: {ticker} …")

            # QW-6: single fetch — cached by tools.py @st.cache_data
            data = get_stock_metrics(ticker)

            if not data or "error" in data:
                st.warning(f"Ticker not found: **{ticker}** — skipping.")
                progress_bar.progress((idx + 1) / len(ticker_list))
                continue

            status_text.text(f"Running AI analysis: {ticker} …")

            # QW-6: pass pre-fetched data so agent.py skips a second fetch
            agent_result = run_quant_agent(ticker, stock_data=data)
            analysis_map[ticker] = agent_result

            # QW-9: agent now returns a dict — no regex needed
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

        latency = time.time() - t_start   # QW-3: real latency

        status_text.empty()
        progress_bar.empty()

        if not results:
            st.error("Could not resolve any valid tickers. Please check your input.")
            # QW-12: clear stale state so the welcome screen shows
            st.session_state.pop("results_df",    None)
            st.session_state.pop("analysis_map",  None)
            st.session_state.pop("latency",       None)
            st.session_state.pop("timeframe",     None)
        else:
            df = pd.DataFrame(results)
            # QW-2: persist to session state
            st.session_state["results_df"]   = df
            st.session_state["analysis_map"] = analysis_map
            st.session_state["latency"]      = latency
            st.session_state["timeframe"]    = timeframe


# =============================================================================
#  RESULTS — rendered from session state (QW-2)
# =============================================================================

if "results_df" in st.session_state:
    df           = st.session_state["results_df"]
    analysis_map = st.session_state["analysis_map"]
    latency      = st.session_state.get("latency", 0.0)
    cached_tf    = st.session_state.get("timeframe", timeframe)

    # -------------------------------------------------------------------------
    #  EXECUTIVE OVERVIEW
    # -------------------------------------------------------------------------
    st.markdown("### 📊 Portfolio Intelligence")
    m1, m2, m3, m4 = st.columns(4)

    avg_risk   = df["Risk Score"].mean()
    risk_color = "normal" if avg_risk < 60 else "inverse"

    m1.metric("Coverage",        f"{len(df)} assets")
    m2.metric("Mean RSI",        f"{df['RSI'].mean():.2f}", delta_color=risk_color)
    m3.metric("Aggregate Risk",  f"{avg_risk:.1f}%")
    m4.metric("Engine Latency",  f"{latency:.1f}s")   # QW-3: real value

    # -------------------------------------------------------------------------
    #  TAB INTERFACE
    # -------------------------------------------------------------------------
    tab_market, tab_tech, tab_ai = st.tabs(
        ["📈 Market View", "📉 Technical Terminal", "🤖 AI Quant Reasoning"]
    )

    # ---- TAB 1: Market View ------------------------------------------------
    with tab_market:
        col_table, col_risk = st.columns([2, 1])

        with col_table:
            st.markdown("**Active Asset Comparison**")

            # QW-11: formatted display table (hide index, currency, decimals)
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
                margin=dict(t=40, b=0, l=0, r=0),
                coloraxis_colorbar=dict(title="Risk Score"),
            )
            st.plotly_chart(fig_risk, use_container_width=True)

    # ---- TAB 2: Technical Terminal -----------------------------------------
    with tab_tech:
        st.markdown("**High-Fidelity Price Action**")
        for i, ticker in enumerate(df["Ticker"]):
            # QW-10: only the first chart expanded by default
            with st.expander(f"TECHNICAL CHART: {ticker}", expanded=(i == 0)):

                # QW-6: reuse cached history — no extra yf.Ticker() call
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

                # MA20 overlay (needs ≥20 bars)
                if len(hist) >= 20:
                    fig.add_trace(go.Scatter(
                        x=hist.index,
                        y=hist["Close"].rolling(window=20).mean(),
                        line=dict(color="#00d4ff", width=1.5),
                        name="MA20",
                    ))

                # MA50 overlay (needs ≥50 bars) — matches advertised feature
                if len(hist) >= 50:
                    fig.add_trace(go.Scatter(
                        x=hist.index,
                        y=hist["Close"].rolling(window=50).mean(),
                        line=dict(color="#ffaa00", width=1.5, dash="dot"),
                        name="MA50",
                    ))

                fig.update_layout(
                    template="plotly_dark",
                    xaxis_rangeslider_visible=False,
                    height=420,
                    margin=dict(t=10, b=0, l=10, r=10),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig, use_container_width=True)

    # ---- TAB 3: AI Quant Reasoning -----------------------------------------
    with tab_ai:
        for ticker in df["Ticker"]:
            # QW-4: Chinese characters removed; QW-14: unified label "Risk Score"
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
                # QW-14: label is now "Risk Score" everywhere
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
                news_txt = df[df["Ticker"] == ticker]["News"].values[0]
                if isinstance(news_txt, str) and news_txt.strip():
                    for line in [l.strip() for l in news_txt.split(". ") if len(l.strip()) > 15][:3]:
                        st.caption(f"• {line}")
                else:
                    st.caption("No news available.")

            with c2:
                st.markdown("**🤖 AI Intelligence Feed**")
                if reasoning:
                    st.info(
                        f"**RSI:** {reasoning.get('rsi_insight', '—')}\n\n"
                        f"**Trend:** {reasoning.get('trend_insight', '—')}\n\n"
                        f"**Sentiment:** {reasoning.get('sentiment_insight', '—')}"
                    )
                else:
                    st.info("No AI reasoning available.")

else:
    # =========================================================================
    #  IDLE / WELCOME STATE  (QW-12: always shown when no results in state)
    # =========================================================================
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
