"""
tools.py — Data-fetching layer for QuantInsight-AI.

QW-1  : @st.cache_data on get_stock_metrics, get_news, get_stock_history
QW-5  : RSI now uses Wilder's EMA (alpha=1/14, adjust=False) — matches
         TradingView / Bloomberg convention, not SMA.
QW-6  : get_stock_history() lets app.py & agent.py share one cached
         yfinance pull instead of calling history() three times per ticker.
QW-13 : News scraper now scopes query to company shortName + ticker,
         deduplicates headlines, and validates relevance before returning.
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from textblob import TextBlob
import os
import requests


# ---------------------------------------------------------------------------
# Stock Metrics (price, MA50, RSI)   — cached 5 min
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def get_stock_metrics(ticker: str) -> dict:
    """Return {price, rsi, ma50} or {error: str}."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period="6mo")

        if df.empty:
            return {"error": "Invalid ticker or no data"}

        # Current price
        current_price = float(round(df["Close"].iloc[-1], 2))

        # MA-50
        df["MA50"] = df["Close"].rolling(window=50).mean()
        ma50 = float(round(df["MA50"].iloc[-1], 2))

        # RSI-14 — QW-5: Wilder's EMA (alpha = 1/14, adjust=False)
        delta = df["Close"].diff()
        gain = delta.clip(lower=0)          # keeps DateTimeIndex intact
        loss = (-delta).clip(lower=0)

        avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

        rs = avg_gain / avg_loss.replace(0, float("nan"))
        rsi = 100 - (100 / (1 + rs))
        latest_rsi = float(round(rsi.iloc[-1], 2))

        return {
            "price": current_price,
            "rsi":   latest_rsi,
            "ma50":  ma50,
        }

    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Stock History (OHLCV for charting)   — cached 5 min, keyed on period
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def get_stock_history(ticker: str, period: str = "3mo") -> pd.DataFrame:
    """
    Return OHLCV DataFrame for the requested period.
    Shared by both the chart tab and the agent so yfinance is only hit once.
    Returns an empty DataFrame on failure.
    """
    try:
        stock = yf.Ticker(ticker)
        return stock.history(period=period)
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Sentiment (TextBlob — lightweight fallback)
# ---------------------------------------------------------------------------

def get_sentiment(text: str) -> dict:
    """Return {sentiment: str, score: float} from TextBlob polarity."""
    try:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity

        if polarity > 0.1:
            label = "Positive"
        elif polarity < -0.1:
            label = "Negative"
        else:
            label = "Neutral"

        return {"sentiment": label, "score": round(polarity, 2)}

    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# News Headlines   — cached 10 min
# QW-13: scoped query, deduplication, relevance validation
# ---------------------------------------------------------------------------

@st.cache_data(ttl=600, show_spinner=False)
def get_news(ticker: str) -> str:
    """
    Fetch up to 3 relevant English headlines for `ticker` from NewsAPI.
    - Combines ticker + company shortName for a tighter query.
    - Deduplicates headlines.
    - Drops headlines that don't contain the ticker or company name.
    Returns a period-joined string of headlines, or "" on failure.
    """
    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        return ""

    # Resolve company name from yfinance (best-effort)
    try:
        info = yf.Ticker(ticker).info
        company_name = info.get("shortName", "") or info.get("longName", "") or ""
        # Strip legal suffixes to avoid over-narrowing the query
        company_short = company_name.split(",")[0].split(" Inc")[0].strip()
    except Exception:
        company_short = ""

    query = f"{ticker} {company_short}".strip() if company_short else ticker
    trusted_domains = "yahoo.com,bloomberg.com,reuters.com,cnbc.com,wsj.com,marketwatch.com"

    url = (
        f"https://newsapi.org/v2/everything"
        f"?q={requests.utils.quote(query)}"
        f"&language=en"
        f"&domains={trusted_domains}"
        f"&sortBy=publishedAt"
        f"&apiKey={api_key}"
    )

    try:
        response = requests.get(url, timeout=8).json()
        articles = response.get("articles", [])

        seen: set[str] = set()
        headlines: list[str] = []
        search_terms = {ticker.lower(), company_short.lower()} if company_short else {ticker.lower()}

        for article in articles:
            title = article.get("title", "") or ""
            if not title or title == "[Removed]":
                continue

            # QW-13: Relevance — ticker or company name must appear in headline
            title_lower = title.lower()
            if not any(term in title_lower for term in search_terms):
                continue

            # Deduplicate
            clean = title.rstrip(". ").strip()
            if clean in seen:
                continue
            seen.add(clean)
            headlines.append(clean)

            if len(headlines) >= 3:
                break

        return ". ".join(headlines) + ("." if headlines else "")

    except Exception as e:
        print(f"[get_news] Error for {ticker}: {e}")
        return ""
