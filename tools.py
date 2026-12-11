import xml.etree.ElementTree as ET

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from textblob import TextBlob

from quant_engine import (
    BENCHMARK_OPTIONS,
    get_default_risk_free_rate,
    validate_and_align_prices,
)

__all__ = [
    "BENCHMARK_OPTIONS",
    "get_benchmark_history",
    "get_default_risk_free_rate",
    "get_news",
    "get_news_items",
    "get_sentiment",
    "get_stock_history",
    "get_stock_metrics",
    "validate_and_align_prices",
]


@st.cache_data(ttl=300, show_spinner=False)
def get_stock_metrics(ticker: str) -> dict:
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period="6mo")

        if df.empty:
            return {"error": "Invalid ticker or no data"}

        current_price = float(round(df["Close"].iloc[-1], 2))

        # MA-50
        df["MA50"] = df["Close"].rolling(window=50).mean()
        ma50 = float(round(df["MA50"].iloc[-1], 2))

        delta = df["Close"].diff()
        gain = delta.clip(lower=0)          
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

    except Exception as e:  # noqa: BLE001 — resilient yfinance fetch boundary
        return {"error": str(e)}


@st.cache_data(ttl=300, show_spinner=False)
def get_stock_history(ticker: str, period: str = "3mo") -> pd.DataFrame:
    
    try:
        stock = yf.Ticker(ticker)
        return stock.history(period=period)
    except Exception:  # noqa: BLE001 — resilient yfinance fetch boundary
        return pd.DataFrame()


def get_benchmark_history(benchmark: str = "SPY", period: str = "3mo") -> pd.DataFrame:
    """Fetch historical price DataFrame for a supported market benchmark."""
    symbol = benchmark.strip().upper()
    if symbol not in BENCHMARK_OPTIONS:
        supported = ", ".join(BENCHMARK_OPTIONS.keys())
        raise ValueError(f"Unsupported benchmark '{benchmark}'. Supported: {supported}.")
    return get_stock_history(symbol, period=period)


def get_sentiment(text: str) -> dict:
    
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

    except Exception as e:  # noqa: BLE001 — resilient TextBlob boundary
        return {"error": str(e)}


def _parse_yfinance_news(raw_items: list, limit: int = 5) -> list[dict[str, str]]:
    """Normalize yfinance .news items from both nested (content) and legacy flat schemas."""
    if not raw_items:
        return []

    seen: set[str] = set()
    parsed: list[dict[str, str]] = []

    for item in raw_items:
        if not isinstance(item, dict):
            continue

        content = item.get("content")
        if isinstance(content, dict):
            title = str(content.get("title") or "").strip()
            canonical = content.get("canonicalUrl") or {}
            click_through = content.get("clickThroughUrl") or {}
            url = str(
                (canonical.get("url") if isinstance(canonical, dict) else "")
                or (click_through.get("url") if isinstance(click_through, dict) else "")
                or ""
            ).strip()
            provider = content.get("provider") or {}
            publisher = str(
                provider.get("displayName") if isinstance(provider, dict) else ""
            ).strip()
        else:
            title = str(item.get("title") or "").strip()
            url = str(item.get("link") or item.get("url") or "").strip()
            publisher = str(item.get("publisher") or "").strip()

        if not title or title == "[Removed]":
            continue

        dedup_key = title.lower()
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        parsed.append({
            "title": title,
            "publisher": publisher or "Yahoo Finance",
            "url": url,
        })
        if len(parsed) >= limit:
            break

    return parsed


def _parse_rss_xml(xml_content: bytes | str, limit: int = 5, default_publisher: str = "Yahoo Finance") -> list[dict[str, str]]:
    """Parse RSS 2.0 XML into a list of clean {title, publisher, url} dicts."""
    if not xml_content:
        return []

    root = ET.fromstring(xml_content)
    seen: set[str] = set()
    parsed: list[dict[str, str]] = []

    for item in root.findall(".//item"):
        title_el = item.find("title")
        link_el = item.find("link")
        source_el = item.find("source")

        title = (title_el.text or "").strip() if title_el is not None else ""
        url = (link_el.text or "").strip() if link_el is not None else ""
        publisher = (source_el.text or "").strip() if source_el is not None else ""

        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -(len(publisher) + 3)].strip()

        if not title or title == "[Removed]":
            continue

        dedup_key = title.lower()
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        parsed.append({
            "title": title,
            "publisher": publisher or default_publisher,
            "url": url,
        })
        if len(parsed) >= limit:
            break

    return parsed


def _fetch_rss_news(ticker: str, limit: int = 5) -> list[dict[str, str]]:
    """Fallback RSS news fetcher (Yahoo Finance RSS, then Google News RSS)."""
    sym = requests.utils.quote(ticker.strip().upper())
    feeds = [
        (
            f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region=US&lang=en-US",
            "Yahoo Finance",
        ),
        (
            f"https://news.google.com/rss/search?q={requests.utils.quote(ticker + ' stock')}&hl=en-US&gl=US&ceid=US:en",
            "Google News",
        ),
    ]
    headers = {"User-Agent": "Mozilla/5.0"}

    for url, default_pub in feeds:
        try:
            resp = requests.get(url, timeout=8, headers=headers)
            if resp.status_code != 200 or not resp.content:
                continue
            items = _parse_rss_xml(resp.content, limit=limit, default_publisher=default_pub)
            if items:
                return items
        except Exception as e:  # noqa: BLE001 — resilient RSS fallback boundary
            print(f"[_fetch_rss_news] Error for {ticker} ({default_pub}): {e}")

    return []


@st.cache_data(ttl=1800, show_spinner=False)
def get_news_items(ticker: str, limit: int = 5) -> list[dict[str, str]]:
    """Fetch up to `limit` clean headlines (title, publisher, url) via yfinance -> RSS fallback."""
    try:
        raw = yf.Ticker(ticker).news or []
        items = _parse_yfinance_news(raw, limit=limit)
        if items:
            return items
    except Exception as e:  # noqa: BLE001 — resilient news fetch boundary
        print(f"[get_news_items] yfinance error for {ticker}: {e}")

    return _fetch_rss_news(ticker, limit=limit)


@st.cache_data(ttl=1800, show_spinner=False)
def get_news(ticker: str) -> str:
    """Return a clean headline summary string for AI sentiment & prompt grounding."""
    items = get_news_items(ticker, limit=5)
    if not items:
        return ""
    headlines = [item["title"].rstrip(". ").strip() for item in items if item.get("title")]
    return ". ".join(headlines) + ("." if headlines else "")
