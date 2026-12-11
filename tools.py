import logging
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from textblob import TextBlob

from quant_engine import (
    BENCHMARK_OPTIONS,
    compute_rsi_wilder,
    get_default_risk_free_rate,
    validate_and_align_prices,
)

logger = logging.getLogger(__name__)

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


class _CacheMissSignal(Exception):
    """Internal signal so @st.cache_data does not cache empty or error responses."""


def _normalize_ticker(ticker: str) -> str:
    return (ticker or "").strip().upper()


@st.cache_data(ttl=300, show_spinner=False)
def _get_stock_metrics_cached(symbol: str) -> dict:
    stock = yf.Ticker(symbol)
    df = stock.history(period="6mo")

    if df is None or df.empty or "Close" not in df.columns:
        raise _CacheMissSignal("Invalid ticker or no data")

    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    if close.empty:
        raise _CacheMissSignal("Invalid ticker or no data")

    current_price = float(round(close.iloc[-1], 2))

    # MA-50
    ma50_raw = close.rolling(window=50, min_periods=50).mean().iloc[-1]
    ma50 = float(round(ma50_raw, 2)) if pd.notna(ma50_raw) else None

    # Wilder RSI-14 with zero-loss guard (100.0 on monotonic-up, 50.0 on flat)
    rsi_raw = compute_rsi_wilder(close, period=14).iloc[-1]
    latest_rsi = float(round(rsi_raw, 2)) if pd.notna(rsi_raw) else None

    return {
        "price": current_price,
        "rsi":   latest_rsi,
        "ma50":  ma50,
    }


def get_stock_metrics(ticker: str) -> dict:
    symbol = _normalize_ticker(ticker)
    if not symbol:
        return {"error": "Invalid ticker or no data"}
    try:
        return _get_stock_metrics_cached(symbol)
    except _CacheMissSignal as e:
        return {"error": str(e)}
    except Exception as e:  # noqa: BLE001 — resilient yfinance fetch boundary
        return {"error": str(e)}


get_stock_metrics.clear = _get_stock_metrics_cached.clear  # type: ignore[attr-defined]


@st.cache_data(ttl=300, show_spinner=False)
def _get_stock_history_cached(symbol: str, period: str = "3mo") -> pd.DataFrame:
    stock = yf.Ticker(symbol)
    df = stock.history(period=period)
    if df is None or df.empty:
        raise _CacheMissSignal("Empty stock history")
    return df


def get_stock_history(ticker: str, period: str = "3mo") -> pd.DataFrame:
    symbol = _normalize_ticker(ticker)
    if not symbol:
        return pd.DataFrame()
    try:
        return _get_stock_history_cached(symbol, period=period)
    except (_CacheMissSignal, Exception):  # noqa: BLE001 — resilient yfinance fetch boundary
        return pd.DataFrame()


get_stock_history.clear = _get_stock_history_cached.clear  # type: ignore[attr-defined]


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
    upper = _normalize_ticker(ticker)
    sym = requests.utils.quote(upper)
    is_india = upper.endswith((".NS", ".BO")) or upper in {"^NSEI", "^BSESN"}
    hl = "en-IN" if is_india else "en-US"
    gl = "IN" if is_india else "US"
    ceid = "IN:en" if is_india else "US:en"

    feeds = [
        (
            f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region={gl}&lang={hl}",
            "Yahoo Finance",
        ),
        (
            f"https://news.google.com/rss/search?q={requests.utils.quote(upper + ' stock')}&hl={hl}&gl={gl}&ceid={ceid}",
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
            logger.warning("[_fetch_rss_news] Error for %s (%s): %s", upper, default_pub, e)

    return []


@st.cache_data(ttl=1800, show_spinner=False)
def _get_news_items_cached(symbol: str, limit: int = 5) -> list[dict[str, str]]:
    try:
        raw = yf.Ticker(symbol).news or []
        items = _parse_yfinance_news(raw, limit=limit)
        if items:
            return items
    except Exception as e:  # noqa: BLE001 — resilient news fetch boundary
        logger.warning("[get_news_items] yfinance error for %s: %s", symbol, e)

    items = _fetch_rss_news(symbol, limit=limit)
    if not items:
        raise _CacheMissSignal("No news items found")
    return items


def get_news_items(ticker: str, limit: int = 5) -> list[dict[str, str]]:
    """Fetch up to `limit` clean headlines (title, publisher, url) via yfinance -> RSS fallback."""
    symbol = _normalize_ticker(ticker)
    if not symbol:
        return []
    try:
        return _get_news_items_cached(symbol, limit=limit)
    except (_CacheMissSignal, Exception):  # noqa: BLE001 — resilient news fetch boundary
        return []


get_news_items.clear = _get_news_items_cached.clear  # type: ignore[attr-defined]


@st.cache_data(ttl=1800, show_spinner=False)
def _get_news_cached(symbol: str) -> str:
    items = get_news_items(symbol, limit=5)
    if not items:
        raise _CacheMissSignal("No news items found")
    headlines = [item["title"].rstrip(". ").strip() for item in items if item.get("title")]
    if not headlines:
        raise _CacheMissSignal("No valid headlines found")
    return ". ".join(headlines) + "."


def get_news(ticker: str) -> str:
    """Return a clean headline summary string for AI sentiment & prompt grounding."""
    symbol = _normalize_ticker(ticker)
    if not symbol:
        return ""
    try:
        return _get_news_cached(symbol)
    except (_CacheMissSignal, Exception):  # noqa: BLE001 — resilient news fetch boundary
        return ""


get_news.clear = _get_news_cached.clear  # type: ignore[attr-defined]
