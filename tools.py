import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from textblob import TextBlob
import os
import requests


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

    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=300, show_spinner=False)
def get_stock_history(ticker: str, period: str = "3mo") -> pd.DataFrame:
    
    try:
        stock = yf.Ticker(ticker)
        return stock.history(period=period)
    except Exception:
        return pd.DataFrame()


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

    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=600, show_spinner=False)
def get_news(ticker: str) -> str:
   
    api_key = os.getenv("NEWS_API_KEY")
    if not api_key:
        return ""

    try:
        info = yf.Ticker(ticker).info
        company_name = info.get("shortName", "") or info.get("longName", "") or ""
        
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

          
            title_lower = title.lower()
            if not any(term in title_lower for term in search_terms):
                continue

          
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
