"""
agent.py — Gemini-powered quantitative analysis agent for QuantInsight-AI.

QW-1  : Gemini client wrapped in @st.cache_resource (instantiated once).
QW-6  : run_quant_agent() now accepts pre-fetched stock_data so app.py
         doesn't trigger a second get_stock_metrics() call.
QW-9  : Structured JSON output via response_mime_type="application/json".
         Model upgraded to gemini-4-hydrogen (main) / gemini-3.5-flash-lite
         (fast paths). gemini-1.5-flash is retired and removed.
        Fallback heuristic retained for API-unavailable scenarios.
Misc  : Removed bare `import` inside function body.
        Retry with exponential backoff instead of fixed 5s sleep.
"""

from __future__ import annotations

import json
import os
import time
import streamlit as st
from google import genai
from google.genai import types

from tools import get_stock_metrics, get_news, get_sentiment


# ---------------------------------------------------------------------------
# Client — instantiated once per Streamlit process (QW-1 / QW-9)
# ---------------------------------------------------------------------------

@st.cache_resource
def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to .env (local) or "
            "Streamlit secrets (cloud)."
        )
    return genai.Client(api_key=api_key)


# Primary model for deep analysis; lite model for cheap/fast paths
_MODEL_MAIN = "gemini-4-hydrogen"
_MODEL_LITE = "gemini-3.5-flash-lite"


# ---------------------------------------------------------------------------
# Safe generate with exponential backoff + JSON parsing (QW-9)
# ---------------------------------------------------------------------------

def _safe_generate(prompt: str, json_mode: bool = True) -> dict | str:
    """
    Call Gemini with up to 3 retries (exponential backoff).
    Returns a parsed dict when json_mode=True, raw text otherwise.
    Returns {"error": "..."} / "Error: ..." on total failure.
    """
    client = _get_client()
    config = (
        types.GenerateContentConfig(response_mime_type="application/json")
        if json_mode
        else None
    )

    for attempt in range(3):
        try:
            kwargs: dict = dict(model=_MODEL_MAIN, contents=prompt)
            if config:
                kwargs["config"] = config

            response = client.models.generate_content(**kwargs)
            raw = response.text

            if json_mode:
                return json.loads(raw)
            return raw

        except json.JSONDecodeError as e:
            # LLM returned non-JSON despite json_mode — treat as parse error
            print(f"[agent] JSON parse error on attempt {attempt + 1}: {e}")
            if attempt == 2:
                return {"error": f"JSON parse failed: {e}"}
            time.sleep(2 ** attempt)

        except Exception as e:
            print(f"[agent] API error on attempt {attempt + 1}: {e}")
            if attempt == 2:
                return {"error": str(e)}
            time.sleep(2 ** attempt)

    return {"error": "API unavailable after 3 retries"}


# ---------------------------------------------------------------------------
# Deterministic fallback (no API needed)
# ---------------------------------------------------------------------------

def _heuristic_result(stock_data: dict) -> dict:
    """Pure-math fallback when the Gemini API is unavailable."""
    rsi   = stock_data.get("rsi",   50.0)
    price = stock_data.get("price",  0.0)
    ma    = stock_data.get("ma50",   0.0)

    risk = 50
    if rsi > 70:
        risk += 20
    elif rsi < 30:
        risk -= 10
    if ma and price < ma:
        risk += 15
    else:
        risk -= 5
    risk = max(0, min(100, risk))

    verdict = "SELL" if risk > 65 else "HOLD" if risk > 40 else "BUY"
    trend   = "downtrend" if (ma and price < ma) else "uptrend"

    return {
        "risk_score": risk,
        "verdict":    verdict,
        "reasoning": {
            "rsi_insight":       f"RSI = {rsi:.1f}",
            "trend_insight":     f"Price vs MA50 indicates {trend}",
            "sentiment_insight": "Sentiment fallback used (API unavailable)",
        },
        "fallback": True,
    }


# ---------------------------------------------------------------------------
# Base risk (pre-LLM heuristic, passed into prompt for grounding)
# ---------------------------------------------------------------------------

def _compute_base_risk(stock_data: dict) -> int:
    rsi   = stock_data.get("rsi",   50.0)
    price = stock_data.get("price",  0.0)
    ma    = stock_data.get("ma50",   0.0)

    risk = 50
    if rsi > 70:
        risk += 20
    elif rsi < 30:
        risk -= 10
    if ma and price < ma:
        risk += 15
    else:
        risk -= 5
    return max(0, min(100, risk))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_quant_agent(ticker: str, stock_data: dict | None = None) -> dict:
    """
    Analyse `ticker` and return a result dict:
        {risk_score: int, verdict: str, reasoning: {...}, fallback: bool}

    Parameters
    ----------
    ticker     : e.g. "AAPL"
    stock_data : pre-fetched output of get_stock_metrics(); if None it is
                 fetched here (uses @st.cache_data so no extra network hit).
    """
    if stock_data is None:
        stock_data = get_stock_metrics(ticker)

    if not stock_data or "error" in stock_data:
        return {
            "risk_score": 50,
            "verdict":    "HOLD",
            "reasoning":  {"error": stock_data.get("error", "No data")},
            "fallback":   True,
        }

    base_risk     = _compute_base_risk(stock_data)
    news_content  = get_news(ticker) or f"{ticker} has mixed market sentiment."
    sentiment_data = get_sentiment(news_content)

    prompt = f"""
You are a Senior Quantitative Financial Analyst. Analyze the stock below and
return ONLY valid JSON — no markdown, no extra text.

STOCK DATA:
{{
  "ticker":        "{ticker}",
  "price":         {stock_data["price"]},
  "rsi_14":        {stock_data["rsi"]},
  "ma50":          {stock_data["ma50"]},
  "news_sentiment": {json.dumps(sentiment_data)},
  "base_risk_score": {base_risk}
}}

RULES:
- Only reference the data above. Do not predict future prices.
- risk_score must be an integer 0–100.
- verdict must be exactly one of: BUY, HOLD, SELL.
- reasoning fields must reference the supplied numbers.

Return this exact JSON schema:
{{
  "risk_score": <integer 0-100>,
  "verdict": "<BUY|HOLD|SELL>",
  "reasoning": {{
    "rsi_insight":       "<one sentence>",
    "trend_insight":     "<one sentence>",
    "sentiment_insight": "<one sentence>"
  }}
}}
"""

    result = _safe_generate(prompt, json_mode=True)

    # Validate / sanitise LLM output
    if isinstance(result, dict) and "error" not in result:
        try:
            result["risk_score"] = max(0, min(100, int(result["risk_score"])))
            if result.get("verdict") not in {"BUY", "HOLD", "SELL"}:
                result["verdict"] = "HOLD"
            result.setdefault("fallback", False)
            return result
        except (KeyError, TypeError, ValueError):
            pass

    # API failed or schema invalid → deterministic fallback
    fallback = _heuristic_result(stock_data)
    fallback["fallback"] = True
    return fallback


# ---------------------------------------------------------------------------
# CLI entry point (unchanged)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ticker_input = input("Enter Stock Ticker (e.g., TSLA): ").upper()
    output = run_quant_agent(ticker_input)
    print("\n--- AGENT VERDICT ---")
    print(json.dumps(output, indent=2))
