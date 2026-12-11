
from __future__ import annotations

import json
import logging
import math
import os
import re
import time

import streamlit as st
from google import genai
from google.genai import types
from streamlit.errors import StreamlitSecretNotFoundError

from tools import get_news, get_sentiment, get_stock_metrics

logger = logging.getLogger(__name__)


@st.cache_resource
def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = str(st.secrets.get("GEMINI_API_KEY", "") or "").strip()
        except (StreamlitSecretNotFoundError, FileNotFoundError, KeyError, OSError):
            api_key = ""
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to .env (local) or "
            "Streamlit secrets (cloud)."
        )
    return genai.Client(api_key=api_key)


_MODEL_MAIN = "gemini-4-hydrogen"
_MODEL_LITE = "gemini-3.5-flash-lite"

_PORTFOLIO_VERDICTS = {"AGGRESSIVE", "BALANCED", "DEFENSIVE", "CONCENTRATED"}

_PORTFOLIO_SYSTEM_INSTRUCTION = (
    "You are a Senior CFA-level Quantitative Portfolio Analyst. "
    "STRICT GROUNDING RULE: Every single number, percentage, ratio, weight, "
    "correlation, or date you cite MUST come verbatim from the JSON payload "
    "provided in the user prompt. NEVER invent, extrapolate, or estimate "
    "metrics that are not in the payload. Do not predict future prices. "
    "If a metric such as beta is null or unavailable, explicitly state it is N/A. "
    "Return ONLY valid JSON matching the requested schema."
)


_NON_RETRYABLE_HTTP_CODES = {400, 401, 403, 404}


def _strip_json_fences(raw: str | None) -> str:
    if not raw:
        return ""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _extract_http_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        val = getattr(resp, "status_code", None)
        if isinstance(val, int):
            return val
    match = re.search(r"\b(400|401|403|404)\b", str(exc))
    if match:
        return int(match.group(1))
    return None


def _safe_generate(
    prompt: str,
    json_mode: bool = True,
    system_instruction: str | None = None,
    model: str | None = None,
) -> dict | str:
    try:
        client = _get_client()
    except Exception as e:  # noqa: BLE001 — fail fast with zero retries on missing credentials
        return {"error": str(e)}

    config_kwargs: dict = {}
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

    primary_model = model or _MODEL_MAIN
    models_to_try = [primary_model]
    if primary_model == _MODEL_MAIN:
        models_to_try.append(_MODEL_LITE)

    last_error = "API unavailable"
    for active_model in models_to_try:
        max_attempts = 3 if active_model == primary_model else 1
        for attempt in range(max_attempts):
            try:
                kwargs: dict = {"model": active_model, "contents": prompt}
                if config:
                    kwargs["config"] = config

                response = client.models.generate_content(**kwargs)
                raw = getattr(response, "text", None)
                if raw is None:
                    raise ValueError("Model returned empty response text (None)")

                if json_mode:
                    return json.loads(_strip_json_fences(raw))
                return raw

            except json.JSONDecodeError as e:
                last_error = f"JSON parse failed: {e}"
                logger.warning("[agent] JSON parse error (%s) on attempt %d: %s", active_model, attempt + 1, e)
                if attempt < max_attempts - 1:
                    time.sleep(2 ** attempt)

            except Exception as e:  # noqa: BLE001 — resilient API retry boundary
                last_error = str(e)
                logger.warning("[agent] API error (%s) on attempt %d: %s", active_model, attempt + 1, e)
                if _extract_http_status_code(e) in _NON_RETRYABLE_HTTP_CODES:
                    return {"error": last_error}
                if attempt < max_attempts - 1:
                    time.sleep(2 ** attempt)

    return {"error": last_error}


def _finite_float_or_none(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _to_float(val: object, default: float = 0.0) -> float:
    finite = _finite_float_or_none(val)
    return finite if finite is not None else default


def _heuristic_result(stock_data: dict) -> dict:
    rsi = _finite_float_or_none(stock_data.get("rsi"))
    price = _finite_float_or_none(stock_data.get("price"))
    ma = _finite_float_or_none(stock_data.get("ma50"))

    risk = 50
    if rsi is not None:
        if rsi > 70:
            risk += 20
        elif rsi < 30:
            risk -= 10
    if price is not None and ma is not None and ma > 0:
        if price < ma:
            risk += 15
            trend_insight = "Price vs MA50 indicates downtrend"
        else:
            risk -= 5
            trend_insight = "Price vs MA50 indicates uptrend"
    else:
        trend_insight = "MA50 is N/A"
    risk = max(0, min(100, risk))

    verdict = "SELL" if risk > 65 else "HOLD" if risk > 40 else "BUY"
    rsi_insight = f"RSI = {rsi:.1f}" if rsi is not None else "RSI = N/A"

    return {
        "risk_score": risk,
        "verdict":    verdict,
        "reasoning": {
            "rsi_insight":       rsi_insight,
            "trend_insight":     trend_insight,
            "sentiment_insight": "Sentiment fallback used (API unavailable)",
        },
        "fallback": True,
    }


def _compute_base_risk(stock_data: dict) -> int:
    rsi = _finite_float_or_none(stock_data.get("rsi"))
    price = _finite_float_or_none(stock_data.get("price"))
    ma = _finite_float_or_none(stock_data.get("ma50"))

    risk = 50
    if rsi is not None:
        if rsi > 70:
            risk += 20
        elif rsi < 30:
            risk -= 10
    if price is not None and ma is not None and ma > 0:
        if price < ma:
            risk += 15
        else:
            risk -= 5
    return max(0, min(100, risk))


def run_quant_agent(ticker: str, stock_data: dict | None = None) -> dict:
    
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

    price_val = _finite_float_or_none(stock_data.get("price"))
    rsi_val = _finite_float_or_none(stock_data.get("rsi"))
    ma50_val = _finite_float_or_none(stock_data.get("ma50"))

    prompt = f"""
You are a Senior Quantitative Financial Analyst. Analyze the stock below and
return ONLY valid JSON — no markdown, no extra text.

STOCK DATA:
{{
  "ticker":        "{ticker}",
  "price":         {json.dumps(price_val)},
  "rsi_14":        {json.dumps(rsi_val)},
  "ma50":          {json.dumps(ma50_val)},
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

    if isinstance(result, dict) and "error" not in result:
        try:
            raw_score = result["risk_score"]
            if isinstance(raw_score, bool):
                raise TypeError("risk_score cannot be boolean")
            result["risk_score"] = max(0, min(100, round(float(raw_score))))
            verdict = str(result.get("verdict") or "").strip().upper()
            result["verdict"] = verdict if verdict in {"BUY", "HOLD", "SELL"} else "HOLD"
            fallback_reasoning = _heuristic_result(stock_data)["reasoning"]
            raw_reasoning = result.get("reasoning")
            if isinstance(raw_reasoning, dict):
                clean_reasoning = {
                    k: (str(raw_reasoning.get(k)).strip() if raw_reasoning.get(k) is not None else "")
                    or fallback_reasoning[k]
                    for k in ("rsi_insight", "trend_insight", "sentiment_insight")
                }
            else:
                clean_reasoning = fallback_reasoning
            result["reasoning"] = clean_reasoning
            result.setdefault("fallback", False)
            return result
        except (KeyError, TypeError, ValueError):
            pass

    fallback = _heuristic_result(stock_data)
    fallback["fallback"] = True
    return fallback


def _extract_correlation_summary(correlation_matrix) -> dict:
    """Extract unique correlation pairs and min/max pairs from a DataFrame or dict."""
    if correlation_matrix is None:
        return {"pairs": [], "highest_pair": None, "lowest_pair": None, "matrix": {}}

    if hasattr(correlation_matrix, "to_dict"):
        if getattr(correlation_matrix, "empty", False):
            return {"pairs": [], "highest_pair": None, "lowest_pair": None, "matrix": {}}
        tickers = [str(c) for c in correlation_matrix.columns]
        raw_matrix = {
            str(r): {str(c): round(float(correlation_matrix.loc[r, c]), 4) for c in correlation_matrix.columns}
            for r in correlation_matrix.index
        }
    elif isinstance(correlation_matrix, dict) and correlation_matrix:
        tickers = [str(k) for k in correlation_matrix]
        raw_matrix = {
            str(r): {str(c): round(float(v), 4) for c, v in cols.items()}
            for r, cols in correlation_matrix.items()
            if isinstance(cols, dict)
        }
    else:
        return {"pairs": [], "highest_pair": None, "lowest_pair": None, "matrix": {}}

    pairs = []
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            t1, t2 = tickers[i], tickers[j]
            val = raw_matrix.get(t1, {}).get(t2)
            if val is not None:
                pairs.append({"pair": f"{t1}/{t2}", "correlation": round(float(val), 4)})

    highest_pair = max(pairs, key=lambda p: p["correlation"]) if pairs else None
    lowest_pair = min(pairs, key=lambda p: p["correlation"]) if pairs else None
    return {
        "pairs": pairs,
        "highest_pair": highest_pair,
        "lowest_pair": lowest_pair,
        "matrix": raw_matrix,
    }


def _build_portfolio_payload(
    portfolio_metrics: dict,
    correlation_matrix=None,
    ticker_data: dict[str, dict] | None = None,
    benchmark: str = "SPY",
) -> dict:
    """Build a strictly grounded JSON payload from quant_engine outputs and ticker data."""
    eff_weights = portfolio_metrics.get("effective_weights", {}) or {}
    beta_val = _finite_float_or_none(portfolio_metrics.get("beta"))
    bench_symbol = (benchmark or "SPY").strip() or "SPY"

    metrics_block = {
        "sharpe_ratio": round(_to_float(portfolio_metrics.get("sharpe_ratio"), 0.0), 2),
        "sortino_ratio": round(_to_float(portfolio_metrics.get("sortino_ratio"), 0.0), 2),
        "max_drawdown_pct": round(_to_float(portfolio_metrics.get("max_drawdown"), 0.0) * 100.0, 2),
        "benchmark": bench_symbol,
        "beta": round(beta_val, 2) if beta_val is not None else None,
        "var_95_pct": round(_to_float(portfolio_metrics.get("var_95"), 0.0) * 100.0, 2),
        "annualized_return_pct": round(_to_float(portfolio_metrics.get("annualized_return"), 0.0) * 100.0, 2),
        "annualized_vol_pct": round(_to_float(portfolio_metrics.get("annualized_vol"), 0.0) * 100.0, 2),
        "trading_days": int(_to_float(portfolio_metrics.get("trading_days"), 0.0)),
        "short_history": bool(portfolio_metrics.get("short_history", False)),
    }

    weights_pct = {
        str(t): round(float(w) * 100.0, 2)
        for t, w in eff_weights.items()
    }

    per_ticker_block: dict[str, dict] = {}
    source_tickers = ticker_data or {}
    all_tickers = list(dict.fromkeys([*weights_pct.keys(), *source_tickers.keys()]))
    for ticker in all_tickers:
        info = source_tickers.get(ticker, {})
        news_raw = str(info.get("news", "") or "").strip()
        price_val = _finite_float_or_none(info.get("price"))
        rsi_val = _finite_float_or_none(info.get("rsi"))
        ma50_val = _finite_float_or_none(info.get("ma50"))
        per_ticker_block[ticker] = {
            "weight_pct": weights_pct.get(ticker, 0.0),
            "price": round(price_val, 2) if price_val is not None else None,
            "rsi_14": round(rsi_val, 2) if rsi_val is not None else None,
            "ma50": round(ma50_val, 2) if ma50_val is not None else None,
            "risk_score": int(info["risk_score"]) if info.get("risk_score") is not None else None,
            "verdict": info.get("verdict"),
            "news_snippet": news_raw[:300] if news_raw else "",
        }

    return {
        "portfolio_metrics": metrics_block,
        "normalized_weights_pct": weights_pct,
        "correlations": _extract_correlation_summary(correlation_matrix),
        "per_ticker": per_ticker_block,
    }


def _portfolio_fallback(payload: dict, benchmark: str = "SPY") -> dict:
    """Deterministic, metric-grounded fallback when Gemini API is unavailable."""
    m = payload["portfolio_metrics"]
    weights = payload["normalized_weights_pct"]
    corr = payload["correlations"]
    per_ticker = payload["per_ticker"]
    bench_symbol = (benchmark or m.get("benchmark") or "SPY").strip() or "SPY"

    max_weight_ticker = max(weights, key=weights.get) if weights else None
    max_weight_val = weights[max_weight_ticker] if max_weight_ticker else 0.0
    beta = _finite_float_or_none(m.get("beta", m.get("beta_vs_spy")))
    vol = m.get("annualized_vol_pct", 0.0)

    if len(weights) <= 1 or max_weight_val >= 50.0:
        verdict = "CONCENTRATED"
    elif (beta is not None and beta >= 1.2) or vol >= 25.0:
        verdict = "AGGRESSIVE"
    elif (beta is not None and beta <= 0.8) and vol <= 15.0:
        verdict = "DEFENSIVE"
    else:
        verdict = "BALANCED"

    beta_str = f"{beta:.2f}" if beta is not None else "N/A"
    exec_summary = (
        f"The portfolio posts a Sharpe ratio of {m['sharpe_ratio']:.2f} and Sortino ratio of "
        f"{m['sortino_ratio']:.2f} over {m['trading_days']} trading days. "
        f"Market sensitivity (Beta vs {bench_symbol}) is {beta_str}, with a historical max drawdown of "
        f"{m['max_drawdown_pct']:.2f}% and a 95% daily VaR of {m['var_95_pct']:.2f}%."
    )

    high_pair = corr.get("highest_pair")
    low_pair = corr.get("lowest_pair")
    if high_pair and low_pair:
        div_note = (
            f"Highest pairwise correlation is {high_pair['pair']} ({high_pair['correlation']:.2f}) "
            f"and lowest is {low_pair['pair']} ({low_pair['correlation']:.2f}); "
            f"largest allocation is {max_weight_ticker} at {max_weight_val:.2f}%."
        )
    else:
        div_note = (
            f"Single-asset or limited-pair portfolio with {max_weight_ticker or 'N/A'} "
            f"at {max_weight_val:.2f}% weight; cross-asset diversification is limited."
        )

    key_risks = [
        f"Peak-to-trough max drawdown reached {m['max_drawdown_pct']:.2f}% with 95% daily VaR at {m['var_95_pct']:.2f}%.",
        f"Annualized volatility stands at {m['annualized_vol_pct']:.2f}% (Beta vs {bench_symbol}: {beta_str}).",
    ]
    if max_weight_ticker and max_weight_val >= 40.0:
        key_risks.append(
            f"Weight concentration in {max_weight_ticker} ({max_weight_val:.2f}%) amplifies single-name risk."
        )
    if m.get("short_history"):
        key_risks.append(
            f"Short sample window ({m['trading_days']} trading days) reduces statistical confidence."
        )

    ticker_commentary = {}
    for ticker, info in per_ticker.items():
        w = info.get("weight_pct", 0.0)
        rsi = _finite_float_or_none(info.get("rsi_14"))
        price = _finite_float_or_none(info.get("price"))
        ma50 = _finite_float_or_none(info.get("ma50"))
        if price is not None and ma50 is not None and ma50 > 0:
            trend_str = "trading above MA50" if price >= ma50 else "trading below MA50"
        else:
            trend_str = "MA50 N/A"
        rsi_str = f"RSI {rsi:.2f}" if rsi is not None else "RSI N/A"
        ticker_commentary[ticker] = (
            f"Allocated at {w:.2f}% weight; {trend_str} with {rsi_str}."
        )

    return {
        "portfolio_verdict": verdict,
        "executive_summary": exec_summary,
        "diversification_assessment": div_note,
        "key_risks": key_risks,
        "ticker_commentary": ticker_commentary,
        "fallback": True,
    }


def _validate_portfolio_response(
    result: dict,
    payload: dict,
    benchmark: str = "SPY",
) -> dict | None:
    """Validate and normalize structured JSON returned by Gemini."""
    if not isinstance(result, dict) or "error" in result:
        return None
    if not result.get("executive_summary") and not result.get("portfolio_verdict"):
        return None

    fallback_data = _portfolio_fallback(payload, benchmark=benchmark)

    verdict = str(result.get("portfolio_verdict") or "").strip().upper()
    if verdict not in _PORTFOLIO_VERDICTS:
        verdict = fallback_data["portfolio_verdict"]

    raw_exec = result.get("executive_summary")
    exec_summary = (
        (str(raw_exec).strip() if raw_exec is not None else "")
        or fallback_data["executive_summary"]
    )
    raw_div = result.get("diversification_assessment")
    div_assess = (
        (str(raw_div).strip() if raw_div is not None else "")
        or fallback_data["diversification_assessment"]
    )

    raw_risks = result.get("key_risks")
    if isinstance(raw_risks, list):
        key_risks = [str(r).strip() for r in raw_risks if r is not None and str(r).strip()]
    elif isinstance(raw_risks, str) and raw_risks.strip():
        key_risks = [raw_risks.strip()]
    else:
        key_risks = []
    if not key_risks:
        key_risks = fallback_data["key_risks"]

    raw_commentary = result.get("ticker_commentary")
    commentary: dict[str, str] = {}
    if isinstance(raw_commentary, dict):
        commentary = {
            str(k).upper(): str(v).strip()
            for k, v in raw_commentary.items()
            if k is not None and v is not None and str(v).strip()
        }
    elif isinstance(raw_commentary, list):
        for item in raw_commentary:
            if isinstance(item, dict) and item.get("ticker"):
                raw_text = item.get("commentary") or item.get("role")
                text = str(raw_text).strip() if raw_text is not None else ""
                if text:
                    commentary[str(item["ticker"]).upper()] = text

    for ticker, fb_text in fallback_data["ticker_commentary"].items():
        if ticker not in commentary:
            commentary[ticker] = fb_text

    return {
        "portfolio_verdict": verdict,
        "executive_summary": exec_summary,
        "diversification_assessment": div_assess,
        "key_risks": key_risks,
        "ticker_commentary": commentary,
        "fallback": False,
    }


def run_portfolio_analysis(
    portfolio_metrics: dict,
    correlation_matrix=None,
    ticker_data: dict[str, dict] | None = None,
    benchmark: str = "SPY",
) -> dict:
    """Run grounded comparative portfolio synthesis using quant_engine outputs."""
    if not portfolio_metrics:
        return {
            "portfolio_verdict": "BALANCED",
            "executive_summary": "Insufficient portfolio metrics to generate synthesis.",
            "diversification_assessment": "No correlation or weight data available.",
            "key_risks": ["Insufficient historical price overlap for portfolio risk calculation."],
            "ticker_commentary": {},
            "fallback": True,
        }

    payload = _build_portfolio_payload(
        portfolio_metrics,
        correlation_matrix,
        ticker_data,
        benchmark=benchmark,
    )
    prompt = f"""
Analyze the following portfolio using ONLY the exact numbers in the JSON payload below.
Return ONLY valid JSON — no markdown, no extra text.

PORTFOLIO PAYLOAD:
{json.dumps(payload, indent=2)}

REQUIRED OUTPUT SCHEMA:
{{
  "portfolio_verdict": "<AGGRESSIVE|BALANCED|DEFENSIVE|CONCENTRATED>",
  "executive_summary": "<2-3 sentences citing the exact Sharpe, Beta, Max Drawdown %, and 95% VaR % from portfolio_metrics>",
  "diversification_assessment": "<1-2 sentences explicitly referencing the highest/lowest ticker correlation pairs and normalized weight concentration>",
  "key_risks": [
    "<concise risk bullet grounded in the supplied metrics>",
    "<concise risk bullet grounded in the supplied metrics>"
  ],
  "ticker_commentary": {{
    "<TICKER>": "<concise comparative role of each ticker in the portfolio>"
  }}
}}
"""
    raw_result = _safe_generate(
        prompt,
        json_mode=True,
        system_instruction=_PORTFOLIO_SYSTEM_INSTRUCTION,
        model=_MODEL_MAIN,
    )
    validated = _validate_portfolio_response(raw_result, payload, benchmark=benchmark)
    if validated is not None:
        return validated

    return _portfolio_fallback(payload, benchmark=benchmark)


if __name__ == "__main__":
    ticker_input = input("Enter Stock Ticker (e.g., TSLA): ").upper()
    output = run_quant_agent(ticker_input)
    print("\n--- AGENT VERDICT ---")
    print(json.dumps(output, indent=2))
