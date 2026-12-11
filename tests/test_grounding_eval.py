from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd

import agent

_PORTFOLIO_SCHEMA_KEYS = {
    "portfolio_verdict",
    "executive_summary",
    "diversification_assessment",
    "key_risks",
    "ticker_commentary",
    "fallback",
}
_STOCK_SCHEMA_KEYS = {"risk_score", "verdict", "reasoning", "fallback"}
_VALID_PORTFOLIO_VERDICTS = {"AGGRESSIVE", "BALANCED", "DEFENSIVE", "CONCENTRATED"}
_VALID_STOCK_VERDICTS = {"BUY", "HOLD", "SELL"}


def _extract_numbers(text: str) -> set[float]:
    """Extract numeric tokens (ignoring percentages' '%' suffix) from prose."""
    return {float(tok) for tok in re.findall(r"-?\d+(?:\.\d+)?", text)}


def _has_valid_portfolio_schema(res: dict[str, Any], expected_tickers: set[str]) -> bool:
    if not isinstance(res, dict) or not _PORTFOLIO_SCHEMA_KEYS.issubset(res.keys()):
        return False
    if res["portfolio_verdict"] not in _VALID_PORTFOLIO_VERDICTS:
        return False
    if not isinstance(res["executive_summary"], str) or not res["executive_summary"].strip():
        return False
    if "None" in res["executive_summary"] or "None" in res["diversification_assessment"]:
        return False
    if not isinstance(res["diversification_assessment"], str) or not res["diversification_assessment"].strip():
        return False
    if not isinstance(res["key_risks"], list) or len(res["key_risks"]) == 0:
        return False
    if not all(isinstance(item, str) and item.strip() for item in res["key_risks"]):
        return False
    if not isinstance(res["ticker_commentary"], dict):
        return False
    if not expected_tickers.issubset(set(res["ticker_commentary"].keys())):
        return False
    if not all(
        isinstance(v, str) and v.strip() and v.strip() != "None"
        for v in res["ticker_commentary"].values()
    ):
        return False
    return isinstance(res["fallback"], bool)


def _has_valid_stock_schema(res: dict[str, Any]) -> bool:
    if not isinstance(res, dict) or not _STOCK_SCHEMA_KEYS.issubset(res.keys()):
        return False
    if isinstance(res["risk_score"], bool) or not isinstance(res["risk_score"], int):
        return False
    if not 0 <= res["risk_score"] <= 100:
        return False
    if res["verdict"] not in _VALID_STOCK_VERDICTS:
        return False
    reasoning = res["reasoning"]
    if not isinstance(reasoning, dict) or not reasoning:
        return False
    if not all(isinstance(v, str) and v.strip() for v in reasoning.values()):
        return False
    return isinstance(res["fallback"], bool)


def _eval_balanced_portfolio_llm_grounding() -> bool:
    metrics = {
        "annualized_return": 0.1420,
        "annualized_vol": 0.1680,
        "sharpe_ratio": 1.15,
        "sortino_ratio": 1.62,
        "max_drawdown": -0.1140,
        "beta": 0.95,
        "var_95": -0.0185,
        "effective_weights": {"AAPL": 0.40, "MSFT": 0.35, "JPM": 0.25},
        "trading_days": 252,
        "short_history": False,
    }
    corr = pd.DataFrame(
        [[1.0, 0.68, 0.32], [0.68, 1.0, 0.29], [0.32, 0.29, 1.0]],
        index=["AAPL", "MSFT", "JPM"],
        columns=["AAPL", "MSFT", "JPM"],
    )
    tickers = {
        "AAPL": {"price": 215.4, "rsi": 55.0, "ma50": 208.0, "risk_score": 45, "verdict": "HOLD"},
        "MSFT": {"price": 420.1, "rsi": 52.3, "ma50": 410.5, "risk_score": 45, "verdict": "HOLD"},
        "JPM": {"price": 198.7, "rsi": 49.8, "ma50": 192.0, "risk_score": 45, "verdict": "HOLD"},
    }
    llm_payload = {
        "portfolio_verdict": "BALANCED",
        "executive_summary": (
            "Sharpe is 1.15 with Sortino 1.62, Beta 0.95, Max Drawdown -11.40%, "
            "and 95% daily VaR -1.85% over 252 trading days."
        ),
        "diversification_assessment": (
            "Highest correlation is AAPL/MSFT (0.68) and lowest is MSFT/JPM (0.29); "
            "AAPL leads allocation at 40.00%."
        ),
        "key_risks": [
            "Max drawdown of -11.40% and 95% VaR of -1.85%.",
            "Annualized volatility stands at 16.80%.",
        ],
        "ticker_commentary": {
            "AAPL": "40.00% core holding above MA50.",
            "MSFT": "35.00% software anchor.",
            "JPM": "25.00% financial diversifier.",
        },
    }

    captured: dict[str, Any] = {}

    def fake_gen(**kwargs: Any) -> SimpleNamespace:
        captured["prompt"] = kwargs.get("contents", "")
        captured["system"] = kwargs.get("config").system_instruction
        return SimpleNamespace(text=json.dumps(llm_payload))

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_gen
    with patch.object(agent, "_get_client", return_value=mock_client):
        res = agent.run_portfolio_analysis(metrics, correlation_matrix=corr, ticker_data=tickers)

    if not _has_valid_portfolio_schema(res, {"AAPL", "MSFT", "JPM"}):
        return False
    if res["fallback"] is not False or res["portfolio_verdict"] != "BALANCED":
        return False
    nums = _extract_numbers(res["executive_summary"] + " " + res["diversification_assessment"])
    expected_nums = {1.15, 0.95, -11.4, -1.85, 0.68, 0.29, 40.0}
    return expected_nums.issubset(nums) and "STRICT GROUNDING RULE" in captured["system"]


def _eval_concentrated_fallback_grounding() -> bool:
    metrics = {
        "annualized_return": 0.2850,
        "annualized_vol": 0.2910,
        "sharpe_ratio": 1.48,
        "sortino_ratio": 2.10,
        "max_drawdown": -0.2245,
        "beta": 1.38,
        "var_95": -0.0312,
        "effective_weights": {"NVDA": 0.70, "AAPL": 0.30},
        "trading_days": 180,
        "short_history": False,
    }
    corr = pd.DataFrame(
        [[1.0, 0.61], [0.61, 1.0]],
        index=["NVDA", "AAPL"],
        columns=["NVDA", "AAPL"],
    )
    tickers = {
        "NVDA": {"price": 132.0, "rsi": 66.5, "ma50": 120.0, "risk_score": 45, "verdict": "HOLD"},
        "AAPL": {"price": 212.0, "rsi": 51.0, "ma50": 215.0, "risk_score": 65, "verdict": "HOLD"},
    }

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("API offline")
    with (
        patch.object(agent, "_get_client", return_value=mock_client),
        patch.object(agent.time, "sleep", return_value=None),
    ):
        res = agent.run_portfolio_analysis(metrics, correlation_matrix=corr, ticker_data=tickers)

    if not _has_valid_portfolio_schema(res, {"NVDA", "AAPL"}):
        return False
    if res["fallback"] is not True or res["portfolio_verdict"] != "CONCENTRATED":
        return False
    summary = res["executive_summary"]
    div = res["diversification_assessment"]
    return (
        "1.48" in summary
        and "2.10" in summary
        and "-22.45%" in summary
        and "-3.12%" in summary
        and "1.38" in summary
        and "70.00%" in div
        and "NVDA/AAPL" in div
        and "above MA50" in res["ticker_commentary"]["NVDA"]
        and "below MA50" in res["ticker_commentary"]["AAPL"]
    )


def _eval_aggressive_verdict_alignment() -> bool:
    metrics = {
        "annualized_return": 0.2400,
        "annualized_vol": 0.3250,
        "sharpe_ratio": 0.92,
        "sortino_ratio": 1.25,
        "max_drawdown": -0.2810,
        "beta": 1.45,
        "var_95": -0.0365,
        "effective_weights": {"TSLA": 0.34, "NVDA": 0.33, "PLTR": 0.33},
        "trading_days": 200,
        "short_history": False,
    }
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("API offline")
    with (
        patch.object(agent, "_get_client", return_value=mock_client),
        patch.object(agent.time, "sleep", return_value=None),
    ):
        res = agent.run_portfolio_analysis(metrics)

    return (
        _has_valid_portfolio_schema(res, {"TSLA", "NVDA", "PLTR"})
        and res["portfolio_verdict"] == "AGGRESSIVE"
        and "0.92" in res["executive_summary"]
        and "32.50%" in " ".join(res["key_risks"])
    )


def _eval_defensive_verdict_alignment() -> bool:
    metrics = {
        "annualized_return": 0.0850,
        "annualized_vol": 0.1020,
        "sharpe_ratio": 1.05,
        "sortino_ratio": 1.44,
        "max_drawdown": -0.0640,
        "beta": 0.55,
        "var_95": -0.0110,
        "effective_weights": {"JNJ": 0.25, "PG": 0.25, "KO": 0.25, "WMT": 0.25},
        "trading_days": 252,
        "short_history": False,
    }
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("API offline")
    with (
        patch.object(agent, "_get_client", return_value=mock_client),
        patch.object(agent.time, "sleep", return_value=None),
    ):
        res = agent.run_portfolio_analysis(metrics)

    return (
        _has_valid_portfolio_schema(res, {"JNJ", "PG", "KO", "WMT"})
        and res["portfolio_verdict"] == "DEFENSIVE"
        and "0.55" in res["executive_summary"]
        and "-6.40%" in res["executive_summary"]
    )


def _eval_null_beta_and_short_history_grounding() -> bool:
    metrics = {
        "annualized_return": 0.1100,
        "annualized_vol": 0.1950,
        "sharpe_ratio": 0.78,
        "sortino_ratio": 1.02,
        "max_drawdown": -0.0950,
        "beta": None,
        "var_95": -0.0210,
        "effective_weights": {"INFY.NS": 0.50, "TCS.NS": 0.50},
        "trading_days": 42,
        "short_history": True,
    }
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("API offline")
    with (
        patch.object(agent, "_get_client", return_value=mock_client),
        patch.object(agent.time, "sleep", return_value=None),
    ):
        res = agent.run_portfolio_analysis(metrics)

    return (
        _has_valid_portfolio_schema(res, {"INFY.NS", "TCS.NS"})
        and "N/A" in res["executive_summary"]
        and "42 trading days" in " ".join(res["key_risks"])
    )


def _eval_fenced_list_commentary_normalization() -> bool:
    metrics = {
        "annualized_return": 0.16,
        "annualized_vol": 0.21,
        "sharpe_ratio": 1.12,
        "sortino_ratio": 1.50,
        "max_drawdown": -0.1320,
        "beta": 1.08,
        "var_95": -0.0220,
        "effective_weights": {"AAPL": 0.40, "MSFT": 0.30, "GOOGL": 0.30},
        "trading_days": 252,
        "short_history": False,
    }
    fenced = """```json
    {
      "portfolio_verdict": "balanced",
      "executive_summary": "Sharpe 1.12, Beta 1.08, Max Drawdown -13.20%, VaR -2.20%.",
      "diversification_assessment": "Balanced 40/30/30 weights across mega-cap tech.",
      "key_risks": "Single-sector concentration risk across mega-cap tech.",
      "ticker_commentary": [
        {"ticker": "aapl", "commentary": "Core 40.00% anchor."},
        {"ticker": "msft", "role": "Cloud 30.00% sleeve."}
      ]
    }
    ```"""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=fenced)
    with patch.object(agent, "_get_client", return_value=mock_client):
        res = agent.run_portfolio_analysis(metrics)

    return (
        _has_valid_portfolio_schema(res, {"AAPL", "MSFT", "GOOGL"})
        and res["fallback"] is False
        and res["portfolio_verdict"] == "BALANCED"
        and res["ticker_commentary"]["AAPL"] == "Core 40.00% anchor."
        and res["ticker_commentary"]["MSFT"] == "Cloud 30.00% sleeve."
        and "30.00%" in res["ticker_commentary"]["GOOGL"]
    )


def _eval_malformed_portfolio_llm_responses() -> bool:
    metrics = {
        "annualized_return": 0.12,
        "annualized_vol": 0.18,
        "sharpe_ratio": 0.88,
        "sortino_ratio": 1.15,
        "max_drawdown": -0.1050,
        "beta": 1.02,
        "var_95": -0.0195,
        "effective_weights": {"SPY": 0.60, "QQQ": 0.40},
        "trading_days": 252,
        "short_history": False,
    }
    malformed_payloads = [
        "not json at all {{{",
        json.dumps(["unexpected", "json", "list"]),
        json.dumps(
            {
                "portfolio_verdict": "UNKNOWN_VERDICT",
                "executive_summary": None,
                "diversification_assessment": None,
                "key_risks": [None, ""],
                "ticker_commentary": {"SPY": None, "QQQ": 123},
            }
        ),
        json.dumps({"executive_summary": "", "portfolio_verdict": ""}),
    ]

    for raw_text in malformed_payloads:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text=raw_text)
        with (
            patch.object(agent, "_get_client", return_value=mock_client),
            patch.object(agent.time, "sleep", return_value=None),
        ):
            res = agent.run_portfolio_analysis(metrics)
        if not _has_valid_portfolio_schema(res, {"SPY", "QQQ"}):
            return False
    return True


def _eval_empty_portfolio_metrics_resilience() -> bool:
    res = agent.run_portfolio_analysis({})
    return (
        _has_valid_portfolio_schema(res, set())
        and res["fallback"] is True
        and "Insufficient" in res["executive_summary"]
    )


def _eval_stock_sell_verdict_and_grounding() -> bool:
    stock_data = {"price": 92.0, "rsi": 78.5, "ma50": 110.0}
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("API offline")
    with (
        patch.object(agent, "_get_client", return_value=mock_client),
        patch.object(agent.time, "sleep", return_value=None),
        patch.object(agent, "get_news", return_value="Bearish guidance."),
        patch.object(agent, "get_sentiment", return_value={"label": "Negative", "polarity": -0.3}),
    ):
        res = agent.run_quant_agent("TSLA", stock_data=stock_data)

    return (
        _has_valid_stock_schema(res)
        and res["fallback"] is True
        and res["risk_score"] == 85
        and res["verdict"] == "SELL"
        and "78.5" in res["reasoning"]["rsi_insight"]
        and "downtrend" in res["reasoning"]["trend_insight"]
    )


def _eval_stock_buy_verdict_and_grounding() -> bool:
    stock_data = {"price": 155.0, "rsi": 25.0, "ma50": 140.0}
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("API offline")
    with (
        patch.object(agent, "_get_client", return_value=mock_client),
        patch.object(agent.time, "sleep", return_value=None),
        patch.object(agent, "get_news", return_value="Strong earnings beat."),
        patch.object(agent, "get_sentiment", return_value={"label": "Positive", "polarity": 0.4}),
    ):
        res = agent.run_quant_agent("AAPL", stock_data=stock_data)

    return (
        _has_valid_stock_schema(res)
        and res["fallback"] is True
        and res["risk_score"] == 35
        and res["verdict"] == "BUY"
        and "25.0" in res["reasoning"]["rsi_insight"]
        and "uptrend" in res["reasoning"]["trend_insight"]
    )


def _eval_malformed_stock_llm_responses() -> bool:
    stock_data = {"price": 180.0, "rsi": 52.0, "ma50": 175.0}
    malformed_stock_outputs = [
        json.dumps({"risk_score": 145, "verdict": "STRONG_BUY", "reasoning": None}),
        json.dumps({"risk_score": True, "verdict": "BUY"}),
        json.dumps({"risk_score": "not_a_number", "verdict": "HOLD"}),
        "corrupted {json",
    ]
    for raw_text in malformed_stock_outputs:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text=raw_text)
        with (
            patch.object(agent, "_get_client", return_value=mock_client),
            patch.object(agent.time, "sleep", return_value=None),
            patch.object(agent, "get_news", return_value="Mixed news."),
            patch.object(agent, "get_sentiment", return_value={"label": "Neutral", "polarity": 0.0}),
        ):
            res = agent.run_quant_agent("MSFT", stock_data=stock_data)
        if not _has_valid_stock_schema(res):
            return False

    # Missing/None fields inside stock_data should also degrade without TypeError/KeyError
    sparse_stock = {"price": None, "rsi": None}
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("API offline")
    with (
        patch.object(agent, "_get_client", return_value=mock_client),
        patch.object(agent.time, "sleep", return_value=None),
        patch.object(agent, "get_news", return_value=""),
        patch.object(agent, "get_sentiment", return_value={"label": "Neutral", "polarity": 0.0}),
    ):
        sparse_res = agent.run_quant_agent("XYZ", stock_data=sparse_stock)
    return _has_valid_stock_schema(sparse_res)


_GROUNDING_EVAL_CASES = (
    _eval_balanced_portfolio_llm_grounding,
    _eval_concentrated_fallback_grounding,
    _eval_aggressive_verdict_alignment,
    _eval_defensive_verdict_alignment,
    _eval_null_beta_and_short_history_grounding,
    _eval_fenced_list_commentary_normalization,
    _eval_malformed_portfolio_llm_responses,
    _eval_empty_portfolio_metrics_resilience,
    _eval_stock_sell_verdict_and_grounding,
    _eval_stock_buy_verdict_and_grounding,
    _eval_malformed_stock_llm_responses,
)


def evaluate_ai_grounding_pass_rate() -> float:
    """Run all deterministic offline AI grounding evaluations and return pass rate in [0.0, 1.0]."""
    passed = sum(1 for case_fn in _GROUNDING_EVAL_CASES if case_fn())
    return float(passed / len(_GROUNDING_EVAL_CASES))


def test_grounding_eval_cases_individually():
    for case_fn in _GROUNDING_EVAL_CASES:
        assert case_fn(), f"Grounding evaluation case failed: {case_fn.__name__}"


def test_evaluate_ai_grounding_pass_rate_returns_perfect_offline_score():
    pass_rate = evaluate_ai_grounding_pass_rate()
    assert isinstance(pass_rate, float)
    assert 0.0 <= pass_rate <= 1.0
    assert pass_rate == 1.0
