import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import agent


def _sample_portfolio_metrics() -> dict:
    return {
        "annualized_return": 0.1845,
        "annualized_vol": 0.2210,
        "sharpe_ratio": 1.32,
        "sortino_ratio": 1.85,
        "max_drawdown": -0.1425,
        "beta": 1.18,
        "var_95": -0.0235,
        "effective_weights": {"AAPL": 0.5, "TSLA": 0.3, "NVDA": 0.2},
        "trading_days": 126,
        "short_history": False,
        "warning": None,
    }


def _sample_corr_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "AAPL": [1.0, 0.35, 0.72],
            "TSLA": [0.35, 1.0, 0.64],
            "NVDA": [0.72, 0.64, 1.0],
        },
        index=["AAPL", "TSLA", "NVDA"],
    )


def _sample_ticker_data() -> dict:
    return {
        "AAPL": {"price": 210.5, "rsi": 54.2, "ma50": 202.0, "risk_score": 38, "verdict": "BUY", "news": "Apple services hit record."},
        "TSLA": {"price": 245.0, "rsi": 68.4, "ma50": 230.0, "risk_score": 66, "verdict": "HOLD", "news": "Tesla delivery numbers mixed."},
        "NVDA": {"price": 135.2, "rsi": 72.1, "ma50": 120.5, "risk_score": 71, "verdict": "HOLD", "news": "NVDA AI chip demand strong."},
    }


def test_prompt_injects_quant_metrics_and_correlation_pairs(monkeypatch):
    captured = {}

    valid_payload = {
        "portfolio_verdict": "AGGRESSIVE",
        "executive_summary": "Sharpe is 1.32, Beta is 1.18, Max Drawdown is -14.25%, and 95% VaR is -2.35%.",
        "diversification_assessment": "Highest correlation is AAPL/NVDA (0.72) and lowest is AAPL/TSLA (0.35); AAPL holds 50.00%.",
        "key_risks": ["Drawdown of -14.25% and 95% VaR of -2.35%."],
        "ticker_commentary": {
            "AAPL": "Core 50% anchor.",
            "TSLA": "High-beta satellite at 30%.",
            "NVDA": "Momentum sleeve at 20%.",
        },
    }

    def fake_generate_content(**kwargs):
        captured["model"] = kwargs.get("model")
        captured["contents"] = kwargs.get("contents")
        captured["config"] = kwargs.get("config")
        return SimpleNamespace(text=json.dumps(valid_payload))

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate_content
    monkeypatch.setattr(agent, "_get_client", lambda: mock_client)

    result = agent.run_portfolio_analysis(
        _sample_portfolio_metrics(),
        correlation_matrix=_sample_corr_df(),
        ticker_data=_sample_ticker_data(),
    )

    assert captured["model"] == "gemini-4-hydrogen"
    assert captured["config"].response_mime_type == "application/json"
    assert "STRICT GROUNDING RULE" in captured["config"].system_instruction

    prompt_text = captured["contents"]
    assert "1.32" in prompt_text
    assert "1.85" in prompt_text
    assert "-14.25" in prompt_text
    assert "1.18" in prompt_text
    assert "-2.35" in prompt_text
    assert "AAPL/NVDA" in prompt_text
    assert "AAPL/TSLA" in prompt_text
    assert "0.72" in prompt_text
    assert "0.35" in prompt_text
    assert "50.0" in prompt_text
    assert result["fallback"] is False
    assert result["portfolio_verdict"] == "AGGRESSIVE"


def test_valid_json_with_fences_and_list_commentary_parses_cleanly(monkeypatch):
    fenced_json = """```json
    {
      "portfolio_verdict": "balanced",
      "executive_summary": "Portfolio Sharpe 1.32, Beta 1.18, Max Drawdown -14.25%, VaR -2.35%.",
      "diversification_assessment": "AAPL/NVDA 0.72 vs AAPL/TSLA 0.35.",
      "key_risks": ["Beta 1.18", "Concentration in AAPL at 50%"],
      "ticker_commentary": [
        {"ticker": "AAPL", "commentary": "Primary core weight."},
        {"ticker": "TSLA", "commentary": "Volatile growth sleeve."}
      ]
    }
    ```"""

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=fenced_json)
    monkeypatch.setattr(agent, "_get_client", lambda: mock_client)

    result = agent.run_portfolio_analysis(
        _sample_portfolio_metrics(),
        correlation_matrix=_sample_corr_df(),
        ticker_data=_sample_ticker_data(),
    )

    assert result["fallback"] is False
    assert result["portfolio_verdict"] == "BALANCED"
    assert len(result["key_risks"]) == 2
    assert result["ticker_commentary"]["AAPL"] == "Primary core weight."
    assert result["ticker_commentary"]["TSLA"] == "Volatile growth sleeve."
    assert "NVDA" in result["ticker_commentary"]


def test_malformed_json_degrades_gracefully_without_crashing(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text="not valid json {{{")
    monkeypatch.setattr(agent, "_get_client", lambda: mock_client)

    result = agent.run_portfolio_analysis(
        _sample_portfolio_metrics(),
        correlation_matrix=_sample_corr_df(),
        ticker_data=_sample_ticker_data(),
    )

    assert result["fallback"] is True
    assert result["portfolio_verdict"] in {"AGGRESSIVE", "BALANCED", "DEFENSIVE", "CONCENTRATED"}
    assert "1.32" in result["executive_summary"]
    assert "-14.25%" in result["executive_summary"]
    assert "-2.35%" in result["executive_summary"]
    assert "AAPL/NVDA" in result["diversification_assessment"]
    assert "AAPL/TSLA" in result["diversification_assessment"]
    assert len(result["key_risks"]) >= 1
    assert set(result["ticker_commentary"].keys()) == {"AAPL", "TSLA", "NVDA"}


def test_api_failure_falls_back_to_lite_model_then_heuristic(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)

    valid_lite = json.dumps({
        "portfolio_verdict": "CONCENTRATED",
        "executive_summary": "Sharpe 1.32, Beta 1.18, Drawdown -14.25%, VaR -2.35%.",
        "diversification_assessment": "AAPL at 50% dominates; AAPL/TSLA is 0.35.",
        "key_risks": ["50% weight in AAPL."],
        "ticker_commentary": {"AAPL": "50% anchor", "TSLA": "30% growth", "NVDA": "20% AI"},
    })

    calls = []

    def side_effect(**kwargs):
        calls.append(kwargs["model"])
        if kwargs["model"] == "gemini-4-hydrogen":
            raise RuntimeError("Main model quota exceeded")
        return SimpleNamespace(text=valid_lite)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = side_effect
    monkeypatch.setattr(agent, "_get_client", lambda: mock_client)

    result = agent.run_portfolio_analysis(
        _sample_portfolio_metrics(),
        correlation_matrix=_sample_corr_df(),
        ticker_data=_sample_ticker_data(),
    )

    assert calls == ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-3.5-flash-lite"]
    assert result["fallback"] is False
    assert result["portfolio_verdict"] == "CONCENTRATED"

    # Now simulate both models failing
    mock_client.models.generate_content.side_effect = RuntimeError("Network down")
    fallback_result = agent.run_portfolio_analysis(
        _sample_portfolio_metrics(),
        correlation_matrix=_sample_corr_df(),
        ticker_data=_sample_ticker_data(),
    )
    assert fallback_result["fallback"] is True
    assert fallback_result["portfolio_verdict"] == "CONCENTRATED"


def test_empty_portfolio_metrics_degrades_gracefully():
    result = agent.run_portfolio_analysis({})
    assert result["fallback"] is True
    assert "Insufficient" in result["executive_summary"]
    assert isinstance(result["key_risks"], list)
