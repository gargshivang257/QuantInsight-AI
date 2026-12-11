from types import SimpleNamespace
from unittest.mock import MagicMock

import tools


def test_parse_yfinance_nested_and_legacy_schemas():
    nested_raw = [
        {
            "content": {
                "title": "Apple Unveils New AI Silicon",
                "canonicalUrl": {"url": "https://finance.yahoo.com/news/apple-ai"},
                "provider": {"displayName": "Reuters"},
            }
        },
        {
            "content": {
                "title": "Apple Unveils New AI Silicon",  # duplicate should be skipped
                "canonicalUrl": {"url": "https://finance.yahoo.com/news/apple-ai-dup"},
                "provider": {"displayName": "Reuters"},
            }
        },
        {
            "title": "Legacy Flat Schema Headline",
            "link": "https://finance.yahoo.com/news/legacy",
            "publisher": "Bloomberg",
        },
    ]

    items = tools._parse_yfinance_news(nested_raw, limit=5)
    assert len(items) == 2
    assert items[0] == {
        "title": "Apple Unveils New AI Silicon",
        "publisher": "Reuters",
        "url": "https://finance.yahoo.com/news/apple-ai",
    }
    assert items[1] == {
        "title": "Legacy Flat Schema Headline",
        "publisher": "Bloomberg",
        "url": "https://finance.yahoo.com/news/legacy",
    }


def test_get_news_items_falls_back_to_rss_when_yfinance_empty(monkeypatch):
    tools.get_news_items.clear()
    tools.get_news.clear()

    monkeypatch.setattr(tools.yf, "Ticker", lambda _t: SimpleNamespace(news=[]))

    sample_rss = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>NVDA Beats Earnings Expectations - CNBC</title>
          <link>https://example.com/nvda-1</link>
          <source>CNBC</source>
        </item>
        <item>
          <title>Data Center Demand Accelerates</title>
          <link>https://example.com/nvda-2</link>
        </item>
      </channel>
    </rss>"""

    mock_resp = MagicMock(status_code=200, content=sample_rss)
    monkeypatch.setattr(tools.requests, "get", lambda *args, **kwargs: mock_resp)

    items = tools.get_news_items("NVDA", limit=5)
    assert len(items) == 2
    assert items[0] == {
        "title": "NVDA Beats Earnings Expectations",
        "publisher": "CNBC",
        "url": "https://example.com/nvda-1",
    }
    assert items[1] == {
        "title": "Data Center Demand Accelerates",
        "publisher": "Yahoo Finance",
        "url": "https://example.com/nvda-2",
    }

    summary = tools.get_news("NVDA")
    assert "NVDA Beats Earnings Expectations" in summary
    assert "Data Center Demand Accelerates" in summary


def test_get_stock_metrics_monotonic_rsi_and_short_history_none(monkeypatch):
    import numpy as np
    import pandas as pd

    tools.get_stock_metrics.clear()

    # 1. Monotonic-up 60-bar series -> RSI == 100.0 (not NaN)
    up_dates = pd.date_range("2026-01-01", periods=60, freq="B")
    up_df = pd.DataFrame({"Close": np.linspace(100.0, 160.0, 60)}, index=up_dates)
    monkeypatch.setattr(tools.yf, "Ticker", lambda _t: SimpleNamespace(history=lambda period="6mo": up_df))
    res_up = tools.get_stock_metrics("up_test")
    assert res_up["rsi"] == 100.0
    assert res_up["ma50"] is not None

    # 2. Short history (<50 bars, >=15 bars) -> ma50 is None, rsi is float
    tools.get_stock_metrics.clear()
    short_df = pd.DataFrame({"Close": np.linspace(100.0, 125.0, 25)}, index=up_dates[:25])
    monkeypatch.setattr(tools.yf, "Ticker", lambda _t: SimpleNamespace(history=lambda period="6mo": short_df))
    res_short = tools.get_stock_metrics("SHORT_TEST")
    assert res_short["rsi"] == 100.0
    assert res_short["ma50"] is None

    # 3. Very short history (<15 bars) -> both rsi and ma50 are None
    tools.get_stock_metrics.clear()
    tiny_df = pd.DataFrame({"Close": np.linspace(100.0, 109.0, 10)}, index=up_dates[:10])
    monkeypatch.setattr(tools.yf, "Ticker", lambda _t: SimpleNamespace(history=lambda period="6mo": tiny_df))
    res_tiny = tools.get_stock_metrics("TINY_TEST")
    assert res_tiny["rsi"] is None
    assert res_tiny["ma50"] is None


def test_ticker_normalization_and_no_failure_caching(monkeypatch):
    import pandas as pd

    tools.get_stock_metrics.clear()
    calls = []

    def fake_ticker(sym):
        calls.append(sym)
        if len(calls) == 1:
            return SimpleNamespace(history=lambda period="6mo": pd.DataFrame())
        dates = pd.date_range("2026-01-01", periods=55, freq="B")
        df = pd.DataFrame({"Close": [100.0 + i for i in range(55)]}, index=dates)
        return SimpleNamespace(history=lambda period="6mo": df)

    monkeypatch.setattr(tools.yf, "Ticker", fake_ticker)

    # First call fails -> must NOT cache error
    err_res = tools.get_stock_metrics(" aapl ")
    assert "error" in err_res
    assert calls == ["AAPL"]

    # Second call with normalized equivalent ticker retries and succeeds, then hits cache
    ok_res_1 = tools.get_stock_metrics("AAPL")
    ok_res_2 = tools.get_stock_metrics("  aapl")
    assert "error" not in ok_res_1
    assert ok_res_1 == ok_res_2
    assert calls == ["AAPL", "AAPL"]


def test_rss_locale_parameterized_for_india_and_us(monkeypatch):
    tools.get_news_items.clear()
    tools.get_news.clear()
    monkeypatch.setattr(tools.yf, "Ticker", lambda _t: SimpleNamespace(news=[]))

    requested_urls = []
    sample_rss = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><item>
      <title>Headline One</title>
      <link>https://example.com/1</link>
    </item></channel></rss>"""

    def fake_get(url, **_kwargs):
        requested_urls.append(url)
        if "feeds.finance.yahoo.com" in url:
            return MagicMock(status_code=404, content=b"")
        return MagicMock(status_code=200, content=sample_rss)

    monkeypatch.setattr(tools.requests, "get", fake_get)

    tools.get_news_items("RELIANCE.NS", limit=5)
    assert any("gl=IN&ceid=IN:en" in u for u in requested_urls)

    requested_urls.clear()
    tools.get_news_items("500325.BO", limit=5)
    assert any("gl=IN&ceid=IN:en" in u for u in requested_urls)

    requested_urls.clear()
    tools.get_news_items("MSFT", limit=5)
    assert any("gl=US&ceid=US:en" in u for u in requested_urls)
