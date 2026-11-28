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
