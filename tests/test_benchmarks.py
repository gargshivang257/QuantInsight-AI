from __future__ import annotations

import json

from benchmarks.compare import build_comparison_table
from benchmarks.run_benchmarks import main as run_benchmarks_main
from benchmarks.run_benchmarks import run_benchmarks


def test_run_benchmarks_offline_schema_and_placeholders(tmp_path):
    out_file = tmp_path / "before.json"
    exit_code = run_benchmarks_main(["--output", str(out_file), "--mode", "offline", "--iterations", "3"])
    assert exit_code == 0
    assert out_file.exists()

    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["mode"] == "offline"
    assert data["iterations"] == 3
    assert isinstance(data["timestamp"], str) and data["timestamp"]
    assert isinstance(data["git_commit"], str) and data["git_commit"]
    assert isinstance(data["python_version"], str) and data["python_version"]

    expected_latency_keys = {
        "compute_portfolio_metrics",
        "run_backtest_sma",
        "run_backtest_rsi",
        "data_retrieval_uncached",
        "data_retrieval_cached",
    }
    assert set(data["latency_ms"].keys()) == expected_latency_keys
    for stats in data["latency_ms"].values():
        assert set(stats.keys()) == {"p50", "p95"}
        assert stats["p50"] >= 0.0
        assert stats["p95"] >= stats["p50"]

    expected_placeholders = {
        "monte_carlo_1000_ms",
        "markowitz_solve_ms",
        "ledoit_wolf_oos_vol_diff",
        "hmm_drawdown_reduction_pct",
        "mlp_vs_ewma_rmse_delta",
        "ai_grounding_pass_rate",
    }
    assert set(data["placeholders"].keys()) == expected_placeholders
    assert isinstance(data["placeholders"]["monte_carlo_1000_ms"], float)
    assert data["placeholders"]["monte_carlo_1000_ms"] >= 0.0
    assert isinstance(data["placeholders"]["markowitz_solve_ms"], float)
    assert data["placeholders"]["markowitz_solve_ms"] >= 0.0
    assert isinstance(data["placeholders"]["ledoit_wolf_oos_vol_diff"], float)
    assert isinstance(data["placeholders"]["hmm_drawdown_reduction_pct"], float)
    assert data["placeholders"]["hmm_drawdown_reduction_pct"] > 0.0
    assert isinstance(data["placeholders"]["mlp_vs_ewma_rmse_delta"], float)
    assert isinstance(data["placeholders"]["ai_grounding_pass_rate"], float)
    assert 0.0 <= data["placeholders"]["ai_grounding_pass_rate"] <= 1.0
    assert data["placeholders"]["ai_grounding_pass_rate"] == 1.0


def test_compare_renders_markdown_table_with_improvement():
    before = run_benchmarks(mode="offline", iterations=2)
    after = {
        **before,
        "latency_ms": {
            **before["latency_ms"],
            "compute_portfolio_metrics": {"p50": 1.0, "p95": 2.0},
        },
        "placeholders": {
            **before["placeholders"],
            "monte_carlo_1000_ms": 12.5,
        },
    }
    before["latency_ms"]["compute_portfolio_metrics"] = {"p50": 2.0, "p95": 4.0}
    before["placeholders"]["mlp_vs_ewma_rmse_delta"] = None

    table = build_comparison_table(before, after)
    assert "| Metric | Before | After | % Improvement |" in table
    assert "`compute_portfolio_metrics` (P50)" in table
    assert "+50.00%" in table
    assert "`monte_carlo_1000_ms`" in table
    assert "`mlp_vs_ewma_rmse_delta`" in table
    assert "`ai_grounding_pass_rate`" in table
    assert "N/A" in table
