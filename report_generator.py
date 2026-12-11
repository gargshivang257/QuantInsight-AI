"""Pure-Python Quant Tear-Sheet generator (printable HTML & Markdown)."""

from __future__ import annotations

import html
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from quant_engine import BENCHMARK_OPTIONS


def _fmt_pct(value: float | None, decimals: int = 2, signed: bool = False) -> str:
    if value is None:
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}%"
    return fmt.format(float(value) * 100.0)


def _fmt_num(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{decimals}f}"


def _format_date_range(
    date_range: tuple[str, str] | list[str] | None,
    portfolio_metrics: Mapping[str, Any],
    data_quality: Mapping[str, Any] | None,
) -> str:
    if date_range and len(date_range) == 2:
        return f"{date_range[0]} to {date_range[1]}"
    if data_quality and data_quality.get("date_range"):
        dq_range = data_quality["date_range"]
        if len(dq_range) == 2:
            return f"{dq_range[0]} to {dq_range[1]}"
    cum = portfolio_metrics.get("cumulative_returns")
    if cum is not None and hasattr(cum, "index") and len(cum) > 0:
        start = str(cum.index.min())[:10]
        end = str(cum.index.max())[:10]
        return f"{start} to {end}"
    return "N/A"


def _resolve_benchmark_label(benchmark: str) -> str:
    sym = benchmark.strip()
    meta = BENCHMARK_OPTIONS.get(sym.upper())
    if meta and meta.get("label"):
        return str(meta["label"])
    return sym


def _normalize_weights_dict(
    weights: Mapping[str, float] | None,
    portfolio_metrics: Mapping[str, Any],
    tickers: list[str],
) -> dict[str, float]:
    raw = weights if weights is not None else portfolio_metrics.get("effective_weights") or {}
    if not raw and tickers:
        eq = 1.0 / len(tickers)
        return {t: eq for t in tickers}
    cleaned = {str(k): max(0.0, float(v)) for k, v in raw.items()}
    total = sum(cleaned.values())
    if total > 0:
        return {k: v / total for k, v in cleaned.items()}
    if tickers:
        eq = 1.0 / len(tickers)
        return {t: eq for t in tickers}
    return {}


def _prepare_tearsheet_context(
    portfolio_metrics: Mapping[str, Any],
    tickers: Iterable[str] | None = None,
    weights: Mapping[str, float] | None = None,
    benchmark: str = "SPY",
    risk_free_rate: float | None = None,
    date_range: tuple[str, str] | list[str] | None = None,
    data_quality: Mapping[str, Any] | None = None,
    optimization_results: Mapping[str, Any] | None = None,
    stress_results: Sequence[Mapping[str, Any]] | None = None,
    mc_results: Mapping[str, Any] | None = None,
    title: str = "QuantInsight-AI — Quantitative Portfolio Tear-Sheet",
) -> dict[str, Any]:
    """Normalize portfolio, optimization, stress-test, and data quality fields for rendering."""
    eff_weights_src = portfolio_metrics.get("effective_weights") or {}
    if tickers is not None:
        ticker_list = [str(t) for t in tickers]
    elif weights is not None:
        ticker_list = [str(t) for t in weights]
    else:
        ticker_list = [str(t) for t in eff_weights_src]

    norm_weights = _normalize_weights_dict(weights, portfolio_metrics, ticker_list)
    if not ticker_list:
        ticker_list = list(norm_weights.keys())

    rf_val = (
        float(risk_free_rate)
        if risk_free_rate is not None
        else float(
            portfolio_metrics.get(
                "risk_free_rate",
                portfolio_metrics.get("rf_rate", 0.04),
            )
        )
    )
    bench_symbol = benchmark.strip() or "SPY"
    bench_label = _resolve_benchmark_label(bench_symbol)
    range_str = _format_date_range(date_range, portfolio_metrics, data_quality)
    trading_days = portfolio_metrics.get("trading_days", "N/A")

    cvar_hist = portfolio_metrics.get("cvar_95")
    if cvar_hist is None and mc_results is not None:
        cvar_hist = mc_results.get("cvar_95")
        cvar_label = "95% CVaR (1Y Monte Carlo)"
    else:
        cvar_label = "95% CVaR (Daily Historical)"

    peak_dt = portfolio_metrics.get("max_drawdown_peak_date")
    trough_dt = portfolio_metrics.get("max_drawdown_trough_date")
    dd_note = ""
    if peak_dt is not None and trough_dt is not None:
        dd_note = f"{str(peak_dt)[:10]} -> {str(trough_dt)[:10]}"

    metrics_rows: list[dict[str, str]] = [
        {
            "metric": "Annualized Return (CAGR)",
            "value": _fmt_pct(portfolio_metrics.get("annualized_return"), signed=True),
            "notes": f"{trading_days} trading days (geometric)",
        },
        {
            "metric": "Arithmetic Ann. Return",
            "value": _fmt_pct(
                portfolio_metrics.get(
                    "arithmetic_annualized_return",
                    portfolio_metrics.get("annualized_return"),
                ),
                signed=True,
            ),
            "notes": "Mean daily return × 252 (Sharpe basis)",
        },
        {
            "metric": "Annualized Volatility",
            "value": _fmt_pct(portfolio_metrics.get("annualized_vol")),
            "notes": "Annualized (252d)",
        },
        {
            "metric": "Sharpe Ratio",
            "value": _fmt_num(portfolio_metrics.get("sharpe_ratio")),
            "notes": f"Arith. mean, Rf = {_fmt_pct(rf_val)}",
        },
        {
            "metric": "Sortino Ratio",
            "value": _fmt_num(portfolio_metrics.get("sortino_ratio")),
            "notes": "Downside deviation vs daily Rf",
        },
        {
            "metric": "Max Drawdown",
            "value": _fmt_pct(portfolio_metrics.get("max_drawdown")),
            "notes": dd_note or "Peak-to-trough",
        },
        {
            "metric": f"Beta (vs {bench_symbol})",
            "value": _fmt_num(portfolio_metrics.get("beta")),
            "notes": bench_label,
        },
        {
            "metric": "95% Historical VaR (Daily)",
            "value": _fmt_pct(portfolio_metrics.get("var_95")),
            "notes": "5th percentile daily return",
        },
        {
            "metric": cvar_label,
            "value": _fmt_pct(cvar_hist),
            "notes": "Expected tail shortfall (<= 5th pct)",
        },
    ]

    if mc_results is not None and portfolio_metrics.get("cvar_95") is not None:
        metrics_rows.append(
            {
                "metric": "Monte Carlo 1Y 95% CVaR",
                "value": _fmt_pct(mc_results.get("cvar_95")),
                "notes": f"{mc_results.get('n_paths', 1000)} GBM paths",
            }
        )

    dq_warnings: list[str] = []
    dq_missing: dict[str, float] = {}
    dq_summary = "Standard alignment (no data quality report provided)."
    if data_quality:
        dq_warnings = [str(w) for w in (data_quality.get("warnings") or [])]
        dq_missing = {
            str(k): float(v)
            for k, v in (data_quality.get("missing_data_pct") or {}).items()
        }
        aligned_rows = data_quality.get("aligned_rows", trading_days)
        dropped_cnt = data_quality.get("dropped_dates_count", 0)
        dropped_pct = data_quality.get("dropped_pct", 0.0)
        method = data_quality.get("method", "inner")
        dq_summary = (
            f"Method: {method} | Aligned Rows: {aligned_rows} | "
            f"Dropped Dates: {dropped_cnt} ({dropped_pct:.2f}%)"
        )

    if portfolio_metrics.get("warning"):
        port_warn = str(portfolio_metrics["warning"])
        if port_warn not in dq_warnings:
            dq_warnings.append(port_warn)

    opt_section: dict[str, Any] | None = None
    if optimization_results:
        max_s = optimization_results.get("max_sharpe", {})
        min_v = optimization_results.get("min_volatility", {})
        max_w = max_s.get("weights", {})
        min_w = min_v.get("weights", {})
        opt_assets = list(
            dict.fromkeys(
                [
                    *ticker_list,
                    *[str(a) for a in (optimization_results.get("assets") or [])],
                    *[str(a) for a in max_w],
                    *[str(a) for a in min_w],
                ]
            )
        )
        weight_rows = [
            {
                "ticker": asset,
                "current": _fmt_pct(norm_weights.get(asset, 0.0), decimals=1),
                "max_sharpe": _fmt_pct(max_w.get(asset, 0.0), decimals=1),
                "min_vol": _fmt_pct(min_w.get(asset, 0.0), decimals=1),
            }
            for asset in opt_assets
        ]
        opt_section = {
            "use_ledoit_wolf": bool(optimization_results.get("use_ledoit_wolf", False)),
            "summary": [
                {
                    "portfolio": "Current Portfolio",
                    "return": _fmt_pct(
                        portfolio_metrics.get(
                            "arithmetic_annualized_return",
                            portfolio_metrics.get("annualized_return"),
                        ),
                        signed=True,
                    ),
                    "cagr": _fmt_pct(portfolio_metrics.get("annualized_return"), signed=True),
                    "vol": _fmt_pct(portfolio_metrics.get("annualized_vol")),
                    "sharpe": _fmt_num(portfolio_metrics.get("sharpe_ratio")),
                },
                {
                    "portfolio": "Max Sharpe",
                    "return": _fmt_pct(max_s.get("return"), signed=True),
                    "cagr": _fmt_pct(max_s.get("cagr"), signed=True),
                    "vol": _fmt_pct(max_s.get("volatility")),
                    "sharpe": _fmt_num(max_s.get("sharpe")),
                },
                {
                    "portfolio": "Min Volatility",
                    "return": _fmt_pct(min_v.get("return"), signed=True),
                    "cagr": _fmt_pct(min_v.get("cagr"), signed=True),
                    "vol": _fmt_pct(min_v.get("volatility")),
                    "sharpe": _fmt_num(min_v.get("sharpe")),
                },
            ],
            "weights": weight_rows,
        }

    stress_rows: list[dict[str, str]] = []
    if stress_results:
        for row in stress_results:
            stress_rows.append(
                {
                    "scenario": str(row.get("scenario", "Scenario")),
                    "window": f"{row.get('start_date', '')} to {row.get('end_date', '')}",
                    "days": str(row.get("trading_days", "—")),
                    "current_return": _fmt_pct(row.get("current_total_return"), signed=True),
                    "max_sharpe_return": _fmt_pct(row.get("max_sharpe_total_return"), signed=True),
                    "current_dd": _fmt_pct(row.get("current_max_drawdown")),
                    "max_sharpe_dd": _fmt_pct(row.get("max_sharpe_max_drawdown")),
                }
            )

    return {
        "title": title,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "tickers": ticker_list,
        "weights": norm_weights,
        "benchmark_symbol": bench_symbol,
        "benchmark_label": bench_label,
        "risk_free_rate_str": _fmt_pct(rf_val),
        "date_range": range_str,
        "trading_days": trading_days,
        "metrics_rows": metrics_rows,
        "dq_summary": dq_summary,
        "dq_missing": dq_missing,
        "dq_warnings": dq_warnings,
        "optimization": opt_section,
        "stress_rows": stress_rows,
    }


def generate_tearsheet_html(
    portfolio_metrics: Mapping[str, Any],
    tickers: Iterable[str] | None = None,
    weights: Mapping[str, float] | None = None,
    benchmark: str = "SPY",
    risk_free_rate: float | None = None,
    date_range: tuple[str, str] | list[str] | None = None,
    data_quality: Mapping[str, Any] | None = None,
    optimization_results: Mapping[str, Any] | None = None,
    stress_results: Sequence[Mapping[str, Any]] | None = None,
    mc_results: Mapping[str, Any] | None = None,
    title: str = "QuantInsight-AI — Quantitative Portfolio Tear-Sheet",
) -> str:
    """Compile a self-contained, printable HTML Quant Tear-Sheet."""
    ctx = _prepare_tearsheet_context(
        portfolio_metrics=portfolio_metrics,
        tickers=tickers,
        weights=weights,
        benchmark=benchmark,
        risk_free_rate=risk_free_rate,
        date_range=date_range,
        data_quality=data_quality,
        optimization_results=optimization_results,
        stress_results=stress_results,
        mc_results=mc_results,
        title=title,
    )

    esc = html.escape
    weights_chips = " ".join(
        f"<span class='chip'><strong>{esc(t)}</strong>: {w * 100:.1f}%</span>"
        for t, w in ctx["weights"].items()
    )
    if not weights_chips:
        weights_chips = "<span class='muted'>N/A</span>"

    metrics_html = "\n".join(
        (
            "<tr>"
            f"<td>{esc(r['metric'])}</td>"
            f"<td class='num'><strong>{esc(r['value'])}</strong></td>"
            f"<td class='muted'>{esc(r['notes'])}</td>"
            "</tr>"
        )
        for r in ctx["metrics_rows"]
    )

    dq_missing_html = ""
    if ctx["dq_missing"]:
        items = " · ".join(
            f"{esc(t)}: {pct:.2f}% missing" for t, pct in ctx["dq_missing"].items()
        )
        dq_missing_html = f"<p class='meta-line'><strong>Missing Data Rates:</strong> {items}</p>"

    if ctx["dq_warnings"]:
        warn_items = "\n".join(f"<li>{esc(w)}</li>" for w in ctx["dq_warnings"])
        dq_warnings_html = f"<div class='alert warn'><strong>Data Quality Warnings</strong><ul>{warn_items}</ul></div>"
    else:
        dq_warnings_html = "<div class='alert ok'>No calendar alignment or staleness warnings detected.</div>"

    opt_html = "<p class='muted'>Optimization results were not included in this export.</p>"
    if ctx["optimization"]:
        opt = ctx["optimization"]
        cov_label = "Ledoit-Wolf Shrinkage" if opt["use_ledoit_wolf"] else "Sample Covariance"
        stat_rows = "\n".join(
            (
                "<tr>"
                f"<td>{esc(s['portfolio'])}</td>"
                f"<td class='num'>{esc(s['return'])}</td>"
                f"<td class='num'>{esc(s['cagr'])}</td>"
                f"<td class='num'>{esc(s['vol'])}</td>"
                f"<td class='num'><strong>{esc(s['sharpe'])}</strong></td>"
                "</tr>"
            )
            for s in opt["summary"]
        )
        w_rows = "\n".join(
            (
                "<tr>"
                f"<td><strong>{esc(w['ticker'])}</strong></td>"
                f"<td class='num'>{esc(w['current'])}</td>"
                f"<td class='num'>{esc(w['max_sharpe'])}</td>"
                f"<td class='num'>{esc(w['min_vol'])}</td>"
                "</tr>"
            )
            for w in opt["weights"]
        )
        opt_html = (
            f"<p class='meta-line'><strong>Covariance Estimator:</strong> {esc(cov_label)}</p>"
            "<div class='grid-2'>"
            "<div>"
            "<h3>Portfolio Profile Comparison</h3>"
            "<table><thead><tr><th>Portfolio</th><th class='num'>Ann. Return</th>"
            "<th class='num'>CAGR</th><th class='num'>Ann. Vol</th><th class='num'>Sharpe</th></tr></thead>"
            f"<tbody>{stat_rows}</tbody></table>"
            "</div>"
            "<div>"
            "<h3>Allocation Weights Comparison</h3>"
            "<table><thead><tr><th>Ticker</th><th class='num'>Current</th>"
            "<th class='num'>Max Sharpe</th><th class='num'>Min Vol</th></tr></thead>"
            f"<tbody>{w_rows}</tbody></table>"
            "</div>"
            "</div>"
        )

    if ctx["stress_rows"]:
        stress_body = "\n".join(
            (
                "<tr>"
                f"<td><strong>{esc(r['scenario'])}</strong></td>"
                f"<td>{esc(r['window'])}</td>"
                f"<td class='num'>{esc(r['days'])}</td>"
                f"<td class='num'>{esc(r['current_return'])}</td>"
                f"<td class='num'>{esc(r['max_sharpe_return'])}</td>"
                f"<td class='num'>{esc(r['current_dd'])}</td>"
                f"<td class='num'>{esc(r['max_sharpe_dd'])}</td>"
                "</tr>"
            )
            for r in ctx["stress_rows"]
        )
        stress_html = (
            "<table><thead><tr>"
            "<th>Scenario</th><th>Window</th><th class='num'>Days</th>"
            "<th class='num'>Current Return</th><th class='num'>Max Sharpe Return</th>"
            "<th class='num'>Current Max DD</th><th class='num'>Max Sharpe Max DD</th>"
            f"</tr></thead><tbody>{stress_body}</tbody></table>"
        )
    else:
        stress_html = (
            "<p class='muted'>No preset historical stress-test windows "
            "(2020 COVID Crash / 2022 Rate-Hike Drawdown) covered by the selected date range.</p>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{esc(ctx['title'])}</title>
  <style>
    :root {{
      --ink: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --bg: #f8fafc;
      --card: #ffffff;
      --accent: #0284c7;
      --warn-bg: #fffbeb;
      --warn-border: #f59e0b;
      --ok-bg: #ecfdf5;
      --ok-border: #10b981;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      font-size: 14px;
      line-height: 1.5;
    }}
    .sheet {{
      max-width: 980px;
      margin: 0 auto;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 28px 32px;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    }}
    header {{
      border-bottom: 2px solid var(--ink);
      padding-bottom: 14px;
      margin-bottom: 20px;
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
      flex-wrap: wrap;
    }}
    h1 {{ margin: 0; font-size: 22px; letter-spacing: -0.02em; }}
    h2 {{
      margin: 24px 0 10px;
      font-size: 15px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--accent);
      border-bottom: 1px solid var(--border);
      padding-bottom: 4px;
    }}
    h3 {{ margin: 8px 0; font-size: 14px; color: var(--ink); }}
    .subtitle {{ color: var(--muted); font-size: 12px; }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }}
    .kpi {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      background: #f8fafc;
    }}
    .kpi .label {{ font-size: 11px; text-transform: uppercase; color: var(--muted); }}
    .kpi .val {{ font-size: 15px; font-weight: 600; margin-top: 2px; }}
    .chip {{
      display: inline-block;
      padding: 3px 8px;
      margin: 2px 4px 2px 0;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: #f1f5f9;
      font-size: 12px;
    }}
    .meta-line {{ margin: 6px 0 10px; font-size: 13px; }}
    .muted {{ color: var(--muted); }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 8px 0 12px;
      font-size: 13px;
    }}
    th, td {{
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }}
    th {{
      background: #f1f5f9;
      font-weight: 600;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }}
    .alert {{
      padding: 10px 14px;
      border-radius: 6px;
      border-left: 4px solid;
      margin: 10px 0;
      font-size: 13px;
    }}
    .alert.warn {{ background: var(--warn-bg); border-color: var(--warn-border); }}
    .alert.ok {{ background: var(--ok-bg); border-color: var(--ok-border); }}
    .alert ul {{ margin: 6px 0 0 18px; padding: 0; }}
    footer {{
      margin-top: 24px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
      font-size: 11px;
      color: var(--muted);
    }}
    @media print {{
      body {{ background: #ffffff; padding: 0; }}
      .sheet {{ border: none; box-shadow: none; padding: 0; max-width: 100%; }}
    }}
    @media (max-width: 720px) {{
      .grid-2 {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="sheet">
    <header>
      <div>
        <h1>{esc(ctx['title'])}</h1>
        <div class="subtitle">Generated: {esc(ctx['generated_at'])}</div>
      </div>
      <div class="subtitle">Tickers: {esc(', '.join(ctx['tickers']) or 'N/A')}</div>
    </header>

    <h2>Portfolio Summary</h2>
    <div class="summary-grid">
      <div class="kpi"><div class="label">Benchmark</div><div class="val">{esc(ctx['benchmark_label'])}</div></div>
      <div class="kpi"><div class="label">Risk-Free Rate</div><div class="val">{esc(ctx['risk_free_rate_str'])}</div></div>
      <div class="kpi"><div class="label">Date Range</div><div class="val">{esc(ctx['date_range'])}</div></div>
      <div class="kpi"><div class="label">Trading Days</div><div class="val">{esc(str(ctx['trading_days']))}</div></div>
    </div>
    <div class="meta-line"><strong>Normalized Weights:</strong> {weights_chips}</div>

    <h2>Data Integrity &amp; Quality Notes</h2>
    <p class="meta-line">{esc(ctx['dq_summary'])}</p>
    {dq_missing_html}
    {dq_warnings_html}

    <h2>Core Risk Metrics</h2>
    <table>
      <thead><tr><th>Metric</th><th class="num">Value</th><th>Notes</th></tr></thead>
      <tbody>{metrics_html}</tbody>
    </table>

    <h2>Optimization Comparison</h2>
    {opt_html}

    <h2>Historical Stress Tests</h2>
    {stress_html}

    <footer>
      Not financial advice. For educational and quantitative research purposes only.
    </footer>
  </div>
</body>
</html>
"""


def generate_tearsheet_markdown(
    portfolio_metrics: Mapping[str, Any],
    tickers: Iterable[str] | None = None,
    weights: Mapping[str, float] | None = None,
    benchmark: str = "SPY",
    risk_free_rate: float | None = None,
    date_range: tuple[str, str] | list[str] | None = None,
    data_quality: Mapping[str, Any] | None = None,
    optimization_results: Mapping[str, Any] | None = None,
    stress_results: Sequence[Mapping[str, Any]] | None = None,
    mc_results: Mapping[str, Any] | None = None,
    title: str = "QuantInsight-AI — Quantitative Portfolio Tear-Sheet",
) -> str:
    """Compile a Markdown Quant Tear-Sheet."""
    ctx = _prepare_tearsheet_context(
        portfolio_metrics=portfolio_metrics,
        tickers=tickers,
        weights=weights,
        benchmark=benchmark,
        risk_free_rate=risk_free_rate,
        date_range=date_range,
        data_quality=data_quality,
        optimization_results=optimization_results,
        stress_results=stress_results,
        mc_results=mc_results,
        title=title,
    )

    lines: list[str] = [
        f"# {ctx['title']}",
        "",
        f"*Generated: {ctx['generated_at']}*",
        "",
        "## Portfolio Summary",
        f"- **Tickers:** {', '.join(ctx['tickers']) if ctx['tickers'] else 'N/A'}",
        f"- **Weights:** {', '.join(f'{t} {w * 100:.1f}%' for t, w in ctx['weights'].items()) or 'N/A'}",
        f"- **Benchmark:** {ctx['benchmark_label']}",
        f"- **Risk-Free Rate:** {ctx['risk_free_rate_str']}",
        f"- **Date Range:** {ctx['date_range']} ({ctx['trading_days']} trading days)",
        "",
        "## Data Integrity & Quality Notes",
        f"- {ctx['dq_summary']}",
    ]

    if ctx["dq_missing"]:
        miss_str = ", ".join(f"{t}: {pct:.2f}%" for t, pct in ctx["dq_missing"].items())
        lines.append(f"- **Missing Data Rates:** {miss_str}")
    if ctx["dq_warnings"]:
        lines.append("- **Warnings:**")
        for w in ctx["dq_warnings"]:
            lines.append(f"  - {w}")
    else:
        lines.append("- No calendar alignment or staleness warnings detected.")

    lines.extend(
        [
            "",
            "## Core Risk Metrics",
            "| Metric | Value | Notes |",
            "|---|---:|---|",
        ]
    )
    for r in ctx["metrics_rows"]:
        lines.append(f"| {r['metric']} | {r['value']} | {r['notes']} |")

    lines.extend(["", "## Optimization Comparison"])
    if ctx["optimization"]:
        opt = ctx["optimization"]
        cov_label = "Ledoit-Wolf Shrinkage" if opt["use_ledoit_wolf"] else "Sample Covariance"
        lines.extend(
            [
                f"*Covariance Estimator: {cov_label}*",
                "",
                "| Portfolio | Ann. Return | CAGR | Ann. Vol | Sharpe |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for s in opt["summary"]:
            lines.append(
                f"| {s['portfolio']} | {s['return']} | {s['cagr']} | {s['vol']} | {s['sharpe']} |"
            )
        lines.extend(
            [
                "",
                "| Ticker | Current | Max Sharpe | Min Volatility |",
                "|---|---:|---:|---:|",
            ]
        )
        for w in opt["weights"]:
            lines.append(
                f"| {w['ticker']} | {w['current']} | {w['max_sharpe']} | {w['min_vol']} |"
            )
    else:
        lines.append("Optimization results were not included in this export.")

    lines.extend(["", "## Historical Stress Tests"])
    if ctx["stress_rows"]:
        lines.extend(
            [
                "| Scenario | Window | Days | Current Return | Max Sharpe Return | Current Max DD | Max Sharpe Max DD |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in ctx["stress_rows"]:
            lines.append(
                f"| {r['scenario']} | {r['window']} | {r['days']} | "
                f"{r['current_return']} | {r['max_sharpe_return']} | "
                f"{r['current_dd']} | {r['max_sharpe_dd']} |"
            )
    else:
        lines.append(
            "No preset historical stress-test windows covered by the selected date range."
        )

    lines.extend(
        [
            "",
            "---",
            "*Not financial advice. For educational and quantitative research purposes only.*",
        ]
    )
    return "\n".join(lines) + "\n"
