"""Compare two benchmark JSON files and print a Markdown summary table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Placeholder metrics where higher values represent an improvement
HIGHER_IS_BETTER = {
    "hmm_drawdown_reduction_pct",
    "ai_grounding_pass_rate",
}

# Placeholder metrics representing deltas/diffs where directional % improvement is ambiguous
NON_DIRECTIONAL_METRICS = {
    "ledoit_wolf_oos_vol_diff",
    "mlp_vs_ewma_rmse_delta",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _format_value(val: float | None, unit: str = "") -> str:
    if val is None:
        return "N/A"
    suffix = f" {unit}" if unit else ""
    return f"{val:.4f}{suffix}" if isinstance(val, float) else f"{val}{suffix}"


def _format_improvement(
    before: float | None,
    after: float | None,
    higher_is_better: bool = False,
    directional: bool = True,
) -> str:
    if not directional or before is None or after is None:
        return "—"
    if before == 0:
        return "—"

    if higher_is_better:
        pct = ((after - before) / abs(before)) * 100.0
    else:
        pct = ((before - after) / abs(before)) * 100.0

    sign = "+" if pct > 0 else ""
    return f"{sign}{pct:.2f}%"


def build_comparison_table(before_data: dict[str, Any], after_data: dict[str, Any]) -> str:
    """Render a clean Markdown comparison table from before/after benchmark dicts."""
    lines: list[str] = []

    before_commit = before_data.get("git_commit", "unknown")
    after_commit = after_data.get("git_commit", "unknown")
    before_mode = before_data.get("mode", "offline")
    after_mode = after_data.get("mode", "offline")

    lines.append(
        f"**Benchmark Comparison** (`{before_commit}` [{before_mode}] -> `{after_commit}` [{after_mode}])"
    )
    lines.append("")
    lines.append("| Metric | Before | After | % Improvement |")
    lines.append("| --- | ---: | ---: | ---: |")

    before_lat = before_data.get("latency_ms", {})
    after_lat = after_data.get("latency_ms", {})
    all_lat_keys = list(dict.fromkeys([*before_lat.keys(), *after_lat.keys()]))

    for key in all_lat_keys:
        b_entry = before_lat.get(key) or {}
        a_entry = after_lat.get(key) or {}
        for stat in ("p50", "p95"):
            b_val = b_entry.get(stat)
            a_val = a_entry.get(stat)
            imp = _format_improvement(b_val, a_val, higher_is_better=False)
            lines.append(
                f"| `{key}` ({stat.upper()}) | {_format_value(b_val, 'ms')} | "
                f"{_format_value(a_val, 'ms')} | {imp} |"
            )

    before_ph = before_data.get("placeholders", {})
    after_ph = after_data.get("placeholders", {})
    all_ph_keys = list(dict.fromkeys([*before_ph.keys(), *after_ph.keys()]))

    for key in all_ph_keys:
        b_val = before_ph.get(key)
        a_val = after_ph.get(key)
        unit = "ms" if key.endswith("_ms") else ("%" if key.endswith("_pct") else "")
        imp = _format_improvement(
            b_val,
            a_val,
            higher_is_better=key in HIGHER_IS_BETTER,
            directional=key not in NON_DIRECTIONAL_METRICS,
        )
        lines.append(
            f"| `{key}` | {_format_value(b_val, unit)} | "
            f"{_format_value(a_val, unit)} | {imp} |"
        )

    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two QuantInsight-AI benchmark JSON reports.",
    )
    parser.add_argument("before", type=Path, help="Path to baseline JSON (e.g. benchmarks/before.json).")
    parser.add_argument("after", type=Path, help="Path to comparison JSON (e.g. benchmarks/after.json).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    before_data = _load_json(args.before)
    after_data = _load_json(args.after)
    print(build_comparison_table(before_data, after_data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
