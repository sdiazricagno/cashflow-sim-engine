from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cashflow_sim.engine import SimulationResult
from cashflow_sim.scenarios import MonteCarloResult, ScenarioComparison


def _json_ready(value: Any) -> Any:
    if isinstance(value, float) and (value != value or value in {float("inf"), float("-inf")}):
        return None
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


def write_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    return path


def write_ledger_csv(result: SimulationResult, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    result.ledger.to_csv(path, index=False)
    return path


def summary_markdown(
    result: SimulationResult,
    comparison: ScenarioComparison | None = None,
    monte_carlo: MonteCarloResult | None = None,
    optimizer: dict[str, Any] | None = None,
) -> str:
    metrics = result.metrics
    lines = [
        f"# {result.config.venture_name}",
        "",
        f"- Scenario: `{result.scenario}`",
        f"- Currency: {result.config.currency}",
        f"- Periods: {result.config.n_periods} ({result.config.frequency})",
        f"- Ending cash: {metrics['ending_cash']:,.0f}",
        f"- Minimum cash: {metrics['min_cash']:,.0f}",
        f"- Ending NAV / equity: {metrics['ending_nav']:,.0f}",
        f"- IRR: {_fmt_pct(metrics['irr'])}",
        f"- XIRR: {_fmt_pct(metrics['xirr'])}",
        f"- MOIC: {_fmt_num(metrics['moic'])}",
        f"- Runway (periods): {_fmt_num(metrics['runway_periods'])}",
        f"- Max facility utilization: {_fmt_pct(metrics['max_facility_utilization'])}",
        f"- Min-cash breach periods: {metrics['min_cash_breach_periods']}",
        f"- Covenant breach periods: {metrics['covenant_breach_periods']}",
        "",
    ]
    if comparison is not None:
        lines.extend(["## Scenario comparison", "", _frame_to_markdown(comparison.diff), ""])
    if monte_carlo is not None:
        summary = monte_carlo.summary
        lines.extend(
            [
                "## Monte Carlo",
                "",
                f"- Paths: {summary['n_paths']}",
                f"- Ending cash P5 / P50 / P95: {summary['ending_cash_p5']:,.0f} / "
                f"{summary['ending_cash_p50']:,.0f} / {summary['ending_cash_p95']:,.0f}",
                f"- Breach probability: {_fmt_pct(summary['breach_probability'])}",
                f"- Min-cash breach probability: {_fmt_pct(summary['min_cash_breach_probability'])}",
                f"- Covenant breach probability: {_fmt_pct(summary['covenant_breach_probability'])}",
                "",
            ]
        )
    if optimizer is not None:
        lines.extend(
            [
                "## Capacity solver",
                "",
                f"- Decision: {optimizer['decision']:.4f}",
                f"- Feasible: {optimizer['feasible']}",
                f"- Iterations: {optimizer['iterations']}",
                "",
            ]
        )
    return "\n".join(lines)


def _fmt_pct(value: Any) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    return f"{100.0 * float(value):.2f}%"


def _fmt_num(value: Any) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    if isinstance(value, float) and value == float("inf"):
        return "inf"
    return f"{float(value):.3f}"


def _frame_to_markdown(frame: pd.DataFrame) -> str:
    columns = [str(col) for col in frame.columns]
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for record in frame.itertuples(index=False):
        cells = []
        for value in record:
            if isinstance(value, float):
                cells.append(f"{value:.4g}")
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def plot_liquidity_bridge(result: SimulationResult, path: Path) -> Path:
    ledger = result.ledger
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(ledger["period"], ledger["cash_end"], label="Cash", color="#1f4e79", linewidth=2)
    ax.plot(ledger["period"], ledger["liquidity"], label="Cash + undrawn facility", color="#2e7d4f")
    ax.axhline(result.config.min_cash, color="#b23a48", linestyle="--", label="Min cash")
    ax.set_title(f"{result.config.venture_name}: liquidity bridge")
    ax.set_xlabel("Period")
    ax.set_ylabel(result.config.currency)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_monte_carlo_fan(monte_carlo: MonteCarloResult, title: str, path: Path) -> Path:
    fan = monte_carlo.cash_fan
    x = range(len(fan))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(x, fan["p5"], fan["p95"], color="#9bb7d4", alpha=0.45, label="P5-P95")
    ax.fill_between(x, fan["p25"], fan["p75"], color="#4f81bd", alpha=0.45, label="P25-P75")
    ax.plot(x, fan["p50"], color="#1f4e79", linewidth=2, label="P50")
    ax.set_title(title)
    ax.set_xlabel("Period")
    ax.set_ylabel("Cash")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_scenario_comparison(comparison: ScenarioComparison, path: Path) -> Path:
    diff = comparison.diff
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(diff["scenario"], diff["ending_cash"], color="#1f4e79")
    ax.set_title(f"{comparison.base.config.venture_name}: ending cash by scenario")
    ax.set_ylabel(comparison.base.config.currency)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def export_run(
    output_dir: str | Path,
    result: SimulationResult,
    comparison: ScenarioComparison | None = None,
    monte_carlo: MonteCarloResult | None = None,
    optimizer: dict[str, Any] | None = None,
) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = {
        "ledger": write_ledger_csv(result, out / "ledger.csv"),
        "metrics": write_json(result.metrics, out / "metrics.json"),
        "summary": out / "summary.md",
        "liquidity": plot_liquidity_bridge(result, out / "liquidity_bridge.png"),
    }
    written["summary"].write_text(
        summary_markdown(result, comparison=comparison, monte_carlo=monte_carlo, optimizer=optimizer),
        encoding="utf-8",
    )
    if comparison is not None:
        comparison.diff.to_csv(out / "scenario_diff.csv", index=False)
        written["scenario_diff"] = out / "scenario_diff.csv"
        written["scenario_chart"] = plot_scenario_comparison(comparison, out / "scenario_comparison.png")
    if monte_carlo is not None:
        monte_carlo.cash_fan.to_csv(out / "monte_carlo_cash_fan.csv", index=False)
        write_json(monte_carlo.summary, out / "monte_carlo_summary.json")
        written["mc_fan"] = plot_monte_carlo_fan(
            monte_carlo,
            f"{result.config.venture_name}: Monte Carlo cash fan",
            out / "monte_carlo_fan.png",
        )
    if result.breaches:
        pd.DataFrame(result.breaches).to_csv(out / "breaches.csv", index=False)
        written["breaches"] = out / "breaches.csv"
    return written
