import argparse
import json
from pathlib import Path

from cashflow_sim.config import load_config
from cashflow_sim.engine import run_scenarios
from cashflow_sim.plots import plot_result


def _clean(value):
    if isinstance(value, float):
        return None if value != value else round(value, 6)
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cashflow-sim")
    parser.add_argument("configs", nargs="+", help="YAML config paths")
    parser.add_argument("--output", default="docs", help="directory for charts")
    parser.add_argument("--results-json", default="", help="optional metrics dump")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--no-monte-carlo", action="store_true")
    args = parser.parse_args(argv)

    output = Path(args.output)
    summary = []
    for path in args.configs:
        config = load_config(path)
        for result in run_scenarios(config, monte_carlo=not args.no_monte_carlo):
            metrics = {k: _clean(v) for k, v in result["metrics"].items()}
            mc = {k: _clean(v) for k, v in result["monte_carlo"].items()}
            row = {
                "config": str(path),
                "name": result["name"],
                "kind": result["kind"],
                "scenario": result["scenario"],
                "metrics": metrics,
                "monte_carlo": mc,
            }
            summary.append(row)
            print(f"{result['name']} [{result['kind']}/{result['scenario']}]")
            for key, value in metrics.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:,.4f}")
                else:
                    print(f"  {key}: {value}")
            if mc:
                print("  monte_carlo:")
                for key, value in mc.items():
                    print(f"    {key}: {value}")
            if not args.skip_plots and result["scenario"] == "base":
                plot_result(result, output)
    if args.results_json:
        Path(args.results_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0
