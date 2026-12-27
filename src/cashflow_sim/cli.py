from __future__ import annotations

import argparse
import json

from cashflow_sim.config import load_config
from cashflow_sim.data import build_drivers, write_driver_table
from cashflow_sim.optimizer import solve_capacity
from cashflow_sim.reporting import export_run
from cashflow_sim.scenarios import compare_scenarios, run_monte_carlo, run_scenario


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="Path to venture YAML config")
    parser.add_argument("--output", default="outputs/run", help="Output directory")
    parser.add_argument("--scenario", default="base", help="Scenario name")
    parser.add_argument("--seed", type=int, default=None, help="Override driver seed")
    parser.add_argument("--drivers", default=None, help="Optional CSV/Parquet driver table")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cashflow-sim", description="Config-driven cash-flow simulation")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a deterministic scenario and optional Monte Carlo")
    _add_config(run_p)
    run_p.add_argument("--monte-carlo", action="store_true", help="Also run the Monte Carlo fan")
    run_p.add_argument("--paths", type=int, default=None, help="Monte Carlo path count")

    cmp_p = sub.add_parser("compare", help="Compare named scenarios against base")
    _add_config(cmp_p)
    cmp_p.add_argument("--scenarios", default=None, help="Comma-separated scenario names")

    opt_p = sub.add_parser("optimize", help="Solve deployable capacity or burn under constraints")
    _add_config(opt_p)

    val_p = sub.add_parser("validate-config", help="Validate a YAML config")
    val_p.add_argument("--config", required=True)

    gen_p = sub.add_parser("generate-sample", help="Write the synthetic driver schedule")
    gen_p.add_argument("--config", required=True)
    gen_p.add_argument("--output", default="outputs/sample_drivers.csv")
    gen_p.add_argument("--seed", type=int, default=None)
    return parser


def _drivers(config_path: str, seed: int | None, table: str | None):
    config = load_config(config_path)
    drivers = build_drivers(config, seed=seed, table_path=table)
    return config, drivers


def cmd_run(args: argparse.Namespace) -> int:
    config, drivers = _drivers(args.config, args.seed, args.drivers)
    result = run_scenario(config, args.scenario, drivers=drivers)
    mc = None
    if args.monte_carlo:
        mc = run_monte_carlo(
            config, drivers=drivers, n_paths=args.paths, seed=args.seed, scenario=args.scenario
        )
    export_run(args.output, result, monte_carlo=mc)
    print(json.dumps({"output": args.output, "metrics": result.metrics}, default=str))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    config, drivers = _drivers(args.config, args.seed, args.drivers)
    names = args.scenarios.split(",") if args.scenarios else list(config.scenarios)
    comparison = compare_scenarios(config, scenario_names=names, drivers=drivers)
    export_run(args.output, comparison.base, comparison=comparison)
    print(comparison.diff.to_string(index=False))
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    config, drivers = _drivers(args.config, args.seed, args.drivers)
    solved = solve_capacity(config, drivers=drivers, scenario=args.scenario)
    payload = {
        "decision": solved.decision,
        "feasible": solved.feasible,
        "iterations": solved.iterations,
        "metrics": solved.result.metrics,
        "diagnostics": solved.diagnostics,
    }
    export_run(args.output, solved.result, optimizer=payload)
    print(json.dumps(payload, default=str))
    return 0 if solved.feasible else 2


def cmd_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(
        json.dumps(
            {
                "venture_name": config.venture_name,
                "venture_type": config.venture_type,
                "n_periods": config.n_periods,
                "scenarios": list(config.scenarios),
            }
        )
    )
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    drivers = build_drivers(config, seed=args.seed)
    path = write_driver_table(drivers, args.output)
    print(str(path))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    commands = {
        "run": cmd_run,
        "compare": cmd_compare,
        "optimize": cmd_optimize,
        "validate-config": cmd_validate,
        "generate-sample": cmd_generate,
    }
    return commands[args.command](args)
