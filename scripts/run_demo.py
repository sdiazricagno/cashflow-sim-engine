from pathlib import Path

from cashflow_sim.config import load_config
from cashflow_sim.data import build_drivers
from cashflow_sim.optimizer import solve_capacity
from cashflow_sim.reporting import export_run
from cashflow_sim.scenarios import compare_scenarios, run_monte_carlo, run_scenario

ROOT = Path(__file__).resolve().parents[1]
PRESETS = [
    ROOT / "configs" / "private_fund.yaml",
    ROOT / "configs" / "lending_portfolio.yaml",
    ROOT / "configs" / "saas_treasury.yaml",
]


def run_preset(config_path: Path) -> None:
    config = load_config(config_path)
    drivers = build_drivers(config)
    result = run_scenario(config, "base", drivers=drivers)
    comparison = compare_scenarios(config, drivers=drivers)
    monte_carlo = run_monte_carlo(config, drivers=drivers, n_paths=min(config.monte_carlo.n_paths, 80))
    solved = solve_capacity(config, drivers=drivers)
    output = ROOT / "outputs" / "demo" / config_path.stem
    export_run(
        output,
        result,
        comparison=comparison,
        monte_carlo=monte_carlo,
        optimizer={
            "decision": solved.decision,
            "feasible": solved.feasible,
            "iterations": solved.iterations,
        },
    )
    print(f"{config.venture_name}: ending cash {result.metrics['ending_cash']:.0f} -> {output}")


def main() -> None:
    for path in PRESETS:
        run_preset(path)


if __name__ == "__main__":
    main()
