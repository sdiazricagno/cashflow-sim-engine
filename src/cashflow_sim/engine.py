from pathlib import Path
from typing import Any

from cashflow_sim.config import load_config, scenario_params
from cashflow_sim.fund import monte_carlo_fund, simulate_fund
from cashflow_sim.lending import monte_carlo_lending, simulate_lending
from cashflow_sim.project import monte_carlo_project, simulate_project
from cashflow_sim.treasury import simulate_treasury

RUNNERS = {
    "fund_pacing": (simulate_fund, monte_carlo_fund),
    "lending_portfolio": (simulate_lending, monte_carlo_lending),
    "project_finance": (simulate_project, monte_carlo_project),
    "treasury": (simulate_treasury, None),
}


def run_config(config: dict[str, Any], scenario: str = "base", monte_carlo: bool = True) -> dict[str, Any]:
    params = scenario_params(config, scenario)
    simulate, mc_fn = RUNNERS[params["kind"]]
    frame, metrics = simulate(params)
    public = {k: v for k, v in metrics.items() if not str(k).endswith("cashflows")}
    result = {
        "name": params["name"],
        "kind": params["kind"],
        "scenario": scenario,
        "cashflows": frame,
        "metrics": public,
        "monte_carlo": {},
    }
    if monte_carlo and mc_fn is not None and scenario == "base":
        mc = mc_fn(params)
        result["monte_carlo"] = {k: v for k, v in mc.items() if not str(k).endswith("paths")}
        result["mc_paths"] = mc
    return result


def run_path(path: str | Path, scenario: str = "base", monte_carlo: bool = True) -> dict[str, Any]:
    return run_config(load_config(path), scenario=scenario, monte_carlo=monte_carlo)


def run_scenarios(config: dict[str, Any], monte_carlo: bool = True) -> list[dict[str, Any]]:
    names = list((config.get("scenarios") or {"base": {}}).keys())
    return [run_config(config, scenario=name, monte_carlo=monte_carlo) for name in names]
