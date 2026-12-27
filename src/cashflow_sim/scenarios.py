from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cashflow_sim.config import MonteCarloShock, ScenarioSpec, SimulationConfig
from cashflow_sim.data import build_drivers
from cashflow_sim.engine import SimulationResult, run_simulation

PERCENTILES = (5, 25, 50, 75, 95)


@dataclass
class ScenarioComparison:
    base: SimulationResult
    scenarios: dict[str, SimulationResult]
    diff: pd.DataFrame


@dataclass
class MonteCarloResult:
    paths: int
    cash_fan: pd.DataFrame
    nav_fan: pd.DataFrame
    ending_cash: np.ndarray
    min_cash: np.ndarray
    breach_probability: float
    min_cash_breach_probability: float
    covenant_breach_probability: float
    summary: dict[str, Any]


def apply_overrides(config: SimulationConfig, overrides: dict[str, float]) -> SimulationConfig:
    if not overrides:
        return config
    payload = config.model_dump()
    for dotted, value in overrides.items():
        cursor: Any = payload
        parts = dotted.split(".")
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                raise ValueError(f"unknown override path {dotted}")
            cursor = cursor[part]
        leaf = parts[-1]
        if leaf not in cursor:
            raise ValueError(f"unknown override path {dotted}")
        cursor[leaf] = value
    return SimulationConfig.model_validate(payload)


def apply_scenario_drivers(drivers: pd.DataFrame, spec: ScenarioSpec) -> pd.DataFrame:
    frame = drivers.copy()
    for name, scale in spec.driver_scale.items():
        if name not in frame.columns:
            raise ValueError(f"scenario scales unknown driver {name}")
        frame[name] = frame[name] * scale
    for name, delta in spec.driver_add.items():
        if name not in frame.columns:
            raise ValueError(f"scenario shifts unknown driver {name}")
        frame[name] = frame[name] + delta
    for shock in spec.period_shocks:
        if shock.driver not in frame.columns:
            raise ValueError(f"scenario shocks unknown driver {shock.driver}")
        mask = (frame["period"] >= shock.start) & (frame["period"] <= shock.end)
        frame.loc[mask, shock.driver] = frame.loc[mask, shock.driver] * shock.scale + shock.add
    return frame


def scale_decision_drivers(drivers: pd.DataFrame, names: list[str], decision: float) -> pd.DataFrame:
    frame = drivers.copy()
    for name in names:
        if name not in frame.columns:
            raise ValueError(f"optimizer scales unknown driver {name}")
        frame[name] = frame[name] * decision
    return frame


def run_scenario(
    config: SimulationConfig,
    scenario_name: str,
    drivers: pd.DataFrame | None = None,
    decision: float = 1.0,
) -> SimulationResult:
    if scenario_name not in config.scenarios:
        raise ValueError(f"unknown scenario {scenario_name}")
    spec = config.scenarios[scenario_name]
    stressed = apply_overrides(config, spec.overrides)
    base_drivers = drivers if drivers is not None else build_drivers(stressed)
    shocked = apply_scenario_drivers(base_drivers, spec)
    if stressed.optimizer.driver_scales and decision != 1.0:
        shocked = scale_decision_drivers(shocked, stressed.optimizer.driver_scales, decision)
    return run_simulation(stressed, drivers=shocked, scenario=scenario_name, decision=decision)


def compare_scenarios(
    config: SimulationConfig,
    scenario_names: list[str] | None = None,
    drivers: pd.DataFrame | None = None,
) -> ScenarioComparison:
    names = scenario_names or list(config.scenarios)
    if "base" not in names:
        names = ["base", *names]
    base_drivers = drivers if drivers is not None else build_drivers(config)
    results = {name: run_scenario(config, name, drivers=base_drivers) for name in names}
    base = results["base"]
    rows = []
    metric_keys = [
        "ending_cash",
        "min_cash",
        "ending_nav",
        "irr",
        "xirr",
        "moic",
        "runway_periods",
        "max_facility_utilization",
        "min_cash_breach_periods",
        "covenant_breach_periods",
    ]
    for name, result in results.items():
        row: dict[str, Any] = {"scenario": name, "label": config.scenarios[name].label or name}
        for key in metric_keys:
            row[key] = result.metrics[key]
            row[f"delta_{key}"] = result.metrics[key] - base.metrics[key]
        rows.append(row)
    return ScenarioComparison(base=base, scenarios=results, diff=pd.DataFrame(rows))


def _shock_multiplier(shock: MonteCarloShock, rng: np.random.Generator, n_periods: int) -> np.ndarray:
    if shock.distribution == "normal":
        draws = rng.normal(1.0, float(shock.sigma), n_periods)
    elif shock.distribution == "lognormal":
        sigma = float(shock.sigma)
        draws = rng.lognormal(-0.5 * sigma**2, sigma, n_periods)
    else:
        draws = rng.uniform(float(shock.low), float(shock.high), n_periods)
    if shock.clip_min is not None:
        draws = np.maximum(draws, shock.clip_min)
    if shock.clip_max is not None:
        draws = np.minimum(draws, shock.clip_max)
    return draws


def _fan_frame(paths: np.ndarray, dates: list[str]) -> pd.DataFrame:
    data = {"period_end": dates}
    for pct in PERCENTILES:
        data[f"p{pct}"] = np.percentile(paths, pct, axis=0)
    data["mean"] = paths.mean(axis=0)
    return pd.DataFrame(data)


def run_monte_carlo(
    config: SimulationConfig,
    drivers: pd.DataFrame | None = None,
    n_paths: int | None = None,
    seed: int | None = None,
    scenario: str = "base",
) -> MonteCarloResult:
    spec = config.scenarios[scenario]
    stressed = apply_overrides(config, spec.overrides)
    base_drivers = drivers if drivers is not None else build_drivers(stressed)
    shocked_base = apply_scenario_drivers(base_drivers, spec)
    paths = n_paths if n_paths is not None else config.monte_carlo.n_paths
    rng = np.random.default_rng(config.monte_carlo.seed if seed is None else seed)
    cash_paths = np.zeros((paths, config.n_periods))
    nav_paths = np.zeros((paths, config.n_periods))
    ending_cash = np.zeros(paths)
    min_cash = np.zeros(paths)
    any_breach = np.zeros(paths, dtype=bool)
    min_cash_breach = np.zeros(paths, dtype=bool)
    covenant_breach = np.zeros(paths, dtype=bool)

    for i in range(paths):
        frame = shocked_base.copy()
        for shock in config.monte_carlo.shocks:
            if shock.driver not in frame.columns:
                raise ValueError(f"monte carlo shocks unknown driver {shock.driver}")
            frame[shock.driver] = frame[shock.driver].to_numpy(dtype=float) * _shock_multiplier(
                shock, rng, config.n_periods
            )
        result = run_simulation(stressed, drivers=frame, scenario=scenario)
        cash_paths[i] = result.ledger["cash_end"].to_numpy(dtype=float)
        nav_paths[i] = result.ledger["nav_end"].to_numpy(dtype=float)
        ending_cash[i] = result.metrics["ending_cash"]
        min_cash[i] = result.metrics["min_cash"]
        min_cash_breach[i] = result.metrics["min_cash_breach_periods"] > 0
        covenant_breach[i] = result.metrics["covenant_breach_periods"] > 0
        any_breach[i] = bool(result.metrics["any_breach"])

    dates = [str(value) for value in shocked_base["period_end"].dt.date.astype(str).tolist()]
    cash_fan = _fan_frame(cash_paths, dates)
    nav_fan = _fan_frame(nav_paths, dates)
    summary = {
        "n_paths": paths,
        "ending_cash_p5": float(np.percentile(ending_cash, 5)),
        "ending_cash_p50": float(np.percentile(ending_cash, 50)),
        "ending_cash_p95": float(np.percentile(ending_cash, 95)),
        "min_cash_p5": float(np.percentile(min_cash, 5)),
        "breach_probability": float(any_breach.mean()),
        "min_cash_breach_probability": float(min_cash_breach.mean()),
        "covenant_breach_probability": float(covenant_breach.mean()),
    }
    return MonteCarloResult(
        paths=paths,
        cash_fan=cash_fan,
        nav_fan=nav_fan,
        ending_cash=ending_cash,
        min_cash=min_cash,
        breach_probability=float(any_breach.mean()),
        min_cash_breach_probability=float(min_cash_breach.mean()),
        covenant_breach_probability=float(covenant_breach.mean()),
        summary=summary,
    )


def clone_config(config: SimulationConfig) -> SimulationConfig:
    return SimulationConfig.model_validate(deepcopy(config.model_dump()))
