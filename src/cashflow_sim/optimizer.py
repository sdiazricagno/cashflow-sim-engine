from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from cashflow_sim.config import SimulationConfig
from cashflow_sim.data import build_drivers
from cashflow_sim.engine import SimulationResult
from cashflow_sim.scenarios import run_scenario


@dataclass
class OptimizerResult:
    decision: float
    feasible: bool
    iterations: int
    result: SimulationResult
    diagnostics: dict[str, Any]


def constraints_satisfied(config: SimulationConfig, result: SimulationResult) -> tuple[bool, dict[str, Any]]:
    spec = config.optimizer
    checks = {
        "min_cash_ok": (not spec.require_min_cash) or result.metrics["min_cash_breach_periods"] == 0,
        "utilization_ok": spec.max_facility_utilization is None
        or result.metrics["max_facility_utilization"] <= spec.max_facility_utilization + 1e-12,
        "runway_ok": spec.min_runway_periods is None
        or result.metrics["runway_periods"] >= spec.min_runway_periods,
        "covenant_ok": result.metrics["covenant_breach_periods"] == 0,
    }
    return all(checks.values()), checks


def solve_capacity(
    config: SimulationConfig,
    drivers: pd.DataFrame | None = None,
    scenario: str = "base",
) -> OptimizerResult:
    spec = config.optimizer
    base_drivers = drivers if drivers is not None else build_drivers(config)

    def evaluate(decision: float) -> SimulationResult:
        return run_scenario(config, scenario, drivers=base_drivers, decision=decision)

    low, high = spec.low, spec.high
    maximize = spec.objective == "maximize"
    # Feasible region is assumed to be a half-line: larger deployment/burn tightens liquidity.
    aggressive, conservative = (high, low) if maximize else (low, high)
    aggressive_result = evaluate(aggressive)
    aggressive_ok, aggressive_checks = constraints_satisfied(config, aggressive_result)
    if aggressive_ok:
        return OptimizerResult(
            decision=aggressive,
            feasible=True,
            iterations=1,
            result=aggressive_result,
            diagnostics={"checks": aggressive_checks, "bound": "aggressive"},
        )

    conservative_result = evaluate(conservative)
    conservative_ok, conservative_checks = constraints_satisfied(config, conservative_result)
    if not conservative_ok:
        return OptimizerResult(
            decision=conservative,
            feasible=False,
            iterations=2,
            result=conservative_result,
            diagnostics={"checks": conservative_checks, "bound": "conservative"},
        )

    best_decision = conservative
    best_result = conservative_result
    iterations = 2
    left, right = (conservative, aggressive) if maximize else (aggressive, conservative)
    for _ in range(spec.max_iter):
        iterations += 1
        mid = 0.5 * (left + right)
        trial = evaluate(mid)
        ok, _ = constraints_satisfied(config, trial)
        if ok:
            best_decision = mid
            best_result = trial
            if maximize:
                left = mid
            else:
                right = mid
        elif maximize:
            right = mid
        else:
            left = mid
        if abs(right - left) <= spec.tol:
            break

    _, checks = constraints_satisfied(config, best_result)
    return OptimizerResult(
        decision=best_decision,
        feasible=True,
        iterations=iterations,
        result=best_result,
        diagnostics={"checks": checks, "bound": "interior"},
    )
