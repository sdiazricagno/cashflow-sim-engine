from cashflow_sim.config import SimulationConfig
from cashflow_sim.optimizer import constraints_satisfied, solve_capacity
from cashflow_sim.scenarios import run_scenario


def test_optimizer_respects_liquidity_and_utilization(private_fund_config: SimulationConfig) -> None:
    solved = solve_capacity(private_fund_config)
    ok, checks = constraints_satisfied(private_fund_config, solved.result)
    assert solved.feasible
    assert ok
    assert checks["min_cash_ok"]
    assert checks["utilization_ok"]
    assert private_fund_config.optimizer.low <= solved.decision <= private_fund_config.optimizer.high
    if solved.decision < private_fund_config.optimizer.high - 1e-6:
        bumped = run_scenario(
            private_fund_config,
            "base",
            decision=min(solved.decision + 0.05, private_fund_config.optimizer.high),
        )
        bumped_ok, _ = constraints_satisfied(private_fund_config, bumped)
        assert (not bumped_ok) or bumped.metrics["max_facility_utilization"] >= solved.result.metrics[
            "max_facility_utilization"
        ] - 1e-9


def test_saas_burn_solver_keeps_min_cash(saas_config: SimulationConfig) -> None:
    solved = solve_capacity(saas_config)
    assert solved.feasible
    assert solved.result.metrics["min_cash_breach_periods"] == 0
    assert (
        solved.result.metrics["max_facility_utilization"]
        <= saas_config.optimizer.max_facility_utilization + 1e-12
    )
