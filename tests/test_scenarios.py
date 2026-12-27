import numpy as np

from cashflow_sim.config import SimulationConfig
from cashflow_sim.scenarios import compare_scenarios, run_monte_carlo


def test_monte_carlo_quantiles_are_ordered(saas_config: SimulationConfig) -> None:
    result = run_monte_carlo(saas_config, n_paths=40, seed=11)
    fan = result.cash_fan
    assert (fan["p5"] <= fan["p25"] + 1e-9).all()
    assert (fan["p25"] <= fan["p50"] + 1e-9).all()
    assert (fan["p50"] <= fan["p75"] + 1e-9).all()
    assert (fan["p75"] <= fan["p95"] + 1e-9).all()
    assert 0.0 <= result.breach_probability <= 1.0
    assert (
        result.summary["ending_cash_p5"]
        <= result.summary["ending_cash_p50"]
        <= result.summary["ending_cash_p95"]
    )


def test_monte_carlo_seed_is_deterministic(lending_config: SimulationConfig) -> None:
    left = run_monte_carlo(lending_config, n_paths=24, seed=123)
    right = run_monte_carlo(lending_config, n_paths=24, seed=123)
    np.testing.assert_allclose(left.ending_cash, right.ending_cash)
    np.testing.assert_allclose(left.cash_fan["p50"], right.cash_fan["p50"])


def test_compare_scenarios_includes_base_deltas(private_fund_config: SimulationConfig) -> None:
    comparison = compare_scenarios(private_fund_config, ["base", "slow_realizations", "rate_shock"])
    assert set(comparison.diff["scenario"]) == {"base", "slow_realizations", "rate_shock"}
    base_row = comparison.diff.loc[comparison.diff["scenario"] == "base"].iloc[0]
    assert base_row["delta_ending_cash"] == 0
    slow = comparison.diff.loc[comparison.diff["scenario"] == "slow_realizations"].iloc[0]
    assert slow["delta_ending_nav"] != 0
