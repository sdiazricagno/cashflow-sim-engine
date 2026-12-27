import numpy as np
import pandas as pd
import pytest

from cashflow_sim.config import SimulationConfig
from cashflow_sim.data import build_drivers, generate_drivers
from cashflow_sim.engine import irr, run_simulation, xirr
from cashflow_sim.scenarios import run_scenario


def test_cash_conservation_identity(private_fund_config: SimulationConfig) -> None:
    result = run_simulation(private_fund_config)
    assert result.metrics["cash_identity_max_gap"] < 1e-6
    ledger = result.ledger
    reconstructed = (
        ledger["cash_begin"]
        + ledger["inflows"]
        - ledger["outflows"]
        - ledger["fees"]
        - ledger["facility_interest"]
        - ledger["unused_fee"]
        + ledger["facility_draw"]
        - ledger["facility_repay"]
    )
    np.testing.assert_allclose(reconstructed, ledger["cash_end"], atol=1e-6)


def test_nav_identity_holds_for_all_presets(
    private_fund_config: SimulationConfig,
    lending_config: SimulationConfig,
    saas_config: SimulationConfig,
) -> None:
    for config in (private_fund_config, lending_config, saas_config):
        result = run_simulation(config)
        assert float(result.ledger["nav_residual"].abs().max()) < 1e-6
        gav = result.ledger["gav"]
        drawn = result.ledger["facility_drawn_end"]
        np.testing.assert_allclose(result.ledger["nav_end"], gav - drawn, atol=1e-6)


def test_facility_interest_matches_rate_and_daycount(private_fund_config: SimulationConfig) -> None:
    result = run_simulation(private_fund_config)
    first = result.ledger.iloc[0]
    expected = (
        first["facility_drawn_begin"]
        * private_fund_config.facility.annual_rate
        * private_fund_config.year_fraction
    )
    assert first["facility_interest"] == pytest.approx(expected)


def test_auto_draw_and_repay_respect_limit_and_min_cash() -> None:
    config = SimulationConfig.model_validate(
        {
            "venture_name": "Facility unit book",
            "venture_type": "custom",
            "frequency": "quarterly",
            "start_date": "2026-03-31",
            "n_periods": 3,
            "seed": 1,
            "opening": {"cash": 4_000_000, "investments": 0, "facility_drawn": 0},
            "balance_sheet": {
                "gav_accounts": ["cash", "investments"],
                "liability_accounts": ["facility_drawn"],
            },
            "min_cash": 5_000_000,
            "facility": {
                "enabled": True,
                "limit": 10_000_000,
                "annual_rate": 0.08,
                "unused_fee": 0.0,
                "auto_draw": True,
                "auto_repay": True,
                "repay_buffer": 0.0,
            },
            "drivers": {
                "spend": {"kind": "schedule", "values": [2_000_000, 0, 0]},
                "inflow": {"kind": "schedule", "values": [0, 0, 9_000_000]},
            },
            "cashflows": [
                {"name": "spend", "amount": "spend", "postings": {"cash": -1.0}},
                {"name": "inflow", "amount": "inflow", "postings": {"cash": 1.0}},
            ],
            "scenarios": {"base": {"label": "base"}},
            "optimizer": {"low": 0.0, "high": 1.0},
        }
    )
    result = run_simulation(config)
    first = result.ledger.iloc[0]
    # Opening cash 4m, spend 2m, cash would be 2m; draw 3m to restore 5m min cash.
    assert first["facility_draw"] == pytest.approx(3_000_000)
    assert first["cash_end"] == pytest.approx(5_000_000)
    last = result.ledger.iloc[-1]
    assert last["facility_repay"] > 0
    assert last["cash_end"] >= 5_000_000 - 1e-6
    assert last["facility_drawn_end"] >= -1e-9
    assert result.ledger["facility_drawn_end"].max() <= config.facility.limit + 1e-6


def test_draw_stops_at_facility_limit() -> None:
    config = SimulationConfig.model_validate(
        {
            "venture_name": "Capped facility",
            "venture_type": "custom",
            "frequency": "monthly",
            "start_date": "2026-01-31",
            "n_periods": 1,
            "opening": {"cash": 1_000_000, "facility_drawn": 9_500_000},
            "balance_sheet": {"gav_accounts": ["cash"], "liability_accounts": ["facility_drawn"]},
            "min_cash": 3_000_000,
            "facility": {
                "enabled": True,
                "limit": 10_000_000,
                "annual_rate": 0.1,
                "auto_draw": True,
                "auto_repay": False,
            },
            "drivers": {"spend": {"kind": "constant", "value": 500_000}},
            "cashflows": [{"name": "spend", "amount": "spend", "postings": {"cash": -1.0}}],
            "scenarios": {"base": {}},
            "optimizer": {"low": 0.0, "high": 1.0},
        }
    )
    result = run_simulation(config)
    row = result.ledger.iloc[0]
    assert row["facility_draw"] == pytest.approx(500_000)
    assert row["facility_drawn_end"] == pytest.approx(10_000_000)
    assert row["cash_end"] < config.min_cash
    assert bool(row["min_cash_breach"])


def test_seed_reproducibility(lending_config: SimulationConfig) -> None:
    left = generate_drivers(lending_config, seed=99)
    right = generate_drivers(lending_config, seed=99)
    other = generate_drivers(lending_config, seed=100)
    pd.testing.assert_frame_equal(left, right)
    pd.testing.assert_frame_equal(left.drop(columns=["period_end"]), other.drop(columns=["period_end"]))
    run_a = run_simulation(lending_config, drivers=build_drivers(lending_config, seed=99))
    run_b = run_simulation(lending_config, drivers=build_drivers(lending_config, seed=99))
    pd.testing.assert_series_equal(run_a.ledger["cash_end"], run_b.ledger["cash_end"])


def test_irr_and_xirr_recover_known_rate() -> None:
    cashflows = [-100.0, 60.0, 60.0]
    periodic = irr(cashflows, periods_per_year=1)
    assert periodic == pytest.approx(0.130662, rel=1e-4)
    from datetime import date

    annual = xirr([-100.0, 110.0], [date(2026, 1, 1), date(2027, 1, 1)])
    assert annual == pytest.approx(0.10, abs=2e-3)


def test_saas_collections_follow_lagged_revenue(saas_config: SimulationConfig) -> None:
    result = run_simulation(saas_config)
    recognized = result.ledger["calc_recognized_revenue"].to_numpy()
    collections = result.ledger["calc_collections"].to_numpy()
    assert collections[0] == pytest.approx(saas_config.opening["recognized_revenue"])
    np.testing.assert_allclose(collections[1:], recognized[:-1])
    assert result.ledger["acct_receivables"].iloc[-1] == pytest.approx(recognized[-1])


def test_stress_scenario_changes_path(private_fund_config: SimulationConfig) -> None:
    base = run_scenario(private_fund_config, "base")
    slow = run_scenario(private_fund_config, "slow_realizations")
    assert slow.metrics["ending_nav"] != pytest.approx(base.metrics["ending_nav"])
