from pathlib import Path

import numpy as np

from cashflow_sim.config import load_config
from cashflow_sim.engine import run_config
from cashflow_sim.fund import simulate_fund
from cashflow_sim.lending import simulate_lending
from cashflow_sim.project import simulate_project
from cashflow_sim.treasury import simulate_treasury

ROOT = Path(__file__).resolve().parents[1]


def test_fund_respects_commitment_and_tvpi_identity():
    config = load_config(ROOT / "configs/fund_pacing.yaml")
    frame, metrics = simulate_fund(config)
    assert metrics["paid_in"] <= metrics["commitment"] + 1e-6
    assert abs(metrics["tvpi"] - (metrics["dpi"] + metrics["rvpi"])) < 1e-9
    assert frame["unfunded"].iloc[-1] == 0.0
    assert (frame["nav"] >= -1e-8).all()
    assert np.isfinite(metrics["irr"])


def test_lending_balance_runs_off_and_loss_is_positive():
    config = load_config(ROOT / "configs/lending_portfolio.yaml")
    frame, metrics = simulate_lending(config)
    assert metrics["ending_balance"] < 1.0
    assert metrics["cumulative_loss"] > 0
    assert 0 < metrics["loss_rate"] < 0.2
    assert frame["end_balance"].iloc[35] < frame["begin_balance"].iloc[0]


def test_project_sources_equal_uses_and_dscr_positive():
    config = load_config(ROOT / "configs/project_finance.yaml")
    _, metrics = simulate_project(config)
    assert abs(metrics["sources_uses_gap"]) < 1e-6
    assert metrics["min_dscr"] > 1.0
    assert np.isfinite(metrics["equity_irr"])


def test_treasury_cash_rollforward():
    config = load_config(ROOT / "configs/treasury.yaml")
    frame, metrics = simulate_treasury(config)
    cash = metrics["opening_cash"]
    for row in frame.itertuples(index=False):
        cash = cash + row.receipts - row.outflows
        assert abs(cash - row.ending_cash) < 1e-8
    downside = load_config(ROOT / "configs/treasury.yaml")
    result = run_config(downside, scenario="downside", monte_carlo=False)
    assert result["metrics"]["minimum_cash"] < metrics["minimum_cash"]


def test_downside_fund_irr_below_base():
    config = load_config(ROOT / "configs/fund_pacing.yaml")
    base = run_config(config, "base", monte_carlo=False)
    down = run_config(config, "downside", monte_carlo=False)
    assert down["metrics"]["irr"] < base["metrics"]["irr"]
