from pathlib import Path

import pytest
from pydantic import ValidationError

from cashflow_sim.config import SimulationConfig, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "name",
    ["private_fund.yaml", "lending_portfolio.yaml", "saas_treasury.yaml"],
)
def test_preset_configs_validate(name: str) -> None:
    config = load_config(CONFIG_DIR / name)
    assert config.n_periods > 0
    assert "base" in config.scenarios
    assert config.opening["cash"] >= 0


def test_unknown_field_rejected(private_fund_config: SimulationConfig) -> None:
    payload = private_fund_config.model_dump()
    payload["not_a_real_field"] = 1
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(payload)


def test_schedule_length_must_match_horizon(private_fund_config: SimulationConfig) -> None:
    payload = private_fund_config.model_dump()
    payload["drivers"]["call_rate"]["values"] = [0.1, 0.2]
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(payload)


def test_missing_base_scenario_rejected(private_fund_config: SimulationConfig) -> None:
    payload = private_fund_config.model_dump()
    payload["scenarios"].pop("base")
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(payload)


def test_missing_cash_rejected(private_fund_config: SimulationConfig) -> None:
    payload = private_fund_config.model_dump()
    payload["opening"].pop("cash")
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(payload)
