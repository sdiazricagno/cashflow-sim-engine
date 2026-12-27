from pathlib import Path

import pytest

from cashflow_sim.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


@pytest.fixture(scope="session")
def private_fund_config():
    return load_config(CONFIG_DIR / "private_fund.yaml")


@pytest.fixture(scope="session")
def lending_config():
    return load_config(CONFIG_DIR / "lending_portfolio.yaml")


@pytest.fixture(scope="session")
def saas_config():
    return load_config(CONFIG_DIR / "saas_treasury.yaml")
