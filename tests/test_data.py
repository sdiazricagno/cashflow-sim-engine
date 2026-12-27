from pathlib import Path

import pandas as pd

from cashflow_sim.config import SimulationConfig
from cashflow_sim.data import build_drivers, load_driver_table, write_driver_table


def test_csv_and_parquet_roundtrip(tmp_path: Path, saas_config: SimulationConfig) -> None:
    drivers = build_drivers(saas_config)
    csv_path = write_driver_table(drivers, tmp_path / "drivers.csv")
    pq_path = write_driver_table(drivers, tmp_path / "drivers.parquet")
    csv_loaded = load_driver_table(csv_path)
    pq_loaded = load_driver_table(pq_path)
    pd.testing.assert_series_equal(
        csv_loaded["growth_rate"], drivers["growth_rate"], check_names=False, check_dtype=False
    )
    pd.testing.assert_series_equal(
        pq_loaded["fixed_opex"], drivers["fixed_opex"], check_names=False, check_dtype=False
    )
    overlaid = build_drivers(saas_config, table_path=csv_path)
    pd.testing.assert_series_equal(overlaid["churn_rate"], drivers["churn_rate"], check_names=False)
