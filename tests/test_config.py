from pathlib import Path

import pytest

from cashflow_sim.config import load_config, scenario_params

ROOT = Path(__file__).resolve().parents[1]


def test_unknown_kind_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("kind: not_a_model\n", encoding="utf-8")
    with pytest.raises(ValueError, match="kind"):
        load_config(path)


def test_scenario_overlay_merges_nested_keys():
    config = load_config(ROOT / "configs/fund_pacing.yaml")
    down = scenario_params(config, "downside")
    assert down["fund"]["growth_rate"] == 0.06
    assert down["fund"]["commitment"] == config["fund"]["commitment"]
    with pytest.raises(KeyError):
        scenario_params(config, "missing")
