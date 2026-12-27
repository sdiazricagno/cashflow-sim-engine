from pathlib import Path
from typing import Any

import yaml

KINDS = {"fund_pacing", "lending_portfolio", "project_finance", "treasury"}


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    kind = data.get("kind")
    if kind not in KINDS:
        raise ValueError(f"{path}: kind must be one of {sorted(KINDS)}")
    data.setdefault("name", path.stem)
    data.setdefault("seed", 42)
    data.setdefault("discount_rate", 0.08)
    data.setdefault("scenarios", {"base": {}})
    data.setdefault("monte_carlo", {})
    return data


def scenario_params(config: dict[str, Any], scenario: str) -> dict[str, Any]:
    scenarios = config.get("scenarios") or {"base": {}}
    if scenario not in scenarios:
        raise KeyError(f"unknown scenario {scenario!r}; have {sorted(scenarios)}")
    overlay = dict(scenarios[scenario] or {})
    merged = dict(config)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            nested = dict(merged[key])
            nested.update(value)
            merged[key] = nested
        else:
            merged[key] = value
    merged["scenario"] = scenario
    return merged
