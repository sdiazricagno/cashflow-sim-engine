from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Frequency(StrEnum):
    monthly = "monthly"
    quarterly = "quarterly"
    annual = "annual"


class VentureType(StrEnum):
    private_fund = "private_fund"
    lending_portfolio = "lending_portfolio"
    saas_treasury = "saas_treasury"
    project_finance = "project_finance"
    custom = "custom"


PERIODS_PER_YEAR = {
    Frequency.monthly: 12,
    Frequency.quarterly: 4,
    Frequency.annual: 1,
}


class DriverSpec(StrictModel):
    kind: Literal["constant", "schedule", "linear", "growth", "normal", "lognormal"]
    value: float | None = None
    values: list[float] | None = None
    start: float | None = None
    end: float | None = None
    rate: float | None = None
    mean: float | None = None
    sigma: float | None = None
    clip_min: float | None = None
    clip_max: float | None = None

    @model_validator(mode="after")
    def check_kind_fields(self) -> DriverSpec:
        required = {
            "constant": ("value",),
            "schedule": ("values",),
            "linear": ("start", "end"),
            "growth": ("start", "rate"),
            "normal": ("mean", "sigma"),
            "lognormal": ("mean", "sigma"),
        }[self.kind]
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(f"{self.kind} driver missing {', '.join(missing)}")
        if self.kind == "schedule" and self.values is not None and len(self.values) == 0:
            raise ValueError("schedule driver values must be non-empty")
        if self.sigma is not None and self.sigma < 0:
            raise ValueError("sigma must be non-negative")
        return self


class ComputationSpec(StrictModel):
    name: str
    expr: str


class CashflowSpec(StrictModel):
    name: str
    amount: str
    postings: dict[str, float]

    @field_validator("postings")
    @classmethod
    def postings_not_empty(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("cashflow postings must not be empty")
        return value


class FeeSpec(StrictModel):
    name: str
    basis: str
    annual_rate: float = Field(ge=0)
    timing: Literal["beginning", "ending"] = "beginning"


class MarkSpec(StrictModel):
    name: str
    account: str
    rate: str


class RollforwardSpec(StrictModel):
    account: str
    expr: str


class FacilitySpec(StrictModel):
    enabled: bool = True
    limit: float = Field(ge=0)
    annual_rate: float = Field(ge=0)
    unused_fee: float = Field(default=0.0, ge=0)
    auto_draw: bool = True
    auto_repay: bool = True
    repay_buffer: float = Field(default=0.0, ge=0)


class CovenantSpec(StrictModel):
    name: str
    expr: str
    operator: Literal[">=", "<=", ">", "<"]
    threshold: float | str


class PeriodShock(StrictModel):
    driver: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    scale: float = 1.0
    add: float = 0.0

    @model_validator(mode="after")
    def check_window(self) -> PeriodShock:
        if self.end < self.start:
            raise ValueError("period shock end must be >= start")
        return self


class ScenarioSpec(StrictModel):
    label: str | None = None
    driver_scale: dict[str, float] = Field(default_factory=dict)
    driver_add: dict[str, float] = Field(default_factory=dict)
    period_shocks: list[PeriodShock] = Field(default_factory=list)
    overrides: dict[str, float] = Field(default_factory=dict)


class MonteCarloShock(StrictModel):
    driver: str
    distribution: Literal["normal", "lognormal", "uniform"] = "lognormal"
    sigma: float | None = Field(default=None, ge=0)
    low: float | None = None
    high: float | None = None
    clip_min: float | None = None
    clip_max: float | None = None

    @model_validator(mode="after")
    def check_distribution(self) -> MonteCarloShock:
        if self.distribution in {"normal", "lognormal"} and self.sigma is None:
            raise ValueError(f"{self.distribution} shock requires sigma")
        if self.distribution == "uniform" and (self.low is None or self.high is None):
            raise ValueError("uniform shock requires low and high")
        if self.low is not None and self.high is not None and self.high < self.low:
            raise ValueError("uniform shock high must be >= low")
        return self


class MonteCarloSpec(StrictModel):
    n_paths: int = Field(default=200, ge=1)
    seed: int = 42
    shocks: list[MonteCarloShock] = Field(default_factory=list)


class OptimizerSpec(StrictModel):
    variable: str = "decision"
    objective: Literal["maximize", "minimize"] = "maximize"
    low: float = 0.0
    high: float = 2.0
    driver_scales: list[str] = Field(default_factory=list)
    max_facility_utilization: float | None = Field(default=None, ge=0, le=1)
    require_min_cash: bool = True
    min_runway_periods: float | None = Field(default=None, ge=0)
    tol: float = Field(default=1e-4, gt=0)
    max_iter: int = Field(default=40, ge=1)

    @model_validator(mode="after")
    def check_bounds(self) -> OptimizerSpec:
        if self.high < self.low:
            raise ValueError("optimizer high must be >= low")
        return self


class MetricsSpec(StrictModel):
    lp_contributions: list[str] = Field(default_factory=list)
    lp_distributions: list[str] = Field(default_factory=list)
    terminal_account: str = "nav"


class BalanceSheetSpec(StrictModel):
    gav_accounts: list[str]
    liability_accounts: list[str] = Field(default_factory=lambda: ["facility_drawn"])

    @field_validator("gav_accounts")
    @classmethod
    def gav_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("gav_accounts must not be empty")
        return value


class DataSpec(StrictModel):
    path: str | None = None
    date_column: str = "period_end"


class SimulationConfig(StrictModel):
    venture_name: str
    venture_type: VentureType
    currency: str = "USD"
    frequency: Frequency
    start_date: date
    n_periods: int = Field(ge=1)
    seed: int = 42
    opening: dict[str, float]
    drivers: dict[str, DriverSpec]
    computations: list[ComputationSpec] = Field(default_factory=list)
    marks: list[MarkSpec] = Field(default_factory=list)
    cashflows: list[CashflowSpec]
    fees: list[FeeSpec] = Field(default_factory=list)
    rollforwards: list[RollforwardSpec] = Field(default_factory=list)
    facility: FacilitySpec
    min_cash: float = Field(ge=0)
    covenants: list[CovenantSpec] = Field(default_factory=list)
    balance_sheet: BalanceSheetSpec
    metrics: MetricsSpec = Field(default_factory=MetricsSpec)
    scenarios: dict[str, ScenarioSpec]
    monte_carlo: MonteCarloSpec = Field(default_factory=MonteCarloSpec)
    optimizer: OptimizerSpec
    data: DataSpec = Field(default_factory=DataSpec)

    @model_validator(mode="after")
    def check_consistency(self) -> SimulationConfig:
        if "cash" not in self.opening:
            raise ValueError("opening.cash is required")
        if "base" not in self.scenarios:
            raise ValueError("scenarios must include a base case")
        for account in self.balance_sheet.gav_accounts:
            if account not in self.opening:
                raise ValueError(f"opening.{account} is required by balance_sheet.gav_accounts")
        for account in self.balance_sheet.liability_accounts:
            if account not in self.opening:
                raise ValueError(f"opening.{account} is required by balance_sheet.liability_accounts")
        names = [item.name for item in self.cashflows]
        if len(names) != len(set(names)):
            raise ValueError("cashflow names must be unique")
        for driver_name, spec in self.drivers.items():
            if spec.kind == "schedule" and spec.values is not None and len(spec.values) != self.n_periods:
                raise ValueError(
                    f"driver {driver_name} schedule length {len(spec.values)} != n_periods {self.n_periods}"
                )
        reserved = {"cash", "nav", "gav", "equity"}
        driver_overlap = reserved.intersection(self.drivers)
        if driver_overlap:
            raise ValueError(f"driver names cannot overlap reserved accounts: {sorted(driver_overlap)}")
        return self

    @property
    def periods_per_year(self) -> int:
        return PERIODS_PER_YEAR[self.frequency]

    @property
    def year_fraction(self) -> float:
        return 1.0 / self.periods_per_year


def load_config(path: str | Path) -> SimulationConfig:
    config_path = Path(path)
    raw: Any = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config {config_path} must be a YAML mapping")
    return SimulationConfig.model_validate(raw)


def dump_config(config: SimulationConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")
