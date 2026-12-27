from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cashflow_sim.config import DriverSpec, Frequency, SimulationConfig


def period_end_dates(config: SimulationConfig) -> pd.DatetimeIndex:
    freq = {
        Frequency.monthly: "ME",
        Frequency.quarterly: "QE",
        Frequency.annual: "YE",
    }[config.frequency]
    start = pd.Timestamp(config.start_date)
    return pd.date_range(start=start, periods=config.n_periods, freq=freq)


def _clip(values: np.ndarray, spec: DriverSpec) -> np.ndarray:
    out = values
    if spec.clip_min is not None:
        out = np.maximum(out, spec.clip_min)
    if spec.clip_max is not None:
        out = np.minimum(out, spec.clip_max)
    return out


def generate_driver(spec: DriverSpec, n_periods: int, rng: np.random.Generator) -> np.ndarray:
    if spec.kind == "constant":
        values = np.full(n_periods, float(spec.value), dtype=float)
    elif spec.kind == "schedule":
        values = np.asarray(spec.values, dtype=float)
    elif spec.kind == "linear":
        values = np.linspace(float(spec.start), float(spec.end), n_periods)
    elif spec.kind == "growth":
        steps = np.arange(n_periods, dtype=float)
        values = float(spec.start) * np.power(1.0 + float(spec.rate), steps)
    elif spec.kind == "normal":
        values = rng.normal(float(spec.mean), float(spec.sigma), n_periods)
    elif spec.kind == "lognormal":
        mean = float(spec.mean)
        sigma = float(spec.sigma)
        # Convert a target arithmetic mean into log-space parameters.
        variance = np.log(1.0 + (sigma / mean) ** 2) if mean != 0 else sigma**2
        mu = np.log(max(mean, 1e-12)) - 0.5 * variance
        values = rng.lognormal(mu, np.sqrt(max(variance, 0.0)), n_periods)
    else:
        raise ValueError(f"unsupported driver kind {spec.kind}")
    return _clip(np.asarray(values, dtype=float), spec)


def generate_drivers(config: SimulationConfig, seed: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed if seed is None else seed)
    dates = period_end_dates(config)
    frame = pd.DataFrame({"period": np.arange(config.n_periods), "period_end": dates})
    for name, spec in config.drivers.items():
        frame[name] = generate_driver(spec, config.n_periods, rng)
    return frame


def load_driver_table(path: str | Path) -> pd.DataFrame:
    table_path = Path(path)
    suffix = table_path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(table_path)
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(table_path)
    else:
        raise ValueError(f"unsupported driver table format: {table_path.suffix}")
    if "period_end" in frame.columns:
        frame["period_end"] = pd.to_datetime(frame["period_end"])
    return frame


def apply_driver_table(base: pd.DataFrame, overlay: pd.DataFrame, n_periods: int) -> pd.DataFrame:
    if len(overlay) != n_periods:
        raise ValueError(f"driver table has {len(overlay)} rows, expected {n_periods}")
    merged = base.copy()
    for column in overlay.columns:
        if column in {"period", "period_end"}:
            continue
        merged[column] = overlay[column].to_numpy(dtype=float)
    return merged


def build_drivers(
    config: SimulationConfig,
    seed: int | None = None,
    table_path: str | Path | None = None,
) -> pd.DataFrame:
    frame = generate_drivers(config, seed=seed)
    path = table_path if table_path is not None else config.data.path
    if path:
        overlay = load_driver_table(path)
        frame = apply_driver_table(frame, overlay, config.n_periods)
    return frame


def write_driver_table(frame: pd.DataFrame, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".csv":
        frame.to_csv(out, index=False)
    elif suffix in {".parquet", ".pq"}:
        frame.to_parquet(out, index=False)
    else:
        raise ValueError(f"unsupported driver table format: {out.suffix}")
    return out
