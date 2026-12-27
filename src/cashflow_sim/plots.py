from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_result(result: dict, output_dir: Path) -> list[Path]:
    kind = result["kind"]
    frame = result["cashflows"]
    written: list[Path] = []
    if kind == "fund_pacing":
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(frame["month"], frame["nav"] / 1e6, label="NAV")
        ax.plot(frame["month"], frame["distributed"] / 1e6, label="Cumulative distributions")
        ax.plot(frame["month"], frame["paid_in"] / 1e6, label="Paid-in")
        ax.set_xlabel("Month")
        ax.set_ylabel("USD million")
        ax.set_title(f"{result['name']}: fund pacing ({result['scenario']})")
        ax.legend()
        path = output_dir / "fund_pacing.png"
        _save(fig, path)
        written.append(path)
    elif kind == "lending_portfolio":
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(frame["month"], frame["end_balance"] / 1e6, label="Ending balance")
        ax.plot(frame["month"], frame["cumulative_loss"] / 1e6, label="Cumulative loss")
        ax.set_xlabel("Month")
        ax.set_ylabel("USD million")
        ax.set_title(f"{result['name']}: lending cash flows ({result['scenario']})")
        ax.legend()
        path = output_dir / "lending_portfolio.png"
        _save(fig, path)
        written.append(path)
    elif kind == "project_finance":
        ops = frame[frame["phase"] == "operations"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(ops["month"], ops["dscr"], label="DSCR")
        ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Month")
        ax.set_ylabel("DSCR")
        ax.set_title(f"{result['name']}: debt service cover ({result['scenario']})")
        path = output_dir / "project_finance.png"
        _save(fig, path)
        written.append(path)
    elif kind == "treasury":
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(frame["week"], frame["ending_cash"] / 1e6, marker="o", label="Ending cash")
        ax.axhline(frame["min_cash"].iloc[0] / 1e6, color="black", linestyle="--", label="Minimum cash")
        ax.set_xlabel("Week")
        ax.set_ylabel("USD million")
        ax.set_title(f"{result['name']}: 13-week cash ({result['scenario']})")
        ax.legend()
        path = output_dir / "treasury.png"
        _save(fig, path)
        written.append(path)
    paths = result.get("mc_paths") or {}
    series = paths.get("irr_paths")
    if series is None:
        series = paths.get("loss_paths")
    if series is not None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(np.asarray(series, dtype=float), bins=30, color="#345995")
        ax.set_title(f"{result['name']}: Monte Carlo distribution")
        ax.set_ylabel("Paths")
        path = output_dir / f"{kind}_monte_carlo.png"
        _save(fig, path)
        written.append(path)
    return written
