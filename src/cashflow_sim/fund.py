import numpy as np
import pandas as pd

from cashflow_sim.metrics import irr_annual, monthly_rate, npv


def simulate_fund(config: dict, growth_path: np.ndarray | None = None) -> tuple[pd.DataFrame, dict]:
    fund = config["fund"]
    commitment = float(fund["commitment"])
    life_years = int(fund["life_years"])
    n = life_years * 12
    invest_m = int(fund["investment_period_years"]) * 12
    call_rate = float(fund["call_rate"])
    growth = float(fund["growth_rate"])
    yld = float(fund["yield"])
    bow = float(fund["bow"])
    fee_rate = float(fund["management_fee"])
    call_m = 1.0 - (1.0 - call_rate) ** (1.0 / 12.0)
    fee_m = fee_rate / 12.0

    unfunded = commitment
    paid_in = 0.0
    distributed = 0.0
    nav = 0.0
    rows = []
    lp_cf = np.zeros(n + 1)

    for t in range(1, n + 1):
        g_annual = float(growth_path[t - 1]) if growth_path is not None else growth
        g_m = monthly_rate(g_annual)
        call = min(unfunded, unfunded * call_m) if t <= invest_m else 0.0
        if t == invest_m:
            call = unfunded
        fee = fee_m * commitment if paid_in + call > 0 or t <= invest_m else 0.0
        nav_gross = (nav + call) * (1.0 + g_m)
        age_years = t / 12.0
        rd_annual = max(yld, min(1.0, (age_years / life_years) ** bow))
        rd_m = 1.0 - (1.0 - rd_annual) ** (1.0 / 12.0)
        dist = rd_m * nav_gross
        if t == n:
            dist = nav_gross
        nav = max(nav_gross - dist, 0.0)
        unfunded -= call
        paid_in += call
        distributed += dist
        lp_cf[t] = -call - fee + dist
        rows.append(
            {
                "month": t,
                "call": call,
                "fee": fee,
                "distribution": dist,
                "nav": nav,
                "unfunded": unfunded,
                "paid_in": paid_in,
                "distributed": distributed,
                "lp_cashflow": lp_cf[t],
            }
        )

    frame = pd.DataFrame(rows)
    dpi = distributed / paid_in if paid_in else float("nan")
    rvpi = nav / paid_in if paid_in else float("nan")
    metrics = {
        "commitment": commitment,
        "paid_in": paid_in,
        "distributed": distributed,
        "ending_nav": nav,
        "dpi": dpi,
        "rvpi": rvpi,
        "tvpi": dpi + rvpi,
        "irr": irr_annual(lp_cf),
        "npv": npv(monthly_rate(float(config["discount_rate"])), lp_cf),
        "lp_cashflows": lp_cf,
    }
    return frame, metrics


def monte_carlo_fund(config: dict) -> dict:
    mc = config.get("monte_carlo") or {}
    n_paths = int(mc.get("n_paths", 0))
    if n_paths <= 0:
        return {}
    rng = np.random.default_rng(int(config["seed"]))
    n = int(config["fund"]["life_years"]) * 12
    base = float(config["fund"]["growth_rate"])
    vol = float(mc.get("growth_vol", 0.05))
    irrs = np.empty(n_paths)
    tvpis = np.empty(n_paths)
    for i in range(n_paths):
        shocks = rng.normal(0.0, vol, size=n)
        path = np.clip(base + shocks, -0.4, 0.5)
        _, metrics = simulate_fund(config, growth_path=path)
        irrs[i] = metrics["irr"]
        tvpis[i] = metrics["tvpi"]
    return {
        "n_paths": n_paths,
        "irr_p10": float(np.nanpercentile(irrs, 10)),
        "irr_p50": float(np.nanpercentile(irrs, 50)),
        "irr_p90": float(np.nanpercentile(irrs, 90)),
        "tvpi_p10": float(np.nanpercentile(tvpis, 10)),
        "tvpi_p50": float(np.nanpercentile(tvpis, 50)),
        "tvpi_p90": float(np.nanpercentile(tvpis, 90)),
        "irr_paths": irrs,
    }
