import numpy as np
import pandas as pd

from cashflow_sim.metrics import irr_annual, monthly_rate, npv


def simulate_project(config: dict, revenue_shock: float = 0.0) -> tuple[pd.DataFrame, dict]:
    spec = config["project"]
    c_m = int(spec["construction_months"])
    o_m = int(spec["operations_months"])
    capex = float(spec["capex"])
    debt_share = float(spec["debt_share"])
    debt_rate_m = float(spec["debt_rate"]) / 12.0
    tenor = int(spec["debt_tenor_months"])
    rev_m = float(spec["annual_revenue"]) * (1.0 + revenue_shock) / 12.0
    opex_m = float(spec["annual_opex"]) / 12.0
    tax_rate = float(spec["tax_rate"])
    dep_m = capex / (float(spec["depreciation_years"]) * 12.0)
    target_dscr = float(spec["target_dscr"])

    debt = capex * debt_share
    equity = capex - debt
    monthly_debt_draw = debt / c_m
    monthly_equity_draw = equity / c_m

    rows = []
    equity_cf = np.zeros(c_m + o_m + 1)
    outstanding = 0.0
    dscrs = []

    for t in range(1, c_m + 1):
        outstanding += monthly_debt_draw
        equity_cf[t] = -monthly_equity_draw
        rows.append(
            {
                "month": t,
                "phase": "construction",
                "revenue": 0.0,
                "opex": 0.0,
                "cfads": 0.0,
                "debt_draw": monthly_debt_draw,
                "interest": 0.0,
                "principal": 0.0,
                "debt_service": 0.0,
                "dscr": np.nan,
                "equity_cashflow": equity_cf[t],
                "debt_balance": outstanding,
            }
        )

    remaining_tenor = tenor
    for k in range(1, o_m + 1):
        t = c_m + k
        revenue = rev_m
        ebitda = revenue - opex_m
        interest = outstanding * debt_rate_m
        taxable = max(ebitda - interest - dep_m, 0.0)
        tax = taxable * tax_rate
        cfads = ebitda - tax
        if outstanding <= 1e-6 or remaining_tenor <= 0:
            principal = 0.0
            debt_service = 0.0
            dscr = np.nan
        else:
            max_service = cfads / target_dscr if target_dscr > 0 else cfads
            annuity = outstanding * debt_rate_m / (1.0 - (1.0 + debt_rate_m) ** (-remaining_tenor))
            debt_service = min(outstanding + interest, max(interest, min(annuity, max_service)))
            principal = min(outstanding, max(debt_service - interest, 0.0))
            debt_service = interest + principal
            dscr = cfads / debt_service if debt_service else np.nan
            remaining_tenor -= 1
        outstanding = max(outstanding - principal, 0.0)
        equity_cf[t] = cfads - debt_service
        if np.isfinite(dscr):
            dscrs.append(dscr)
        rows.append(
            {
                "month": t,
                "phase": "operations",
                "revenue": revenue,
                "opex": opex_m,
                "cfads": cfads,
                "debt_draw": 0.0,
                "interest": interest,
                "principal": principal,
                "debt_service": debt_service,
                "dscr": dscr,
                "equity_cashflow": equity_cf[t],
                "debt_balance": outstanding,
            }
        )

    frame = pd.DataFrame(rows)
    metrics = {
        "capex": capex,
        "debt": debt,
        "equity": equity,
        "min_dscr": float(np.min(dscrs)) if dscrs else float("nan"),
        "avg_dscr": float(np.mean(dscrs)) if dscrs else float("nan"),
        "ending_debt": outstanding,
        "equity_irr": irr_annual(equity_cf),
        "equity_npv": npv(monthly_rate(float(config["discount_rate"])), equity_cf),
        "equity_cashflows": equity_cf,
        "sources_uses_gap": (debt + equity) - capex,
    }
    return frame, metrics


def monte_carlo_project(config: dict) -> dict:
    mc = config.get("monte_carlo") or {}
    n_paths = int(mc.get("n_paths", 0))
    if n_paths <= 0:
        return {}
    rng = np.random.default_rng(int(config["seed"]))
    vol = float(mc.get("revenue_vol", 0.08))
    irrs = np.empty(n_paths)
    dscrs = np.empty(n_paths)
    for i in range(n_paths):
        shock = float(rng.normal(0.0, vol))
        _, metrics = simulate_project(config, revenue_shock=shock)
        irrs[i] = metrics["equity_irr"]
        dscrs[i] = metrics["min_dscr"]
    return {
        "n_paths": n_paths,
        "equity_irr_p10": float(np.nanpercentile(irrs, 10)),
        "equity_irr_p50": float(np.nanpercentile(irrs, 50)),
        "equity_irr_p90": float(np.nanpercentile(irrs, 90)),
        "min_dscr_p10": float(np.nanpercentile(dscrs, 10)),
        "min_dscr_p50": float(np.nanpercentile(dscrs, 50)),
        "irr_paths": irrs,
    }
