import numpy as np
import pandas as pd

from cashflow_sim.metrics import irr_annual, monthly_rate, npv, wal_years


def _annuity_payment(balance: float, monthly_wac: float, remaining: int) -> float:
    if remaining <= 0 or balance <= 0:
        return 0.0
    if monthly_wac == 0:
        return balance / remaining
    return balance * monthly_wac / (1.0 - (1.0 + monthly_wac) ** (-remaining))


def simulate_lending(config: dict, cdr: float | None = None) -> tuple[pd.DataFrame, dict]:
    spec = config["lending"]
    balance = float(spec["total_balance"])
    term = int(spec["term_months"])
    wac_m = float(spec["wac"]) / 12.0
    cpr = float(spec["cpr"])
    cdr = float(spec["cdr"] if cdr is None else cdr)
    recovery = float(spec["recovery"])
    lag = int(spec["recovery_lag_months"])
    smm = 1.0 - (1.0 - cpr) ** (1.0 / 12.0)
    mdr = 1.0 - (1.0 - max(cdr, 0.0)) ** (1.0 / 12.0)

    pending_recovery = np.zeros(term + lag + 1)
    rows = []
    investor_cf = np.zeros(term + lag + 1)
    investor_cf[0] = -balance
    principal_paid = np.zeros(term + lag)
    cum_loss = 0.0
    cum_default = 0.0

    for t in range(1, term + 1):
        if balance <= 1e-8:
            recovery_cf = pending_recovery[t]
            investor_cf[t] += recovery_cf
            rows.append(_row(t, 0, 0, 0, 0, 0, recovery_cf, 0, cum_loss, investor_cf[t]))
            continue
        remaining = term - t + 1
        interest = balance * wac_m
        pmt = _annuity_payment(balance, wac_m, remaining)
        sched = min(balance, max(pmt - interest, 0.0))
        default = min(balance - sched, mdr * balance)
        after_default = balance - default
        prepaid = min(max(after_default - sched, 0.0), smm * max(after_default - sched, 0.0))
        recovered = default * recovery
        pending_recovery[t + lag] += recovered
        loss = default - recovered
        end_bal = max(after_default - sched - prepaid, 0.0)
        recovery_cf = pending_recovery[t]
        cf = interest + sched + prepaid + recovery_cf
        investor_cf[t] += cf
        principal_paid[t - 1] = sched + prepaid + default
        cum_default += default
        cum_loss += loss
        rows.append(_row(t, balance, interest, sched, prepaid, default, recovery_cf, end_bal, cum_loss, cf))
        balance = end_bal

    for t in range(term + 1, term + lag + 1):
        recovery_cf = pending_recovery[t]
        investor_cf[t] += recovery_cf
        rows.append(_row(t, 0, 0, 0, 0, 0, recovery_cf, 0, cum_loss, recovery_cf))

    frame = pd.DataFrame(rows)
    orig = float(spec["total_balance"])
    metrics = {
        "original_balance": orig,
        "n_loans": int(spec["n_loans"]),
        "cumulative_default": cum_default,
        "cumulative_loss": cum_loss,
        "loss_rate": cum_loss / orig,
        "wal_years": wal_years(principal_paid[:term]),
        "irr": irr_annual(investor_cf),
        "npv": npv(monthly_rate(float(config["discount_rate"])), investor_cf),
        "ending_balance": balance,
        "investor_cashflows": investor_cf,
    }
    return frame, metrics


def _row(t, begin, interest, sched, prepaid, default, recovery, end, cum_loss, cf) -> dict:
    return {
        "month": t,
        "begin_balance": begin,
        "interest": interest,
        "scheduled_principal": sched,
        "prepayment": prepaid,
        "default": default,
        "recovery": recovery,
        "end_balance": end,
        "cumulative_loss": cum_loss,
        "investor_cashflow": cf,
    }


def monte_carlo_lending(config: dict) -> dict:
    mc = config.get("monte_carlo") or {}
    n_paths = int(mc.get("n_paths", 0))
    if n_paths <= 0:
        return {}
    rng = np.random.default_rng(int(config["seed"]))
    base = float(config["lending"]["cdr"])
    vol = float(mc.get("cdr_vol", 0.01))
    losses = np.empty(n_paths)
    irrs = np.empty(n_paths)
    for i in range(n_paths):
        cdr = float(np.clip(rng.normal(base, vol), 0.001, 0.25))
        _, metrics = simulate_lending(config, cdr=cdr)
        losses[i] = metrics["loss_rate"]
        irrs[i] = metrics["irr"]
    return {
        "n_paths": n_paths,
        "loss_p10": float(np.percentile(losses, 10)),
        "loss_p50": float(np.percentile(losses, 50)),
        "loss_p90": float(np.percentile(losses, 90)),
        "irr_p10": float(np.nanpercentile(irrs, 10)),
        "irr_p50": float(np.nanpercentile(irrs, 50)),
        "irr_p90": float(np.nanpercentile(irrs, 90)),
        "loss_paths": losses,
    }
