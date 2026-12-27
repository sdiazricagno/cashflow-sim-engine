import pandas as pd


def simulate_treasury(config: dict) -> tuple[pd.DataFrame, dict]:
    spec = config["treasury"]
    weeks = int(spec["weeks"])
    cash = float(spec["opening_cash"])
    min_cash = float(spec["min_cash"])
    receipts = float(spec["weekly_receipts"])
    opex = float(spec["weekly_opex"])
    haircut = float(spec.get("receipt_haircut", 0.0))
    delay = int(spec.get("receipt_delay_weeks", 0))
    uplift = float(spec.get("cost_uplift", 0.0))
    payroll_weeks = set(int(w) for w in spec.get("payroll_weeks", []))
    payroll = float(spec.get("payroll", 0.0))
    tax_week = int(spec.get("tax_week", -1))
    tax = float(spec.get("tax", 0.0))
    ds_week = int(spec.get("debt_service_week", -1))
    debt_service = float(spec.get("debt_service", 0.0))

    pending = [0.0] * (delay + 1)
    rows = []
    breach_weeks = 0
    min_seen = cash
    funding_need = 0.0

    for w in range(1, weeks + 1):
        gross = receipts * (1.0 - haircut)
        pending.append(gross)
        collected = pending.pop(0)
        outflow = opex * (1.0 + uplift)
        if w in payroll_weeks:
            outflow += payroll * (1.0 + uplift)
        if w == tax_week:
            outflow += tax
        if w == ds_week:
            outflow += debt_service
        cash = cash + collected - outflow
        min_seen = min(min_seen, cash)
        shortfall = max(min_cash - cash, 0.0)
        if shortfall > 0:
            breach_weeks += 1
            funding_need = max(funding_need, shortfall)
        rows.append(
            {
                "week": w,
                "receipts": collected,
                "outflows": outflow,
                "ending_cash": cash,
                "min_cash": min_cash,
                "shortfall": shortfall,
            }
        )

    frame = pd.DataFrame(rows)
    metrics = {
        "opening_cash": float(spec["opening_cash"]),
        "ending_cash": cash,
        "minimum_cash": min_seen,
        "covenant": min_cash,
        "breach_weeks": breach_weeks,
        "funding_need": funding_need,
        "headroom": min_seen - min_cash,
    }
    return frame, metrics
