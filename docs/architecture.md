# Architecture

The engine is a period-by-period cash ledger driven entirely by YAML. A new venture is a new config: opening balances, drivers, postings, facility rules, covenants, scenarios, and solver bounds. Python stays generic.

## Config schema

| Block | Role |
| --- | --- |
| `venture_name`, `venture_type`, `frequency`, `start_date`, `n_periods`, `seed` | Identity, calendar, and reproducibility |
| `opening` | Starting accounts (`cash` is required; other balances are venture-specific) |
| `drivers` | Exogenous series: `constant`, `schedule`, `linear`, `growth`, `normal`, `lognormal` |
| `computations` | Named expressions evaluated each period (`lag`, `min`, `max`, `abs`, `clip`) |
| `marks` | Balance-sheet marks such as investment appreciation |
| `cashflows` | Amount expression plus account postings (`cash: 1` inflow, `cash: -1` outflow) |
| `fees` | Annual rate on an expression basis, scaled by the period year-fraction |
| `rollforwards` | End-of-period account identities (MRR, receivables, and similar stocks) |
| `facility` | Limit, rate, unused fee, auto-draw below `min_cash`, auto-repay of excess cash |
| `covenants` | Expression, operator, and threshold; breaches are counted, the path still completes |
| `balance_sheet` | GAV accounts and liabilities; NAV / equity = GAV − liabilities |
| `metrics` | LP contribution and distribution flow names, terminal account |
| `scenarios` | Driver scales, additive shifts, window shocks, and dotted parameter overrides |
| `monte_carlo` | Path count and multiplicative driver shocks |
| `optimizer` | Scalar decision that scales selected drivers under cash and utilization constraints |
| `data.path` | Optional CSV or Parquet overlay that replaces generated driver columns |

Expressions may reference opening accounts, current drivers, earlier computations, and cash-flow names from the same period. `lag(name, n)` reads the stored history, then the opening value.

## Period loop

1. Load drivers for period `t`.
2. Evaluate computations and marks.
3. Post cash flows to cash and stock accounts.
4. Accrue fees, facility interest, and unused fees.
5. Draw the facility if cash is below `min_cash`, up to remaining limit.
6. Repay the facility with cash above `min_cash + repay_buffer`.
7. Apply rollforwards and revalue GAV / NAV.
8. Record the cash identity, NAV identity, and covenant flags.

Cash conservation in every period:

```text
cash_end = cash_begin + inflows - outflows - fees - interest - unused_fee + draws - repayments
```

## Scenarios, Monte Carlo, and capacity

Deterministic scenarios reuse the same driver seed and overlay shocks. Monte Carlo multiplies selected drivers by seeded draws and reports cash fans at P5/P25/P50/P75/P95 plus breach probabilities.

The optimizer bisects a single decision variable. For a fund or lending book that variable scales deployment or origination. For SaaS treasury it scales fixed opex (burn). The solver returns the most aggressive feasible value that keeps cash at or above the reserve and facility utilization inside the configured cap.

## Replicating for a new venture

1. Copy the closest preset in `configs/`.
2. Replace opening balances, calendar, and driver paths with synthetic or internal planning assumptions.
3. Rewrite `computations` and `cashflows` so every cash movement has a posting.
4. Point `balance_sheet.gav_accounts` at cash plus the earning assets.
5. Set facility, `min_cash`, and covenants to the venture's liquidity rules.
6. Add stress scenarios and Monte Carlo shocks on the drivers that actually move cash.
7. Point the optimizer at the decision the venture can still change (deployment pace, origination volume, or burn).
8. Run `cashflow-sim validate-config`, then `run`, `compare`, and `optimize`.

Project-finance configs follow the same pattern: construction draws and contractor payments as outflows, offtake receipts as inflows, a sculpted debt facility, and a DSCR covenant on `liquidity` or cash available for debt service.
