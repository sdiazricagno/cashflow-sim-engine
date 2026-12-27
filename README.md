# Cash-flow simulation engine

Config-driven cash-flow and scenario engine for venture treasury, private-fund pacing, lending books, and project finance. One Python package runs every venture; the YAML file is the model.

All three bundled presets use synthetic parameters only.

## Architecture

```text
YAML config ──► pydantic schema ──► driver generator / CSV overlay
                                         │
                                         ▼
                               period cash-flow engine
                          inflows, fees, facility, covenants
                                         │
                    ┌────────────────────┼────────────────────┐
                    ▼                    ▼                    ▼
              scenario compare     Monte Carlo fan     capacity solver
                    │                    │                    │
                    └────────────────────┴────────────────────┘
                                         ▼
                          CSV / JSON / Markdown + charts
```

| Path | Role |
| --- | --- |
| `src/cashflow_sim/config.py` | Pydantic v2 schemas and strict YAML loader |
| `src/cashflow_sim/data.py` | Seeded driver generator and CSV/Parquet I/O |
| `src/cashflow_sim/engine.py` | Period ledger, facility, metrics |
| `src/cashflow_sim/scenarios.py` | Stress overlays and Monte Carlo |
| `src/cashflow_sim/optimizer.py` | Constrained capacity / burn solver |
| `src/cashflow_sim/reporting.py` | Tables, Markdown, charts |
| `src/cashflow_sim/cli.py` | `cashflow-sim` CLI |
| `configs/` | Private fund, lending portfolio, SaaS treasury presets |
| `docs/architecture.md` | Schema and replication guide |

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cashflow-sim validate-config --config configs/private_fund.yaml
cashflow-sim run --config configs/private_fund.yaml --output outputs/private_fund --monte-carlo
python scripts/run_demo.py
pytest
```

`requirements.txt` installs the package in editable mode so the `cashflow-sim` entry point is on the environment `PATH`.

## CLI

```bash
# Deterministic path, optional Monte Carlo fan
cashflow-sim run --config configs/lending_portfolio.yaml --output outputs/lending --monte-carlo --paths 120

# Base versus named stresses
cashflow-sim compare --config configs/saas_treasury.yaml --scenarios base,churn_shock,downside --output outputs/saas_compare

# Max deployment, origination, or burn that still respects min cash and facility utilization
cashflow-sim optimize --config configs/private_fund.yaml --output outputs/fund_capacity

# Write the synthetic driver schedule
cashflow-sim generate-sample --config configs/saas_treasury.yaml --output outputs/saas_drivers.csv
```

`run` writes `ledger.csv`, `metrics.json`, `summary.md`, and `liquidity_bridge.png`. Monte Carlo adds the cash fan. `compare` adds the scenario table and chart.

## Presets

| Config | What it models |
| --- | --- |
| `configs/private_fund.yaml` | Capital calls, deployments, realizations, GAV/NAV management fees, subscription facility, min-cash reserve, new-deal capacity |
| `configs/lending_portfolio.yaml` | Originations, principal and interest, default and lagged recovery, warehouse line, servicing fee, liquidity covenant |
| `configs/saas_treasury.yaml` | MRR growth, churn, lagged collections, fixed and variable opex, revolver, runway and min-cash triggers |

Each preset includes a base case, named stresses, Monte Carlo shocks, and an optimizer block.

## Adapting to a new venture

Copy the nearest preset and change only YAML:

1. Set the calendar, seed, and opening accounts.
2. Define drivers for the cash items that move each period.
3. Add computations for identities such as uncalled capital, defaults, or churned MRR.
4. Post every cash flow to `cash` and to the stock account it changes.
5. List GAV accounts so NAV / equity stays equal to assets minus the facility.
6. Set facility auto-draw / auto-repay, `min_cash`, and covenants.
7. Add scenarios, Monte Carlo shocks, and the optimizer decision (deployment pace, origination volume, or burn rate).

The engine evaluates a restricted expression language (`+ - * /`, `lag`, `min`, `max`, `clip`). Details are in [docs/architecture.md](docs/architecture.md).

A project-finance book uses the same blocks: capex draws, contractor payments, offtake receipts, sculpted debt service, and a DSCR-style covenant.

## Checks

```bash
ruff check .
ruff format --check .
pytest
```

Tests cover schema validation, cash and NAV identities, facility draw/repay and interest, seed reproducibility, Monte Carlo quantiles, optimizer constraints, and CLI smoke paths.

## License

MIT. See [LICENSE](LICENSE).
