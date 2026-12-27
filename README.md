# Cash-flow simulation engine

**Santiago Diaz Ricagno, Lead Data Scientist**

A config-driven engine for four cash-flow problems that show up in the same planning cycle: private-fund pacing, a consumer lending book, a project-finance SPV, and a 13-week treasury forecast. Each case is a YAML file. The same runner applies scenario overlays, optional Monte Carlo shocks, and writes the cash-flow table, headline metrics, and charts.

All figures below are from the seeded synthetic configs in `configs/`. They are illustrations of the mechanics, not a live portfolio.

## What the engine answers

| Config | Question | Headline base-case result |
| --- | --- | --- |
| `fund_pacing.yaml` | When does a $100m buyout fund call capital, and what LP IRR does the pacing path produce? | TVPI **1.57x**, LP IRR **8.2%** |
| `lending_portfolio.yaml` | What loss rate and investor IRR does a $30m installment book produce after CPR, CDR and recoveries? | Loss rate **4.02%**, IRR **10.5%** |
| `project_finance.yaml` | Does a solar SPV keep DSCR above the 1.30x sculpting target, and what equity IRR remains? | Min DSCR **1.38x**, equity IRR **12.5%** |
| `treasury.yaml` | Does corporate cash stay above a $1.5m minimum over 13 weeks? | Minimum cash **$3.22m**, no breach |

Downside overlays move those answers in the expected direction. Fund growth of 6% instead of 11% cuts LP IRR to **3.0%**. A lending CDR of 7.5% lifts the loss rate to **7.67%** and pushes investor NPV negative at a 9% discount rate. Solar revenue of $12.3m instead of $14.5m pins DSCR at the 1.30x target and leaves **$9.2m** of debt outstanding at the end of the projection. A treasury downside with an 18% receipts haircut, a two-week collection delay and 12% higher costs produces a **$1.66m** funding need and 10 weeks below the cash covenant.

## Method

**Fund pacing.** Monthly Takahashi-Alexander style path. Unfunded commitment is called at a constant monthly rate during the investment period, with a catch-up call of any residual unfunded amount in the last investment-period month. NAV grows at the configured rate. Distributions follow `max(yield, (age / life) ** bow)`. Management fees are charged on commitment. LP cash flow is distributions minus calls and fees. The last month liquidates residual NAV. Monte Carlo draws a monthly growth shock around the base rate.

**Lending portfolio.** A single pool amortizes at the weighted-average coupon. Each month the engine applies CDR as a monthly default rate, CPR as a monthly prepayment rate, and a lagged recovery. Investor cash flow is interest, scheduled principal, prepayment and recoveries. Monte Carlo redraws CDR.

**Project finance.** Construction draws debt and equity pro rata. In operations, CFADS is revenue minus opex and tax, with straight-line depreciation. Debt service is sculpted so DSCR does not fall through the target, subject to remaining tenor. Equity cash flow is CFADS minus debt service. Monte Carlo shocks annual revenue.

**Treasury.** Weekly receipts and operating costs, plus payroll, tax and debt-service weeks. Scenarios can haircut receipts, delay collections, and lift costs. The reported funding need is the largest gap versus the minimum-cash covenant.

Discounted figures use the `discount_rate` in each config. IRR is solved on the monthly cash-flow vector and annualized.

## Results

### Fund pacing

![NAV, paid-in capital and cumulative distributions](docs/fund_pacing.png)

The $100m commitment is fully called. Cumulative distributions reach **$156.7m**. Because the published path liquidates at month 120, DPI and TVPI are both **1.57x**. LP IRR is **8.17%**. At an 8% discount rate NPV is **$0.58m**.

| Scenario | Growth | TVPI | LP IRR | NPV at 8% |
| --- | ---: | ---: | ---: | ---: |
| Downside | 6% | 1.29x | 2.96% | -$16.6m |
| Base | 11% | 1.57x | 8.17% | $0.58m |
| Upside | 14% | 1.70x | 11.12% | $10.5m |

1,500 growth paths put the IRR P10/P50/P90 at **7.3% / 8.1% / 8.8%**.

![Monte Carlo LP IRR](docs/fund_pacing_monte_carlo.png)

### Lending portfolio

![Pool balance and cumulative loss](docs/lending_portfolio.png)

The $30m book runs off over 36 months, with recoveries arriving four months after default. Cumulative default is **$1.95m** and cumulative loss after recoveries is **$1.21m**. WAL is **1.41 years**. Investor IRR is **10.47%**.

| Scenario | CDR | Loss rate | Investor IRR |
| --- | ---: | ---: | ---: |
| Downside | 7.5% | 7.67% | 7.67% |
| Base | 4.5% | 4.02% | 10.47% |
| Upside | 3.0% | 2.40% | 11.77% |

### Project finance

![Operating DSCR](docs/project_finance.png)

Capex is **$85m**, funded with **$59.5m** of debt and **$25.5m** of equity. Base CFADS keeps minimum DSCR at **1.38x**. Debt amortizes fully inside the tenor. Equity IRR is **12.50%**.

The downside case is the useful one: sculpting holds DSCR at 1.30x, but CFADS is no longer enough to retire the debt, and **$9.24m** remains outstanding. Equity IRR falls to **6.73%**.

### Treasury

![13-week cash forecast](docs/treasury.png)

Base ending cash is **$4.90m**. The low point is **$3.22m** in week 2, still **$1.72m** above the covenant. The downside path goes cash-negative and needs **$1.66m** of funding to restore the $1.5m minimum.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python run_simulation.py
pytest
```

`python run_simulation.py` runs every published config and scenario, writes charts to `docs/`, and dumps metrics to `docs/results.json`. The same entry point is `python -m cashflow_sim configs/fund_pacing.yaml`.

| Path | Role |
| --- | --- |
| `configs/` | One YAML file per case, with base / downside / upside overlays |
| `src/cashflow_sim/` | Config loader, four simulators, metrics, charts, CLI |
| `run_simulation.py` | Reproduces the published run |
| `tests/` | Commitment, roll-forward, DSCR and scenario checks |
| `docs/` | Charts and the metrics dump |

## Limitations

The fund path is a pacing illustration, not a full LP cash-flow model. There is no recycling, no credit facility, and no carried-interest waterfall. Residual NAV is forced to zero at the end of fund life.

The lending book is a homogeneous pool. Loan-level heterogeneity, delinquency staging and a stochastic recovery lag are left out. CDR and CPR are constant except in the Monte Carlo, which only redraws CDR.

Project-finance tax is a simple EBIT-style calculation. There is no cash sweep beyond the DSCR sculpt, no DSRA, and construction interest is not capitalized.

The treasury forecast is a deterministic 13-week ladder. Receipts have no intra-week timing, and the downside is a single combined shock rather than a distribution.

## License

MIT. See [LICENSE](LICENSE).
