import sys

from cashflow_sim.cli import main

CONFIGS = [
    "configs/fund_pacing.yaml",
    "configs/lending_portfolio.yaml",
    "configs/project_finance.yaml",
    "configs/treasury.yaml",
]

if __name__ == "__main__":
    raise SystemExit(main([*CONFIGS, "--results-json", "docs/results.json", *sys.argv[1:]]))
