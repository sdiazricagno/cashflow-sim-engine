from pathlib import Path

from cashflow_sim.cli import main

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "saas_treasury.yaml"


def test_validate_config_cli(capsys) -> None:
    code = main(["validate-config", "--config", str(CONFIG)])
    captured = capsys.readouterr()
    assert code == 0
    assert "Northline Analytics Treasury" in captured.out


def test_generate_sample_and_run_cli(tmp_path: Path) -> None:
    sample = tmp_path / "drivers.csv"
    assert main(["generate-sample", "--config", str(CONFIG), "--output", str(sample)]) == 0
    assert sample.exists()
    out = tmp_path / "run"
    code = main(
        [
            "run",
            "--config",
            str(CONFIG),
            "--output",
            str(out),
            "--drivers",
            str(sample),
            "--monte-carlo",
            "--paths",
            "12",
        ]
    )
    assert code == 0
    assert (out / "ledger.csv").exists()
    assert (out / "metrics.json").exists()
    assert (out / "summary.md").exists()
    assert (out / "liquidity_bridge.png").exists()
    assert (out / "monte_carlo_fan.png").exists()


def test_compare_and_optimize_cli(tmp_path: Path) -> None:
    compare_dir = tmp_path / "compare"
    assert (
        main(
            [
                "compare",
                "--config",
                str(CONFIG),
                "--output",
                str(compare_dir),
                "--scenarios",
                "base,churn_shock",
            ]
        )
        == 0
    )
    assert (compare_dir / "scenario_diff.csv").exists()
    opt_dir = tmp_path / "opt"
    code = main(["optimize", "--config", str(CONFIG), "--output", str(opt_dir)])
    assert code in {0, 2}
    assert (opt_dir / "summary.md").exists()
