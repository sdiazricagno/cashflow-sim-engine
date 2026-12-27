import numpy as np

from cashflow_sim.metrics import irr_annual, irr_monthly, npv, payback_period, wal_years


def test_npv_zero_rate_is_sum():
    cfs = np.array([-100.0, 60.0, 50.0])
    assert abs(npv(0.0, cfs) - 10.0) < 1e-12


def test_irr_recovers_known_monthly_rate():
    monthly = 0.01
    cfs = np.array([-1000.0, 0.0, 0.0, 1000.0 * (1.0 + monthly) ** 3])
    assert abs(irr_monthly(cfs) - monthly) < 1e-6
    assert abs(irr_annual(cfs) - ((1.0 + monthly) ** 12 - 1.0)) < 1e-5


def test_payback_and_wal():
    cfs = np.array([-10.0, 4.0, 4.0, 4.0])
    assert abs(payback_period(cfs) - 2.5) < 1e-9
    principal = np.array([10.0, 10.0, 10.0])
    assert abs(wal_years(principal) - (2.0 / 12.0)) < 1e-12
