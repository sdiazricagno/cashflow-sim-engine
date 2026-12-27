import numpy as np


def monthly_rate(annual: float) -> float:
    return (1.0 + annual) ** (1.0 / 12.0) - 1.0


def annualize(monthly: float) -> float:
    return (1.0 + monthly) ** 12.0 - 1.0


def npv(rate: float, cashflows: np.ndarray) -> float:
    t = np.arange(len(cashflows), dtype=float)
    return float(np.sum(cashflows / (1.0 + rate) ** t))


def irr_monthly(cashflows: np.ndarray, lo: float = -0.9, hi: float = 1.5) -> float:
    cfs = np.asarray(cashflows, dtype=float)
    if cfs.size == 0 or np.all(cfs == 0):
        return float("nan")
    if not (np.any(cfs > 0) and np.any(cfs < 0)):
        return float("nan")

    def f(r: float) -> float:
        return npv(r, cfs)

    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        for hi_try in (2.0, 4.0, 8.0):
            fhi = f(hi_try)
            if flo * fhi <= 0:
                hi = hi_try
                break
        else:
            return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(fm) < 1e-10:
            return mid
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def irr_annual(cashflows: np.ndarray) -> float:
    monthly = irr_monthly(cashflows)
    if not np.isfinite(monthly):
        return float("nan")
    return annualize(monthly)


def payback_period(cashflows: np.ndarray) -> float:
    cumulative = np.cumsum(cashflows)
    hits = np.where(cumulative >= 0)[0]
    if hits.size == 0:
        return float("nan")
    i = int(hits[0])
    if i == 0:
        return 0.0
    prev = cumulative[i - 1]
    step = cashflows[i]
    if step == 0:
        return float(i)
    return (i - 1) + (-prev / step)


def wal_years(principal: np.ndarray) -> float:
    principal = np.asarray(principal, dtype=float)
    total = principal.sum()
    if total <= 0:
        return float("nan")
    months = np.arange(1, len(principal) + 1, dtype=float)
    return float(np.sum(months * principal) / total / 12.0)
