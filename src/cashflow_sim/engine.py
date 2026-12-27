from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from cashflow_sim.config import CovenantSpec, SimulationConfig
from cashflow_sim.data import build_drivers, period_end_dates

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"min": min, "max": max, "abs": abs}


class ExpressionError(ValueError):
    pass


def _history_value(
    name: str,
    lag_n: int,
    history: dict[str, list[float]],
    opening: dict[str, float],
    t: int,
) -> float:
    series = history.get(name, [])
    idx = t - lag_n
    if 0 <= idx < len(series):
        return float(series[idx])
    if lag_n > 0 and name in opening:
        return float(opening[name])
    return 0.0


def eval_expr(
    expr: str,
    context: dict[str, float],
    history: dict[str, list[float]],
    opening: dict[str, float],
    t: int,
) -> float:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"invalid expression {expr!r}") from exc

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in context:
                raise ExpressionError(f"unknown name {node.id!r} in {expr!r}")
            return float(context[node.id])
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return float(_UNARY[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return float(_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            args = [_eval(arg) for arg in node.args]
            if node.func.id == "lag":
                if not node.args or not isinstance(node.args[0], ast.Name):
                    raise ExpressionError("lag() requires a name as the first argument")
                lag_n = int(args[1]) if len(args) > 1 else 1
                return _history_value(node.args[0].id, lag_n, history, opening, t)
            if node.func.id == "clip":
                if len(args) != 3:
                    raise ExpressionError("clip() requires value, low, high")
                return float(min(max(args[0], args[1]), args[2]))
            if node.func.id in _FUNCS:
                return float(_FUNCS[node.func.id](*args))
            raise ExpressionError(f"unsupported function {node.func.id!r}")
        raise ExpressionError(f"unsupported syntax in {expr!r}")

    return float(_eval(tree))


def _compare(left: float, operator_name: str, right: float) -> bool:
    if operator_name == ">=":
        return left >= right
    if operator_name == "<=":
        return left <= right
    if operator_name == ">":
        return left > right
    return left < right


def covenant_holds(
    spec: CovenantSpec,
    context: dict[str, float],
    history: dict[str, list[float]],
    opening: dict[str, float],
    t: int,
) -> tuple[bool, float, float]:
    left = eval_expr(spec.expr, context, history, opening, t)
    if isinstance(spec.threshold, str):
        right = eval_expr(spec.threshold, context, history, opening, t)
    else:
        right = float(spec.threshold)
    return _compare(left, spec.operator, right), left, right


def xnpv(rate: float, cashflows: list[float], dates: list[date]) -> float:
    origin = dates[0]
    total = 0.0
    for amount, when in zip(cashflows, dates, strict=True):
        years = (when - origin).days / 365.25
        total += amount / (1.0 + rate) ** years
    return total


def xirr(cashflows: list[float], dates: list[date], guess: float = 0.1) -> float:
    if len(cashflows) < 2 or all(cf >= 0 for cf in cashflows) or all(cf <= 0 for cf in cashflows):
        return float("nan")
    rate = guess
    for _ in range(80):
        value = xnpv(rate, cashflows, dates)
        deriv = 0.0
        origin = dates[0]
        for amount, when in zip(cashflows, dates, strict=True):
            years = (when - origin).days / 365.25
            if years == 0:
                continue
            deriv -= years * amount / (1.0 + rate) ** (years + 1.0)
        if abs(deriv) < 1e-14:
            break
        nxt = rate - value / deriv
        if not np.isfinite(nxt) or nxt <= -0.999999:
            break
        if abs(nxt - rate) < 1e-10:
            return float(nxt)
        rate = nxt
    # Bisection fallback on a wide bracket.
    low, high = -0.99, 10.0
    f_low, f_high = xnpv(low, cashflows, dates), xnpv(high, cashflows, dates)
    if f_low * f_high > 0:
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (low + high)
        f_mid = xnpv(mid, cashflows, dates)
        if abs(f_mid) < 1e-8:
            return float(mid)
        if f_low * f_mid <= 0:
            high, f_high = mid, f_mid
        else:
            low, f_low = mid, f_mid
    return float(0.5 * (low + high))


def irr(cashflows: list[float], periods_per_year: int, guess: float = 0.1) -> float:
    if len(cashflows) < 2 or all(cf >= 0 for cf in cashflows) or all(cf <= 0 for cf in cashflows):
        return float("nan")
    rate = guess
    for _ in range(80):
        npv = 0.0
        d_npv = 0.0
        for t, amount in enumerate(cashflows):
            npv += amount / (1.0 + rate) ** t
            if t:
                d_npv -= t * amount / (1.0 + rate) ** (t + 1)
        if abs(d_npv) < 1e-14:
            break
        nxt = rate - npv / d_npv
        if not np.isfinite(nxt) or nxt <= -0.999999:
            break
        if abs(nxt - rate) < 1e-12:
            return float((1.0 + nxt) ** periods_per_year - 1.0)
        rate = nxt
    low, high = -0.99, 10.0

    def _npv(r: float) -> float:
        return float(sum(amount / (1.0 + r) ** t for t, amount in enumerate(cashflows)))

    f_low, f_high = _npv(low), _npv(high)
    if f_low * f_high > 0:
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (low + high)
        f_mid = _npv(mid)
        if abs(f_mid) < 1e-10:
            return float((1.0 + mid) ** periods_per_year - 1.0)
        if f_low * f_mid <= 0:
            high = mid
        else:
            low, f_low = mid, f_mid
    periodic = 0.5 * (low + high)
    return float((1.0 + periodic) ** periods_per_year - 1.0)


def moic(contributions: float, distributions: float, terminal: float) -> float:
    if contributions <= 0:
        return float("nan")
    return (distributions + terminal) / contributions


def runway_periods(cash: float, min_cash: float, net_burns: list[float]) -> float:
    burns = [burn for burn in net_burns if burn > 0]
    if not burns:
        return float("inf")
    avg_burn = float(np.mean(burns))
    surplus = cash - min_cash
    if surplus <= 0:
        return 0.0
    return surplus / avg_burn


@dataclass
class SimulationResult:
    config: SimulationConfig
    ledger: pd.DataFrame
    metrics: dict[str, Any]
    drivers: pd.DataFrame
    scenario: str = "base"
    decision: float = 1.0
    breaches: list[dict[str, Any]] = field(default_factory=list)


def _append_history(history: dict[str, list[float]], values: dict[str, float]) -> None:
    for name, value in values.items():
        history.setdefault(name, []).append(float(value))


def revalue_balance_sheet(state: dict[str, float], config: SimulationConfig) -> dict[str, float]:
    gav = sum(float(state.get(account, 0.0)) for account in config.balance_sheet.gav_accounts)
    liabilities = sum(float(state.get(account, 0.0)) for account in config.balance_sheet.liability_accounts)
    nav = gav - liabilities
    state["gav"] = gav
    state["nav"] = nav
    state["equity"] = nav
    return state


def nav_identity_residual(
    begin: dict[str, float],
    end: dict[str, float],
    config: SimulationConfig,
) -> float:
    delta_assets = sum(
        float(end.get(account, 0.0)) - float(begin.get(account, 0.0))
        for account in config.balance_sheet.gav_accounts
    )
    delta_liab = sum(
        float(end.get(account, 0.0)) - float(begin.get(account, 0.0))
        for account in config.balance_sheet.liability_accounts
    )
    expected = float(begin.get("nav", 0.0)) + delta_assets - delta_liab
    return float(end.get("nav", 0.0)) - expected


def run_simulation(
    config: SimulationConfig,
    drivers: pd.DataFrame | None = None,
    scenario: str = "base",
    decision: float = 1.0,
    seed: int | None = None,
) -> SimulationResult:
    driver_frame = drivers if drivers is not None else build_drivers(config, seed=seed)
    if len(driver_frame) != config.n_periods:
        raise ValueError("driver frame length must equal n_periods")

    opening = revalue_balance_sheet(dict(config.opening), config)
    state = dict(opening)
    history: dict[str, list[float]] = {}
    dates = period_end_dates(config)
    rows: list[dict[str, Any]] = []
    breaches: list[dict[str, Any]] = []
    yf = config.year_fraction

    for t in range(config.n_periods):
        begin = dict(state)
        ctx: dict[str, float] = {key: float(value) for key, value in begin.items()}
        ctx["t"] = float(t)
        ctx["period"] = float(t + 1)
        ctx["year_fraction"] = yf
        ctx["decision"] = float(decision)
        ctx["min_cash"] = float(config.min_cash)
        ctx["facility_limit"] = float(config.facility.limit)

        driver_values: dict[str, float] = {}
        for column in driver_frame.columns:
            if column in {"period", "period_end"}:
                continue
            driver_values[column] = float(driver_frame.iloc[t][column])
        ctx.update(driver_values)

        computed: dict[str, float] = {}
        for comp in config.computations:
            computed[comp.name] = eval_expr(comp.expr, ctx, history, opening, t)
            ctx[comp.name] = computed[comp.name]

        mark_gains: dict[str, float] = {}
        for mark in config.marks:
            rate = eval_expr(mark.rate, ctx, history, opening, t)
            gain = float(begin.get(mark.account, 0.0)) * rate
            state[mark.account] = float(state.get(mark.account, 0.0)) + gain
            mark_gains[mark.name] = gain
            ctx[mark.account] = state[mark.account]
            ctx[f"{mark.name}_gain"] = gain

        inflows = 0.0
        outflows = 0.0
        cashflow_amounts: dict[str, float] = {}
        for flow in config.cashflows:
            amount = eval_expr(flow.amount, ctx, history, opening, t)
            cashflow_amounts[flow.name] = amount
            ctx[flow.name] = amount
            cash_mult = float(flow.postings.get("cash", 0.0))
            if cash_mult > 0:
                inflows += cash_mult * amount
            elif cash_mult < 0:
                outflows += -cash_mult * amount
            for account, multiplier in flow.postings.items():
                state[account] = float(state.get(account, 0.0)) + float(multiplier) * amount
                ctx[account] = state[account]

        fees_total = 0.0
        fee_amounts: dict[str, float] = {}
        for fee in config.fees:
            basis_ctx = dict(ctx)
            source = begin if fee.timing == "beginning" else state
            basis_ctx.update({key: float(value) for key, value in source.items()})
            basis = eval_expr(fee.basis, basis_ctx, history, opening, t)
            fee_amt = basis * fee.annual_rate * yf
            fee_amounts[fee.name] = fee_amt
            fees_total += fee_amt
            state["cash"] = float(state["cash"]) - fee_amt
            ctx["cash"] = state["cash"]
            ctx[fee.name] = fee_amt

        drawn_begin = float(begin.get("facility_drawn", 0.0))
        interest = 0.0
        unused_fee = 0.0
        if config.facility.enabled:
            interest = drawn_begin * config.facility.annual_rate * yf
            unused_fee = max(config.facility.limit - drawn_begin, 0.0) * config.facility.unused_fee * yf
            state["cash"] = float(state["cash"]) - interest - unused_fee
            ctx["cash"] = state["cash"]

        draw = 0.0
        repay = 0.0
        drawn = float(state.get("facility_drawn", 0.0))
        if config.facility.enabled and config.facility.auto_draw and state["cash"] < config.min_cash:
            capacity = max(config.facility.limit - drawn, 0.0)
            draw = min(config.min_cash - float(state["cash"]), capacity)
            state["cash"] = float(state["cash"]) + draw
            drawn += draw
            state["facility_drawn"] = drawn
        if (
            config.facility.enabled
            and config.facility.auto_repay
            and state["cash"] > config.min_cash + config.facility.repay_buffer
        ):
            excess = float(state["cash"]) - config.min_cash - config.facility.repay_buffer
            repay = min(excess, float(state.get("facility_drawn", 0.0)))
            state["cash"] = float(state["cash"]) - repay
            state["facility_drawn"] = float(state.get("facility_drawn", 0.0)) - repay

        ctx.update({key: float(value) for key, value in state.items()})
        ctx.update(driver_values)
        ctx.update(computed)
        ctx.update(cashflow_amounts)
        ctx.update(fee_amounts)
        for roll in config.rollforwards:
            state[roll.account] = eval_expr(roll.expr, ctx, history, opening, t)
            ctx[roll.account] = state[roll.account]

        revalue_balance_sheet(state, config)
        gav = float(state["gav"])
        nav = float(state["nav"])
        ctx.update({key: float(value) for key, value in state.items()})
        ctx.update(driver_values)
        ctx.update(computed)
        ctx.update(cashflow_amounts)
        ctx.update(fee_amounts)
        ctx["facility_utilization"] = (
            float(state.get("facility_drawn", 0.0)) / config.facility.limit if config.facility.limit else 0.0
        )
        ctx["undrawn_facility"] = max(config.facility.limit - float(state.get("facility_drawn", 0.0)), 0.0)
        ctx["liquidity"] = float(state["cash"]) + ctx["undrawn_facility"]

        cash_identity = (
            float(begin["cash"]) + inflows - outflows - fees_total - interest - unused_fee + draw - repay
        )
        cash_gap = float(state["cash"]) - cash_identity

        min_cash_breach = float(state["cash"]) + 1e-8 < config.min_cash
        period_breaches: list[str] = []
        if min_cash_breach:
            period_breaches.append("min_cash")
            breaches.append(
                {
                    "period": t,
                    "period_end": dates[t].date().isoformat(),
                    "name": "min_cash",
                    "value": float(state["cash"]),
                    "threshold": config.min_cash,
                }
            )
        covenant_flags: dict[str, bool] = {}
        for covenant in config.covenants:
            holds, left, right = covenant_holds(covenant, ctx, history, opening, t)
            covenant_flags[covenant.name] = holds
            ctx[f"covenant_{covenant.name}"] = left
            if not holds:
                period_breaches.append(covenant.name)
                breaches.append(
                    {
                        "period": t,
                        "period_end": dates[t].date().isoformat(),
                        "name": covenant.name,
                        "value": left,
                        "threshold": right,
                    }
                )

        nav_residual = nav_identity_residual(begin, state, config)
        row: dict[str, Any] = {
            "period": t,
            "period_end": dates[t].date().isoformat(),
            "cash_begin": float(begin["cash"]),
            "cash_end": float(state["cash"]),
            "inflows": inflows,
            "outflows": outflows,
            "fees": fees_total,
            "facility_interest": interest,
            "unused_fee": unused_fee,
            "facility_draw": draw,
            "facility_repay": repay,
            "facility_drawn_begin": drawn_begin,
            "facility_drawn_end": float(state.get("facility_drawn", 0.0)),
            "facility_utilization": ctx["facility_utilization"],
            "undrawn_facility": ctx["undrawn_facility"],
            "liquidity": ctx["liquidity"],
            "gav": gav,
            "nav_begin": float(begin.get("nav", begin.get("equity", 0.0))),
            "nav_end": nav,
            "equity": nav,
            "min_cash_breach": min_cash_breach,
            "covenant_breach": bool(period_breaches),
            "cash_identity_gap": cash_gap,
            "nav_residual": nav_residual,
        }
        row.update({f"driver_{key}": value for key, value in driver_values.items()})
        row.update({f"calc_{key}": value for key, value in computed.items()})
        row.update({f"flow_{key}": value for key, value in cashflow_amounts.items()})
        row.update({f"fee_{key}": value for key, value in fee_amounts.items()})
        row.update({f"mark_{key}": value for key, value in mark_gains.items()})
        row.update({f"acct_{key}": float(value) for key, value in state.items()})
        row.update({f"covenant_ok_{key}": value for key, value in covenant_flags.items()})
        rows.append(row)

        hist_values = {key: float(value) for key, value in state.items()}
        hist_values.update(driver_values)
        hist_values.update(computed)
        hist_values.update(cashflow_amounts)
        hist_values.update(fee_amounts)
        hist_values.update(mark_gains)
        _append_history(history, hist_values)

    ledger = pd.DataFrame(rows)
    metrics = compute_metrics(config, ledger, opening)
    return SimulationResult(
        config=config,
        ledger=ledger,
        metrics=metrics,
        drivers=driver_frame,
        scenario=scenario,
        decision=decision,
        breaches=breaches,
    )


def compute_metrics(
    config: SimulationConfig,
    ledger: pd.DataFrame,
    opening: dict[str, float],
) -> dict[str, Any]:
    dates = [date.fromisoformat(value) for value in ledger["period_end"].tolist()]
    start = config.start_date
    contrib_cols = [f"flow_{name}" for name in config.metrics.lp_contributions]
    dist_cols = [f"flow_{name}" for name in config.metrics.lp_distributions]
    contributions = (
        ledger[contrib_cols].sum(axis=1).to_numpy(dtype=float) if contrib_cols else np.zeros(len(ledger))
    )
    distributions = (
        ledger[dist_cols].sum(axis=1).to_numpy(dtype=float) if dist_cols else np.zeros(len(ledger))
    )
    terminal_col = f"acct_{config.metrics.terminal_account}"
    if terminal_col not in ledger.columns:
        terminal_col = "nav_end"
    terminal = float(ledger[terminal_col].iloc[-1])

    opening_nav = float(opening.get("nav", opening.get("equity", 0.0)))
    invested = opening_nav + float(np.sum(contributions))
    lp_cfs = [-float(c) + float(d) for c, d in zip(contributions, distributions, strict=True)]
    lp_cfs[-1] += terminal
    dated_cfs = [-opening_nav, *lp_cfs]
    dated_dates = [start, *dates]

    net_operating = (
        ledger["outflows"] + ledger["fees"] + ledger["facility_interest"] + ledger["unused_fee"]
    ) - ledger["inflows"]
    burns = [float(value) for value in net_operating.tolist()]
    irr_value = irr(dated_cfs, config.periods_per_year) if invested > 0 else float("nan")
    xirr_value = xirr(dated_cfs, dated_dates) if invested > 0 else float("nan")
    total_dist = float(np.sum(distributions))

    return {
        "ending_cash": float(ledger["cash_end"].iloc[-1]),
        "min_cash": float(ledger["cash_end"].min()),
        "ending_nav": float(ledger["nav_end"].iloc[-1]),
        "ending_gav": float(ledger["gav"].iloc[-1]),
        "ending_facility_drawn": float(ledger["facility_drawn_end"].iloc[-1]),
        "max_facility_utilization": float(ledger["facility_utilization"].max()),
        "min_cash_breach_periods": int(ledger["min_cash_breach"].sum()),
        "covenant_breach_periods": int(ledger["covenant_breach"].sum()),
        "any_breach": bool(ledger["covenant_breach"].any() or ledger["min_cash_breach"].any()),
        "irr": irr_value,
        "xirr": xirr_value,
        "moic": moic(invested, total_dist, terminal),
        "runway_periods": runway_periods(
            float(opening["cash"]),
            config.min_cash,
            burns,
        ),
        "total_contributions": float(np.sum(contributions)),
        "total_distributions": total_dist,
        "cash_identity_max_gap": float(ledger["cash_identity_gap"].abs().max()),
        "currency": config.currency,
        "venture_name": config.venture_name,
        "n_periods": config.n_periods,
    }
