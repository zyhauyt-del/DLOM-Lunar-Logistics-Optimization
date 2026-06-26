"""
Financial Utility Functions for DLOM
=====================================
Net Present Value (NPV) calculation, discounting, and cost aggregation.

Paper Reference: Section 5.1.4, Eq. (5)
The objective is to minimize the life-cycle net present value, incorporating
the exponential decay of unit rocket costs and phased capacity upper limits.
"""

import numpy as np
from config.params import DISCOUNT_RATE_R, LEARNING_RATE_LAMBDA


def npv_discount_factor(t: float, r: float = DISCOUNT_RATE_R) -> float:
    """
    Compute the NPV discount factor for year t.

    Args:
        t: Year index (t >= 1, where t=1 corresponds to year 2050).
        r: Annual financial discount rate (default 3%).

    Returns:
        Discount factor: 1 / (1 + r)^t

    Paper Reference: Section 5.1.4, Eq. (5) — discount mechanism
    """
    return 1.0 / (1.0 + r) ** t


def npv_present_value(
    cash_flows: np.ndarray,
    r: float = DISCOUNT_RATE_R,
    start_year: int = 1,
) -> float:
    """
    Calculate the Net Present Value (NPV) of a series of annual cash flows
    discounted to year 2050 (the project start date).

    NPV = Σ_{t=1}^{T} CF_t / (1 + r)^t

    Args:
        cash_flows: Array of annual cash flows [CF_1, CF_2, ..., CF_T].
        r: Annual discount rate (default 3%).
        start_year: Starting year offset (default 1 = year 2050).

    Returns:
        NPV value in same units as cash_flows.

    Paper Reference: Section 5.1.4, Eq. (5)
    """
    T = len(cash_flows)
    years = np.arange(start_year, start_year + T)
    discount_factors = 1.0 / (1.0 + r) ** years
    return np.sum(cash_flows * discount_factors)


def npv_annuity(
    annual_payment: float,
    duration_years: float,
    r: float = DISCOUNT_RATE_R,
) -> float:
    """
    Compute NPV of a constant annual payment over a given duration.

    NPV = A × [1 - (1+r)^{-T}] / r

    Args:
        annual_payment: Constant annual cash flow.
        duration_years: Number of years T.
        r: Annual discount rate.

    Returns:
        NPV of the annuity.

    Paper Reference: Section 5.1.4 — NPV discount mechanism
    """
    T = duration_years
    if r == 0:
        return annual_payment * T
    return annual_payment * (1.0 - (1.0 + r) ** (-T)) / r


def rocket_unit_cost_with_learning(
    base_cost_per_ton: float,
    t: int,
    lam: float = LEARNING_RATE_LAMBDA,
) -> float:
    """
    Compute rocket unit transportation cost in year t,
    incorporating the technology learning curve.

    C_rocket(t) = C_rocket_0 × (1 - λ)^t

    Args:
        base_cost_per_ton: Initial unit cost at t=0 [USD/ton].
        t: Year index (t >= 1).
        lam: Technology learning rate λ (default 1%).

    Returns:
        Discounted unit cost in year t [USD/ton].

    Paper Reference: Section 5.1.4, Eq. (5) — exponential decay of unit rocket costs
    """
    return base_cost_per_ton * (1.0 - lam) ** t


def compute_scheme_npv(
    elevator_annual_mass: np.ndarray,
    rocket_annual_mass: np.ndarray,
    elevator_unit_cost: float,
    rocket_base_unit_cost: float,
    r: float = DISCOUNT_RATE_R,
    lam: float = LEARNING_RATE_LAMBDA,
) -> dict:
    """
    Compute detailed NPV breakdown for a given transportation plan.

    Args:
        elevator_annual_mass: Array of annual elevator transport [tons].
        rocket_annual_mass: Array of annual rocket transport [tons].
        elevator_unit_cost: Elevator unit cost [USD/ton].
        rocket_base_unit_cost: Rocket base unit cost at t=0 [USD/ton].
        r: Discount rate.
        lam: Technology learning rate.

    Returns:
        Dictionary with 'npv_total', 'npv_elevator', 'npv_rocket',
        'total_elevator_cost', 'total_rocket_cost', 'years'.

    Paper Reference: Section 5.1.4, Eq. (5)
    """
    T = len(elevator_annual_mass)
    years = np.arange(1, T + 1)
    discount_factors = 1.0 / (1.0 + r) ** years

    # Elevator costs: constant unit cost
    annual_elevator_cost = elevator_annual_mass * elevator_unit_cost

    # Rocket costs: unit cost decreases with learning
    annual_rocket_cost = np.array([
        rocket_annual_mass[t] * rocket_unit_cost_with_learning(
            rocket_base_unit_cost, t + 1, lam
        )
        for t in range(T)
    ])

    total_annual_cost = annual_elevator_cost + annual_rocket_cost

    npv_elevator = np.sum(annual_elevator_cost * discount_factors)
    npv_rocket = np.sum(annual_rocket_cost * discount_factors)
    npv_total = npv_elevator + npv_rocket

    return {
        'npv_total': npv_total,
        'npv_elevator': npv_elevator,
        'npv_rocket': npv_rocket,
        'total_undiscounted_cost': np.sum(total_annual_cost),
        'annual_costs': total_annual_cost,
        'years': T,
    }
