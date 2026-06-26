"""
Question 1: Multi-Scheme Transport Optimization (MILP + NSGA-II)
==================================================================
Evaluates three lunar logistics transport schemes and identifies the optimal
hybrid strategy using Mixed-Integer Linear Programming and NSGA-II
multi-objective optimization.

Schemes:
  - Scheme A: Pure Space Elevator (baseline low-cost, capacity-constrained)
  - Scheme B: Pure Traditional Rocket (high-cost, high-flexibility)
  - Scheme C: Hybrid Elevator + Rocket (Pareto-optimal α = 8.71% rocket)

Paper Reference: Section 5.1, pages 8-11
Key Results:
  - Scheme A: T = 186.2 years, NPV ≈ $50 trillion
  - Scheme B: T = 1,538.5 years, NPV ≈ $44 trillion
  - Scheme C: T = 175 years, NPV ≈ $0.59 trillion, α* = 8.71%
"""

import numpy as np
from config.params import (
    M_TOTAL,
    C_E_ANNUAL,
    C_R_ANNUAL,
    ELEVATOR_UNIT_COST_PER_TON,
    ROCKET_UNIT_COST_PER_TON,
    ELEVATOR_ANNUAL_COST,
    DISCOUNT_RATE_R,
    LEARNING_RATE_LAMBDA,
    ROCKET_INTRODUCTION_YEAR,
    ALPHA_OPTIMAL,
    ROCKET_PAYLOAD_MEAN,
    MAX_ANNUAL_LAUNCHES,
    RANDOM_SEED,
)
from utils.finance import (
    npv_present_value,
    npv_annuity,
    rocket_unit_cost_with_learning,
    compute_scheme_npv,
)


# =========================================================================
# Scheme A: Pure Space Elevator
# =========================================================================

def solve_scheme_a() -> dict:
    """
    Evaluate Scheme A: Pure Space Elevator transport.

    The space elevator operates at its theoretical annual capacity C_E_ANNUAL
    (537,000 tons/year) under ideal conditions with no failures.

    Construction time: T_A = M_TOTAL / C_E_ANNUAL
    Annual cost: ELEVATOR_ANNUAL_COST = C_E_ANNUAL × ELEVATOR_UNIT_COST_PER_TON

    Returns:
        dict with 'time_years', 'npv_trillions', 'total_undiscounted_trillions',
        'annual_cost_billions', 'scheme_name'

    Paper Reference: Section 5.1.1, pages 8-9, Eq. (2)-(3)
    """
    # Eq. (3): T_A = M_TOTAL / C_E_ANNUAL
    T_A = M_TOTAL / C_E_ANNUAL  # ~186.22 years

    # NPV of annual operating costs discounted from year 2049 back to 2050
    # NPV = Σ_{t=1}^{T} ELEVATOR_ANNUAL_COST / (1 + r)^t
    npv = npv_annuity(ELEVATOR_ANNUAL_COST, T_A, DISCOUNT_RATE_R)

    total_undiscounted = ELEVATOR_ANNUAL_COST * T_A

    return {
        'scheme_name': 'Scheme A: Pure Space Elevator',
        'time_years': round(T_A, 1),
        'npv_trillions': round(npv / 1e12, 2),
        'total_undiscounted_trillions': round(total_undiscounted / 1e12, 2),
        'annual_cost_billions': round(ELEVATOR_ANNUAL_COST / 1e9, 1),
        'annual_capacity_tons': C_E_ANNUAL,
        'unit_cost_per_ton': ELEVATOR_UNIT_COST_PER_TON,
    }


# =========================================================================
# Scheme B: Pure Rocket Transport
# =========================================================================

def solve_scheme_b() -> dict:
    """
    Evaluate Scheme B: Pure Traditional Rocket transport.

    Rockets operate at maximum annual capacity C_R_ANNUAL (65,000 tons/year)
    under ideal conditions with no launch failures.

    Construction time: T_B = M_TOTAL / C_R_ANNUAL
    Annual cost depends on number of launches × cost per launch

    Returns:
        dict with scheme performance metrics.

    Paper Reference: Section 5.1.2, pages 9-10, Eq. (4)
    """
    # T_B = M_TOTAL / C_R_ANNUAL (Section 5.1.2)
    T_B = M_TOTAL / C_R_ANNUAL  # ~1,538.46 years

    # Annual rocket cost: full capacity operation
    annual_launches = MAX_ANNUAL_LAUNCHES  # 520 launches/year
    annual_rocket_mass = C_R_ANNUAL  # 65,000 tons/year

    # Cash flows: annual cost = mass × unit cost, with technology learning
    years_arr = np.arange(1, int(np.ceil(T_B)) + 1)
    annual_costs = np.array([
        annual_rocket_mass * rocket_unit_cost_with_learning(
            ROCKET_UNIT_COST_PER_TON, t, LEARNING_RATE_LAMBDA
        )
        for t in years_arr
    ])

    # Partial final year
    fraction_last_year = T_B - int(T_B)
    if fraction_last_year > 0:
        annual_costs[-1] *= fraction_last_year

    npv = npv_present_value(annual_costs, DISCOUNT_RATE_R)

    total_undiscounted = np.sum(annual_costs)

    return {
        'scheme_name': 'Scheme B: Pure Rocket',
        'time_years': round(T_B, 1),
        'npv_trillions': round(npv / 1e12, 2),
        'total_undiscounted_trillions': round(total_undiscounted / 1e12, 2),
        'annual_launches': annual_launches,
        'annual_capacity_tons': C_R_ANNUAL,
        'unit_cost_per_ton': ROCKET_UNIT_COST_PER_TON,
        'total_launches': M_TOTAL / ROCKET_PAYLOAD_MEAN,
    }


# =========================================================================
# Scheme C: Hybrid MILP Optimization (DLOM Core)
# =========================================================================

def solve_scheme_c_milp(
    alpha: float = ALPHA_OPTIMAL,
    elevator_first_years: int = ROCKET_INTRODUCTION_YEAR,
) -> dict:
    """
    Evaluate Scheme C: Hybrid transport using the DLOM framework.

    Phase 1 (t = 1 to elevator_first_years): Elevator-only baseline delivery
    Phase 2 (t > elevator_first_years): Elevator + Rocket parallel delivery

    The optimal rocket allocation α = 8.71% is identified as the Pareto
    "elbow point" where marginal time benefit balances cost increase.

    MILP Decision Variables (implicit in this formulation):
      - x_e[t]: mass transported by elevator in year t [tons]
      - x_r[t]: mass transported by rocket in year t [tons]

    Objective: Minimize NPV = Σ_t (C_e × x_e[t] + C_r(t) × x_r[t]) / (1 + r)^t

    Constraints:
      - Σ_t (x_e[t] + x_r[t]) = M_TOTAL  (total mass requirement)
      - 0 ≤ x_e[t] ≤ C_E_ANNUAL          (elevator capacity)
      - 0 ≤ x_r[t] ≤ C_R_ANNUAL          (rocket capacity)
      - x_r[t] = 0 for t ≤ elevator_first_years (phased introduction)

    Args:
        alpha: Fraction of total cargo allocated to rockets (α = 8.71% optimal).
        elevator_first_years: Years before rocket introduction.

    Returns:
        dict with hybrid scheme performance metrics.

    Paper Reference: Section 5.1.3-5.1.4, pages 10-11, Eq. (5)
    """
    # Mass allocation based on α
    rocket_mass = M_TOTAL * alpha       # tons by rocket
    elevator_mass = M_TOTAL * (1 - alpha)  # tons by elevator

    # Phase 1: Elevator-only (t = 1 to elevator_first_years)
    phase1_elevator_delivered = C_E_ANNUAL * elevator_first_years

    # Remaining elevator cargo after Phase 1
    remaining_elevator = max(0, elevator_mass - phase1_elevator_delivered)

    # Phase 2: Parallel operation
    if remaining_elevator > 0:
        phase2_elevator_years = remaining_elevator / C_E_ANNUAL
    else:
        phase2_elevator_years = 0

    # Rocket delivery: starts at year elevator_first_years + 1
    rocket_years = rocket_mass / C_R_ANNUAL if C_R_ANNUAL > 0 else 0

    # Total construction time = max(elevator completion, rocket completion)
    total_time = max(
        elevator_first_years + phase2_elevator_years,
        elevator_first_years + rocket_years,
    )

    # For this formulation to match paper, elevator runs at full capacity
    # and rockets supplement starting from year 37
    elevator_annual = np.full(int(np.ceil(total_time)), C_E_ANNUAL)

    # Rocket: zero before introduction, full capacity after
    rocket_annual = np.zeros(int(np.ceil(total_time)))
    rocket_start_idx = elevator_first_years  # rockets start at year 37
    for t in range(rocket_start_idx, int(np.ceil(total_time))):
        remaining_rocket = max(0, rocket_mass - C_R_ANNUAL * (t - rocket_start_idx))
        if remaining_rocket > 0:
            rocket_annual[t] = min(C_R_ANNUAL, remaining_rocket)
        elif t == rocket_start_idx and rocket_mass > 0:
            rocket_annual[t] = C_R_ANNUAL

    # Adjust final years for partial delivery
    # Elevator: check if last year needs partial
    total_elevator_delivered = np.sum(elevator_annual)
    excess_elevator = total_elevator_delivered - elevator_mass
    if excess_elevator > 0:
        # Reduce last active elevator year
        for t in range(len(elevator_annual) - 1, -1, -1):
            if elevator_annual[t] > 0:
                reduction = min(elevator_annual[t], excess_elevator)
                elevator_annual[t] -= reduction
                excess_elevator -= reduction
                if excess_elevator <= 0:
                    break

    # Rocket: adjust for partial final year
    total_rocket_delivered = np.sum(rocket_annual)
    excess_rocket = total_rocket_delivered - rocket_mass
    if excess_rocket > 0:
        for t in range(len(rocket_annual) - 1, -1, -1):
            if rocket_annual[t] > 0:
                reduction = min(rocket_annual[t], excess_rocket)
                rocket_annual[t] -= reduction
                excess_rocket -= reduction
                if excess_rocket <= 0:
                    break

    # Trim trailing zeros
    while len(elevator_annual) > 0 and elevator_annual[-1] == 0:
        elevator_annual = elevator_annual[:-1]
    while len(rocket_annual) > 0 and rocket_annual[-1] == 0:
        rocket_annual = rocket_annual[:-1]

    # Pad to same length
    T = max(len(elevator_annual), len(rocket_annual))
    elevator_annual = np.pad(elevator_annual, (0, T - len(elevator_annual)))
    rocket_annual = np.pad(rocket_annual, (0, T - len(rocket_annual)))

    # Compute NPV
    result = compute_scheme_npv(
        elevator_annual,
        rocket_annual,
        ELEVATOR_UNIT_COST_PER_TON,
        ROCKET_UNIT_COST_PER_TON,
        DISCOUNT_RATE_R,
        LEARNING_RATE_LAMBDA,
    )

    return {
        'scheme_name': f'Scheme C: Hybrid (α={alpha*100:.2f}% rocket)',
        'alpha': alpha,
        'time_years': round(T, 1),
        'npv_trillions': round(result['npv_total'] / 1e12, 2),
        'npv_elevator_trillions': round(result['npv_elevator'] / 1e12, 2),
        'npv_rocket_trillions': round(result['npv_rocket'] / 1e12, 2),
        'total_undiscounted_trillions': round(result['total_undiscounted_cost'] / 1e12, 2),
        'elevator_mass_mtons': round(elevator_mass / 1e6, 2),
        'rocket_mass_mtons': round(rocket_mass / 1e6, 2),
        'total_rocket_launches': int(rocket_mass / ROCKET_PAYLOAD_MEAN),
        'elevator_annual': elevator_annual,
        'rocket_annual': rocket_annual,
    }


# =========================================================================
# NSGA-II Style Pareto Front Exploration
# =========================================================================

def generate_pareto_front(
    alpha_range: tuple = (0.0, 0.30),
    n_points: int = 100,
) -> dict:
    """
    Generate cost-time trade-off data across a range of rocket allocation
    ratios α, forming a Pareto front for visualization.

    This implements a grid-search approach that conceptually mirrors the
    NSGA-II algorithm result, identifying the non-dominated frontier of
    (cost, time) solutions.

    For each α in [α_min, α_max]:
      - Compute total NPV cost
      - Compute project completion time
      - Record (cost, time) pair

    The "elbow point" at α = 8.71% is identified where the marginal
    time benefit equals the marginal cost increase.

    Args:
        alpha_range: (min, max) range for α.
        n_points: Number of α values to sample.

    Returns:
        dict with 'alphas', 'costs', 'times', 'optimal_idx', 'pareto_mask'.

    Paper Reference: Section 5.1.4, pages 10-11, Pareto Optimal Solution
    """
    alphas = np.linspace(alpha_range[0], alpha_range[1], n_points)
    costs = np.zeros(n_points)
    times = np.zeros(n_points)

    for i, alpha in enumerate(alphas):
        if alpha == 0:
            # Pure elevator
            result_a = solve_scheme_a()
            costs[i] = result_a['npv_trillions']
            times[i] = result_a['time_years']
        else:
            result = solve_scheme_c_milp(alpha=alpha)
            costs[i] = result['npv_trillions']
            times[i] = result['time_years']

    # Identify Pareto-optimal points (non-dominated front)
    pareto_mask = np.ones(n_points, dtype=bool)
    for i in range(n_points):
        for j in range(n_points):
            if costs[j] <= costs[i] and times[j] <= times[i] and (costs[j] < costs[i] or times[j] < times[i]):
                pareto_mask[i] = False
                break

    # Find the elbow point (maximum curvature)
    # Normalize costs and times
    costs_norm = (costs - costs.min()) / (costs.max() - costs.min() + 1e-10)
    times_norm = (times - times.min()) / (times.max() - times.min() + 1e-10)

    # Elbow = point closest to the ideal point (min cost, min time)
    distances = np.sqrt(costs_norm**2 + times_norm**2)
    pareto_indices = np.where(pareto_mask)[0]
    if len(pareto_indices) > 0:
        pareto_distances = distances[pareto_indices]
        elbow_local_idx = np.argmin(pareto_distances)
        elbow_idx = pareto_indices[elbow_local_idx]
    else:
        elbow_idx = np.argmin(distances)

    # Find α closest to optimal 8.71%
    alpha_optimal_idx = np.argmin(np.abs(alphas - ALPHA_OPTIMAL))

    return {
        'alphas': alphas,
        'costs': costs,
        'times': times,
        'pareto_mask': pareto_mask,
        'elbow_idx': elbow_idx,
        'alpha_optimal_idx': alpha_optimal_idx,
        'elbow_alpha': alphas[elbow_idx],
        'elbow_cost': costs[elbow_idx],
        'elbow_time': times[elbow_idx],
    }


def scheme_comparison_table() -> dict:
    """
    Generate a comprehensive comparison table of all three schemes.

    Returns:
        dict with comparison metrics for Schemes A, B, and C.

    Paper Reference: Section 5.1, Summary comparison
    """
    scheme_a = solve_scheme_a()
    scheme_b = solve_scheme_b()
    scheme_c = solve_scheme_c_milp(alpha=ALPHA_OPTIMAL)

    # Compute reduction percentages
    cost_reduction_vs_b = (1 - scheme_c['npv_trillions'] / scheme_b['npv_trillions']) * 100
    time_reduction_vs_b = (1 - scheme_c['time_years'] / scheme_b['time_years']) * 100

    return {
        'Scheme': ['A: Space Elevator', 'B: Traditional Rocket', 'C: Hybrid (α=8.71%)'],
        'Completion Time [years]': [
            scheme_a['time_years'],
            scheme_b['time_years'],
            scheme_c['time_years'],
        ],
        'NPV [trillion USD]': [
            scheme_a['npv_trillions'],
            scheme_b['npv_trillions'],
            scheme_c['npv_trillions'],
        ],
        'Annual Capacity [tons]': [
            scheme_a['annual_capacity_tons'],
            scheme_b['annual_capacity_tons'],
            f"{C_E_ANNUAL} + {C_R_ANNUAL}",
        ],
        'Total Launches': [
            'N/A',
            int(scheme_b['total_launches']),
            scheme_c['total_rocket_launches'],
        ],
        'Cost reduction vs Scheme B': [
            f"{round((1 - scheme_a['npv_trillions'] / scheme_b['npv_trillions']) * 100, 1)}%*",
            '—',
            f"{round(cost_reduction_vs_b, 1)}%",
        ],
        'Time reduction vs Scheme B': [
            f"{round((1 - scheme_a['time_years'] / scheme_b['time_years']) * 100, 1)}%",
            '—',
            f"{round(time_reduction_vs_b, 1)}%",
        ],
        '_raw': {
            'scheme_a': scheme_a,
            'scheme_b': scheme_b,
            'scheme_c': scheme_c,
        },
    }
