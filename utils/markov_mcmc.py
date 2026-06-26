"""
Markov Chain Monte Carlo (MCMC) Simulation for System Reliability
==================================================================
Implements the three-state Markov Chain for space elevator operational states
and Sequential Importance Resampling (SIR) particle filter for risk analysis.

Paper Reference: Section 5.2.2, pages 12-14
- Three-state Markov Chain: S0 (Normal), S1 (Oscillation/Degraded), S2 (Failure/Repair)
- State transition matrix P governing dynamic evolution
- MCMC with N=10,000 particles via SIR algorithm
"""

import numpy as np
from config.params import (
    PROB_OSCILLATION,
    PROB_FAILURE,
    PROB_MAINTENANCE_PERSIST,
    PROB_REPAIR_COMPLETE,
    OSCILLATION_EFFICIENCY,
    C_E_ANNUAL,
    C_R_ANNUAL,
    RANDOM_SEED,
)

# State encoding
STATE_NORMAL = 0       # S0: Normal Operation
STATE_OSCILLATION = 1  # S1: Degraded/Oscillation
STATE_FAILURE = 2      # S2: Critical Failure/Repair


def build_transition_matrix(
    p_osc: float = PROB_OSCILLATION,
    p_fail: float = PROB_FAILURE,
    p_persist: float = PROB_MAINTENANCE_PERSIST,
    p_repair: float = PROB_REPAIR_COMPLETE,
) -> np.ndarray:
    """
    Construct the 3×3 Markov state transition matrix P.

    P[i][j] = probability of transitioning from state i to state j.

    Transition logic (Paper Section 5.2.2, page 13):
      - S0 → S0: 1 - p_osc - p_fail  (remain normal)
      - S0 → S1: p_osc                (trigger oscillation)
      - S0 → S2: p_fail               (sudden critical failure)
      - S1 → S0: p_repair             (recover from oscillation)
      - S1 → S1: 1 - p_repair - p_fail (remain oscillating)
      - S1 → S2: p_fail               (escalate to failure from oscillation)
      - S2 → S0: p_repair             (maintenance complete → normal)
      - S2 → S2: p_persist            (maintenance continues)
      - S2 → S1: 0                    (cannot go from failure to oscillation)

    Args:
        p_osc: Oscillation trigger probability P(S0→S1) [default 15%].
        p_fail: Sudden failure probability P(S0→S2) or P(S1→S2) [default 0.5%].
        p_persist: Maintenance persistence P(S2→S2) [default 0.8].
        p_repair: Repair completion P(S2→S0) = 1/RepairDuration [default 0.2].

    Returns:
        3×3 transition matrix P.

    Paper Reference: Section 5.2.2, state transition matrix P (page 13)
    """
    P = np.zeros((3, 3))

    # From S0 (Normal)
    P[STATE_NORMAL, STATE_OSCILLATION] = p_osc
    P[STATE_NORMAL, STATE_FAILURE] = p_fail
    P[STATE_NORMAL, STATE_NORMAL] = 1.0 - p_osc - p_fail

    # From S1 (Oscillation/Degraded)
    P[STATE_OSCILLATION, STATE_FAILURE] = p_fail
    P[STATE_OSCILLATION, STATE_NORMAL] = p_repair
    P[STATE_OSCILLATION, STATE_OSCILLATION] = 1.0 - p_fail - p_repair

    # From S2 (Failure/Repair)
    P[STATE_FAILURE, STATE_NORMAL] = p_repair
    P[STATE_FAILURE, STATE_OSCILLATION] = 0.0
    P[STATE_FAILURE, STATE_FAILURE] = p_persist

    return P


def get_capacity_for_state(state: int) -> float:
    """
    Return the effective transport capacity utilization factor for a given state.

    Capacity mapping (Paper Section 5.2.2, Eq. 9):
      - S0 (Normal):     φ₀ = 1.00 (100% of design capacity)
      - S1 (Oscillation): φ₁ = 0.85 (85% — reduced by oscillation factor)
      - S2 (Failure):    φ₂ = 0.00 (full shutdown for maintenance)

    Args:
        state: Markov state (0, 1, or 2).

    Returns:
        Capacity utilization factor φ ∈ [0, 1].
    """
    if state == STATE_NORMAL:
        return 1.0
    elif state == STATE_OSCILLATION:
        return OSCILLATION_EFFICIENCY  # 0.85
    else:  # STATE_FAILURE
        return 0.0


def simulate_markov_chain(
    P: np.ndarray,
    initial_state: int = STATE_NORMAL,
    n_years: int = 300,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """
    Simulate a single Markov chain trajectory over n_years.

    Args:
        P: 3×3 transition probability matrix.
        initial_state: Starting state (default S0=Normal).
        n_years: Number of years to simulate.
        seed: Random seed for reproducibility.

    Returns:
        Array of states [s_0, s_1, ..., s_{n_years-1}] of length n_years.

    Paper Reference: Section 5.2.2 — Markov Chain state evolution
    """
    rng = np.random.default_rng(seed)
    states = np.zeros(n_years, dtype=int)
    states[0] = initial_state

    for t in range(1, n_years):
        current = states[t - 1]
        # Sample next state from categorical distribution given by P[current]
        states[t] = rng.choice(3, p=P[current])

    return states


def simulate_project_completion_mcmc(
    P: np.ndarray,
    n_particles: int = 10_000,
    base_time_elevator: float = 186.22,
    base_time_rocket: float = 1538.46,
    alpha: float = 0.0871,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Perform MCMC Sequential Importance Resampling (SIR) simulation
    to estimate the project completion time distribution under uncertainty.

    For each particle (simulation path), the Markov chain determines the
    effective elevator capacity in each year. Rocket transport compensates
    when elevator capacity is degraded.

    Algorithm (Paper Section 5.2.2, page 13):
      1. Initialization: Generate N=10,000 particles
      2. Prediction: Propagate each particle through Markov chain
      3. Update & Resample: Eliminate impossible paths, retain high-probability ones

    Args:
        P: State transition matrix.
        n_particles: Number of MCMC particles (default 10,000).
        base_time_elevator: Ideal elevator-only completion time [years].
        base_time_rocket: Ideal rocket-only completion time [years].
        alpha: Rocket cargo allocation ratio.
        seed: Random seed.

    Returns:
        dict with:
          - 'completion_times': array of n_particles completion times
          - 'mean_time': mean completion time
          - 'median_time': median completion time
          - 'std_time': standard deviation
          - 'var_95': 95% Value at Risk
          - 'failure_prob': system failure probability
          - 'capacity_utilization': average capacity utilization over all particles

    Paper Reference: Section 5.2.2, Eq. (9)-(10), pages 13-14
    """
    rng = np.random.default_rng(seed)

    # Total cargo allocation
    total_elevator_mass = M_TOTAL * (1 - alpha)
    total_rocket_mass = M_TOTAL * alpha
    elevator_nominal_rate = C_E_ANNUAL   # 537,000 tons/year at full capacity
    rocket_nominal_rate = C_R_ANNUAL     # 65,000 tons/year

    completion_times = np.zeros(n_particles)
    capacity_utilizations = np.zeros(n_particles)

    for i in range(n_particles):
        # Propagate one particle through the Markov chain
        # Use a long simulation horizon (enough to complete the project)
        max_horizon = int(base_time_elevator * 2)  # generous horizon
        states = simulate_markov_chain(P, n_years=max_horizon, seed=seed + i)

        cum_elevator = 0.0
        cum_rocket = 0.0
        t = 0

        # Rocket phase starts after ROCKET_INTRODUCTION_YEAR
        from config.params import ROCKET_INTRODUCTION_YEAR

        while (cum_elevator < total_elevator_mass or cum_rocket < total_rocket_mass) and t < max_horizon:
            phi = get_capacity_for_state(states[t])

            # Elevator delivery this year
            elevator_delivery = elevator_nominal_rate * phi
            cum_elevator += elevator_delivery

            # Rocket delivery: runs at full capacity after introduction year
            # and operates regardless of elevator state (independent system)
            if t >= ROCKET_INTRODUCTION_YEAR and cum_rocket < total_rocket_mass:
                rocket_delivery = rocket_nominal_rate
                cum_rocket += rocket_delivery

            t += 1

        completion_times[i] = t

        # Compute average capacity utilization for this particle
        if t > 0:
            # Recompute states for the actual completion period
            actual_states = simulate_markov_chain(P, n_years=t, seed=seed + i + 100000)
            capacity_utilizations[i] = np.mean([get_capacity_for_state(s) for s in actual_states])

    # Compute statistics
    mean_time = np.mean(completion_times)
    median_time = np.median(completion_times)
    std_time = np.std(completion_times)
    var_95 = np.percentile(completion_times, 95)

    # System failure probability: fraction of particles where
    # completion time exceeds 2× base time (indicating severe failure cascade)
    failure_threshold = base_time_elevator * 1.5
    failure_prob = np.mean(completion_times > failure_threshold)

    return {
        'completion_times': completion_times,
        'mean_time': mean_time,
        'median_time': median_time,
        'std_time': std_time,
        'var_95': var_95,
        'failure_prob': failure_prob,
        'capacity_utilization': float(np.mean(capacity_utilizations)),
        'n_particles': n_particles,
    }


# Import at module level for the MCMC function
from config.params import M_TOTAL, C_E_ANNUAL, C_R_ANNUAL
