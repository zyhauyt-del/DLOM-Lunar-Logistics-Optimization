"""
Question 2: System Reliability & Risk Simulation (MCMC)
=========================================================
Evaluates the robustness of the lunar logistics system under non-ideal
operating conditions using three-state Markov Chain Monte Carlo simulation.

Key Features:
  - Three-state Markov Chain: S0 (Normal), S1 (Oscillation), S2 (Failure/Repair)
  - Sequential Importance Resampling (SIR) with 10,000 particles
  - Value at Risk (VaR) at 95% confidence level
  - Project duration probability density distribution
  - System failure risk quantification

Paper Reference: Section 5.2, pages 11-15
Key Results:
  - Expected completion time: ~199.4 years
  - VaR_95: ~213.0 years
  - System failure risk: 0.8%
  - System reliability: 99.2%
  - Recommended time buffer: 12%
"""

import numpy as np
from config.params import (
    NUM_MCMC_PARTICLES,
    VAR_CONFIDENCE,
    TIME_BUFFER_RATIO,
    C_E_ANNUAL,
    C_R_ANNUAL,
    M_TOTAL,
    RANDOM_SEED,
    ALPHA_OPTIMAL,
    ROCKET_INTRODUCTION_YEAR,
    PROB_OSCILLATION,
    PROB_FAILURE,
    PROB_MAINTENANCE_PERSIST,
    PROB_REPAIR_COMPLETE,
    OSCILLATION_EFFICIENCY,
)
from utils.markov_mcmc import (
    build_transition_matrix,
    get_capacity_for_state,
    simulate_markov_chain,
    simulate_project_completion_mcmc,
)
from utils.risk_metrics import (
    compute_var,
    compute_cvar,
    compute_system_reliability,
    compute_pdf_histogram,
    risk_summary_table,
)


def run_risk_simulation(
    alpha: float = ALPHA_OPTIMAL,
    n_particles: int = NUM_MCMC_PARTICLES,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Execute the full MCMC risk simulation for the hybrid transport scheme.

    Steps (Paper Section 5.2.2):
      1. Build the 3×3 Markov transition matrix P
      2. Run SIR with N=10,000 particles
      3. Compute completion time distribution
      4. Calculate VaR_95 and system reliability
      5. Generate PDF histogram data

    Args:
        alpha: Rocket cargo allocation ratio (default 8.71%).
        n_particles: Number of MCMC particles (default 10,000).
        seed: Random seed for reproducibility.

    Returns:
        dict with full simulation results.

    Paper Reference: Section 5.2.2, pages 12-14
    """
    print("\n" + "="*60)
    print("  Q2: System Reliability & Risk Simulation (MCMC)")
    print("="*60)

    # Step 1: Build transition matrix (Paper Section 5.2.2, page 13)
    P = build_transition_matrix(
        p_osc=PROB_OSCILLATION,
        p_fail=PROB_FAILURE,
        p_persist=PROB_MAINTENANCE_PERSIST,
        p_repair=PROB_REPAIR_COMPLETE,
    )

    print(f"\n  Markov Transition Matrix P:")
    print(f"    From S0 (Normal):     → S0={P[0,0]:.3f}, S1={P[0,1]:.3f}, S2={P[0,2]:.3f}")
    print(f"    From S1 (Oscillation):→ S0={P[1,0]:.3f}, S1={P[1,1]:.3f}, S2={P[1,2]:.3f}")
    print(f"    From S2 (Failure):    → S0={P[2,0]:.3f}, S1={P[2,1]:.3f}, S2={P[2,2]:.3f}")

    # Step 2-3: Run MCMC SIR simulation
    print(f"\n  Running MCMC with N={n_particles} particles...")
    mcmc_results = simulate_project_completion_mcmc(
        P=P,
        n_particles=n_particles,
        alpha=alpha,
        seed=seed,
    )

    # Step 4: Compute risk metrics
    risk_summary = risk_summary_table(mcmc_results)
    var_95 = compute_var(mcmc_results['completion_times'], VAR_CONFIDENCE)
    cvar_95 = compute_cvar(mcmc_results['completion_times'], VAR_CONFIDENCE)
    reliability = compute_system_reliability(mcmc_results['failure_prob'])

    # Step 5: PDF histogram for plotting
    pdf_data = compute_pdf_histogram(mcmc_results['completion_times'], n_bins=50)

    # Compute buffer recommendation
    buffer_time = mcmc_results['mean_time'] * TIME_BUFFER_RATIO
    buffered_time = mcmc_results['mean_time'] + buffer_time

    print(f"\n  Risk Simulation Results:")
    print(f"    Expected completion time:  {risk_summary['Expected completion time [years]']} years")
    print(f"    Median completion time:    {risk_summary['Median completion time [years]']} years")
    print(f"    Std deviation:             {risk_summary['Std deviation [years]']} years")
    print(f"    VaR (95% confidence):      {var_95:.1f} years")
    print(f"    CVaR (95% confidence):     {cvar_95:.1f} years")
    print(f"    System failure risk:       {mcmc_results['failure_prob']*100:.2f}%")
    print(f"    System reliability:        {reliability*100:.2f}%")
    print(f"    Recommended time buffer:   {TIME_BUFFER_RATIO*100:.0f}% ({buffer_time:.1f} years)")
    print(f"    Buffered completion time:  {buffered_time:.1f} years")

    return {
        'P': P,
        'mcmc_results': mcmc_results,
        'risk_summary': risk_summary,
        'var_95': var_95,
        'cvar_95': cvar_95,
        'reliability': reliability,
        'pdf_data': pdf_data,
        'buffer_time': buffer_time,
        'buffered_time': buffered_time,
    }


def compare_scheme_robustness(
    alphas: list = [0.0, 1.0, ALPHA_OPTIMAL],
    n_particles: int = 3000,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Compare the robustness of different schemes under risk simulation.

    Scheme A (α=0): Pure elevator — vulnerable to oscillation/failure
    Scheme B (α=1): Pure rocket — independent of elevator risks
    Scheme C (α=8.71%): Hybrid — dual-channel resilience

    Args:
        alphas: List of α values to compare.
        n_particles: Particles per simulation (reduced for speed).
        seed: Random seed.

    Returns:
        dict mapping scheme name to risk metrics.

    Paper Reference: Section 5.2.3, page 14-15
    """
    print("\n  Comparing Robustness Across Schemes...")
    P = build_transition_matrix()

    results = {}
    scheme_names = {
        0.0: 'Scheme A: Pure Elevator',
        1.0: 'Scheme B: Pure Rocket',
        ALPHA_OPTIMAL: 'Scheme C: Hybrid (α=8.71%)',
    }

    for alpha in alphas:
        name = scheme_names.get(alpha, f'Scheme (α={alpha:.3f})')
        mcmc = simulate_project_completion_mcmc(
            P=P, n_particles=n_particles, alpha=alpha, seed=seed
        )
        summary = risk_summary_table(mcmc)
        results[name] = {
            'mean_time': mcmc['mean_time'],
            'var_95': compute_var(mcmc['completion_times']),
            'failure_prob': mcmc['failure_prob'],
            'reliability': compute_system_reliability(mcmc['failure_prob']),
        }
        print(f"    {name}: reliability={results[name]['reliability']*100:.1f}%, "
              f"VaR_95={results[name]['var_95']:.1f}yr")

    # Compute robustness ratio (Scheme C vs Scheme A)
    if 0.0 in alphas and ALPHA_OPTIMAL in alphas:
        ratio = results[scheme_names[ALPHA_OPTIMAL]]['reliability'] / max(
            results[scheme_names[0.0]]['reliability'], 1e-6
        )
        print(f"    Robustness ratio (C/A): {ratio:.1f}×")

    return results
