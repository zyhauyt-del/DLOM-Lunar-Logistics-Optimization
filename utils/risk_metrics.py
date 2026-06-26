"""
Risk Metrics — Value at Risk (VaR) and System Reliability
===========================================================
Computes probabilistic risk metrics from MCMC simulation output.

Paper Reference: Section 5.2.2, Eq. (10), page 14
- VaR: 95th percentile of completion time distribution
- System reliability: probability of continuous operation
- Tail risk quantification for "black swan" events
"""

import numpy as np
from config.params import VAR_CONFIDENCE


def compute_var(
    data: np.ndarray,
    confidence: float = VAR_CONFIDENCE,
) -> float:
    """
    Compute Value at Risk (VaR) at the specified confidence level.

    VaR_α = inf{x : P(X ≤ x) ≥ α}

    For project completion time, VaR_95 represents the completion time
    that will not be exceeded with 95% probability.

    Args:
        data: Array of simulation outcomes (e.g., completion times).
        confidence: Confidence level α (default 0.95 for 95% VaR).

    Returns:
        VaR value at the specified confidence level.

    Paper Reference: Section 5.2.2, Eq. (10)
    """
    return float(np.percentile(data, confidence * 100))


def compute_cvar(
    data: np.ndarray,
    confidence: float = VAR_CONFIDENCE,
) -> float:
    """
    Compute Conditional Value at Risk (CVaR / Expected Shortfall).

    CVaR_α = E[X | X ≥ VaR_α]

    Represents the expected completion time in the worst (1-α)% of scenarios.

    Args:
        data: Array of simulation outcomes.
        confidence: Confidence level α.

    Returns:
        CVaR value.
    """
    var = compute_var(data, confidence)
    tail = data[data >= var]
    if len(tail) == 0:
        return var
    return float(np.mean(tail))


def compute_system_reliability(
    failure_prob: float,
) -> float:
    """
    Compute system reliability from failure probability.

    Reliability = 1 - P(system failure)

    Args:
        failure_prob: Probability of system failure.

    Returns:
        System reliability as a fraction in [0, 1].

    Paper Reference: Section 5.2.2 — System reliability
    """
    return 1.0 - failure_prob


def compute_pdf_histogram(
    data: np.ndarray,
    n_bins: int = 50,
) -> dict:
    """
    Compute probability density histogram for plotting.

    Args:
        data: Simulation outcome array.
        n_bins: Number of histogram bins.

    Returns:
        dict with 'bin_centers', 'density', 'bin_edges', 'counts'.
    """
    counts, bin_edges = np.histogram(data, bins=n_bins, density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    return {
        'bin_centers': bin_centers,
        'density': counts,
        'bin_edges': bin_edges,
        'counts': counts * len(data) * (bin_edges[1] - bin_edges[0]),
    }


def risk_summary_table(mcmc_results: dict) -> dict:
    """
    Generate a comprehensive risk summary table from MCMC results.

    Args:
        mcmc_results: Output dictionary from simulate_project_completion_mcmc().

    Returns:
        Dictionary with formatted risk metrics.
    """
    times = mcmc_results['completion_times']
    var_95 = compute_var(times, 0.95)
    cvar_95 = compute_cvar(times, 0.95)
    reliability = compute_system_reliability(mcmc_results['failure_prob'])

    return {
        'Expected completion time [years]': round(mcmc_results['mean_time'], 1),
        'Median completion time [years]': round(mcmc_results['median_time'], 1),
        'Std deviation [years]': round(mcmc_results['std_time'], 1),
        'VaR_95 [years]': round(var_95, 1),
        'CVaR_95 [years]': round(cvar_95, 1),
        'System failure probability': round(mcmc_results['failure_prob'], 4),
        'System reliability': round(reliability, 4),
        'Avg capacity utilization': round(mcmc_results['capacity_utilization'], 4),
        'n_particles': mcmc_results['n_particles'],
    }
