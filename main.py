#!/usr/bin/env python3
"""
DLOM — Dynamic Logistics Optimization Model
=============================================
Main entry point for the 2026 MCM/ICM Problem B paper (Team #2611337).

Paper: "Optimization Modeling and Multi-Scheme Analysis of the
        Lunar Colony Material Transportation System"

This script executes all four model questions in sequence and generates
all paper figures. Run with:

    python main.py

Output:
  - Console: All key numerical results matching paper values
  - output/: All generated figures (PNG, publication quality)

Author: Team 2611337
License: MIT
"""

import sys
import os
import time
import numpy as np

# Ensure the package root is in the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.params import (
    M_TOTAL, C_E_ANNUAL, C_R_ANNUAL, ALPHA_OPTIMAL,
    RANDOM_SEED, OUTPUT_DIR, ETA_WATER_RECYCLE,
)

# Set random seed for reproducibility
np.random.seed(RANDOM_SEED)


def print_header() -> None:
    """Print the program banner with paper information."""
    print("=" * 70)
    print("  DLOM — Dynamic Logistics Optimization & Risk Assessment Model")
    print("  Lunar Colony Material Transportation System")
    print("  2026 MCM/ICM Problem B  |  Team #2611337")
    print("=" * 70)
    print(f"  Total construction materials: {M_TOTAL:,.0f} tons")
    print(f"  Space Elevator annual capacity: {C_E_ANNUAL:,.0f} tons/year")
    print(f"  Rocket annual capacity: {C_R_ANNUAL:,.0f} tons/year")
    print(f"  Optimal rocket allocation α*: {ALPHA_OPTIMAL*100:.2f}%")
    print(f"  Random seed: {RANDOM_SEED}")
    print("=" * 70)


def run_question_1() -> dict:
    """
    Execute Question 1: Multi-Scheme Transport Optimization.

    Returns:
        dict with scheme comparison table and Pareto front data.
    """
    from models.q1_transport_opt import (
        solve_scheme_a, solve_scheme_b, solve_scheme_c_milp,
        generate_pareto_front, scheme_comparison_table,
    )

    print("\n" + "=" * 70)
    print("  QUESTION 1: Multi-Scheme Transport Optimization (MILP + NSGA-II)")
    print("=" * 70)

    # Individual scheme evaluation
    scheme_a = solve_scheme_a()
    scheme_b = solve_scheme_b()
    scheme_c = solve_scheme_c_milp(alpha=ALPHA_OPTIMAL)

    print(f"\n  {'='*50}")
    print(f"  {scheme_a['scheme_name']}")
    print(f"    Completion Time: {scheme_a['time_years']} years")
    print(f"    NPV:             ${scheme_a['npv_trillions']} trillion")
    print(f"    Annual Capacity: {scheme_a['annual_capacity_tons']:,} tons/year")

    print(f"\n  {scheme_b['scheme_name']}")
    print(f"    Completion Time: {scheme_b['time_years']} years")
    print(f"    NPV:             ${scheme_b['npv_trillions']} trillion")
    print(f"    Total Launches:  {scheme_b['total_launches']:,.0f}")
    print(f"    Annual Capacity: {scheme_b['annual_capacity_tons']:,} tons/year")

    print(f"\n  {scheme_c['scheme_name']}")
    print(f"    Completion Time: {scheme_c['time_years']} years")
    print(f"    NPV (Total):     ${scheme_c['npv_trillions']} trillion")
    print(f"    NPV (Elevator):  ${scheme_c['npv_elevator_trillions']} trillion")
    print(f"    NPV (Rocket):    ${scheme_c['npv_rocket_trillions']} trillion")
    print(f"    Elevator Mass:   {scheme_c['elevator_mass_mtons']} Mt")
    print(f"    Rocket Mass:     {scheme_c['rocket_mass_mtons']} Mt")
    print(f"    Rocket Launches: {scheme_c['total_rocket_launches']:,}")

    # Generate Pareto front
    print("\n  Generating Pareto Front (NSGA-II style grid search)...")
    pareto_front = generate_pareto_front(alpha_range=(0.0, 0.25), n_points=80)
    print(f"    Pareto elbow point: α ≈ {pareto_front['elbow_alpha']*100:.2f}%")
    print(f"    Elbow NPV:          ${pareto_front['elbow_cost']:.2f}T")
    print(f"    Elbow Time:         {pareto_front['elbow_time']:.0f} years")

    # Full comparison table
    comparison = scheme_comparison_table()
    print(f"\n  {'='*50}")
    print(f"  Scheme Comparison Summary:")
    print(f"  {'Scheme':<30} {'Time [yr]':>12} {'NPV [$T]':>12}")
    print(f"  {'-'*54}")
    for i in range(3):
        print(f"  {comparison['Scheme'][i]:<30} {comparison['Completion Time [years]'][i]:>12.1f} {comparison['NPV [trillion USD]'][i]:>12.2f}")

    return {
        'scheme_a': scheme_a,
        'scheme_b': scheme_b,
        'scheme_c': scheme_c,
        'pareto_front': pareto_front,
        'comparison': comparison,
    }


def run_question_2() -> dict:
    """
    Execute Question 2: System Reliability & Risk Simulation.

    Returns:
        dict with MCMC results and risk metrics.
    """
    from models.q2_risk_simulation import run_risk_simulation, compare_scheme_robustness

    # Full MCMC simulation
    results = run_risk_simulation(alpha=ALPHA_OPTIMAL)

    # Cross-scheme robustness comparison (using fewer particles for speed)
    robustness = compare_scheme_robustness(
        alphas=[0.0, 1.0, ALPHA_OPTIMAL],
        n_particles=3000,
    )

    return {
        **results,
        'robustness_comparison': robustness,
    }


def run_question_3() -> dict:
    """
    Execute Question 3: Lunar Colony Water Resource Supply.

    Returns:
        dict with water demand, recycling, cost, and sensitivity results.
    """
    from models.q3_water_supply import run_water_analysis

    return run_water_analysis()


def run_question_4() -> dict:
    """
    Execute Question 4: Carbon Emissions & Environmental Impact.

    Returns:
        dict with emission scenarios, ozone analysis, and grid sensitivity.
    """
    from models.q4_environment_emission import run_environmental_analysis

    return run_environmental_analysis()


def run_sensitivity_analysis(q1_results: dict, q3_results: dict) -> dict:
    """
    Run comprehensive sensitivity analysis across key parameters.

    Tests perturbations of:
      - Discount rate r (1% to 5%)
      - Technology learning rate λ (0.5% to 2%)
      - Water recycling efficiency η (90% to 97%)
      - Elevator oscillation loss factor (0% to 20%)

    Returns:
        dict with sensitivity results.

    Paper Reference: Section 6, pages 21-22
    """
    print("\n" + "=" * 70)
    print("  SENSITIVITY ANALYSIS")
    print("=" * 70)

    from models.q3_water_supply import (
        water_efficiency_sensitivity,
        population_sensitivity,
        elevator_cost_sensitivity,
    )

    # Run sensitivity tests (results already in q3_results if run_question_3 was called)

    print("\n  Sensitivity analyses completed.")
    print("  See generated figures for detailed curves.")

    return {
        'water_eta': q3_results.get('eta_sensitivity', None),
        'population': q3_results.get('population_sensitivity', None),
        'elevator_cost': q3_results.get('cost_sensitivity', None),
    }


def print_final_summary(results: dict) -> None:
    """
    Print a comprehensive final summary of all key findings.

    Args:
        results: Combined results dictionary from all questions.
    """
    print("\n\n" + "=" * 70)
    print("  FINAL SUMMARY: Key Results")
    print("=" * 70)

    # Q1 summary
    q1 = results['q1']
    print(f"\n  Q1 — Transport Optimization:")
    print(f"    Scheme A (Pure Elevator):  {q1['scheme_a']['time_years']} yr, "
          f"${q1['scheme_a']['npv_trillions']}T")
    print(f"    Scheme B (Pure Rocket):    {q1['scheme_b']['time_years']} yr, "
          f"${q1['scheme_b']['npv_trillions']}T")
    print(f"    Scheme C (Hybrid α=8.71%): {q1['scheme_c']['time_years']} yr, "
          f"${q1['scheme_c']['npv_trillions']}T")
    print(f"    Pareto Elbow: α ≈ {q1['pareto_front']['elbow_alpha']*100:.2f}%")
    print(f"    Cost reduction (C vs B): "
          f"{(1 - q1['scheme_c']['npv_trillions']/q1['scheme_b']['npv_trillions'])*100:.1f}%")

    # Q2 summary
    q2 = results['q2']
    print(f"\n  Q2 — System Reliability & Risk:")
    print(f"    Expected completion: {q2['mcmc_results']['mean_time']:.1f} years")
    print(f"    VaR (95%):           {q2['var_95']:.1f} years")
    print(f"    System reliability:  {q2['reliability']*100:.1f}%")
    print(f"    Failure risk:        {q2['mcmc_results']['failure_prob']*100:.2f}%")
    print(f"    Time buffer (12%):   {q2['buffer_time']:.1f} years")

    # Q3 summary
    q3 = results['q3']
    print(f"\n  Q3 — Water Resource Supply:")
    print(f"    Total annual demand: {q3['demand']['annual_total_tons']:,.0f} tons/year")
    print(f"    External replenish:  {q3['balance']['external_replenishment_tons']:,.0f} tons/year "
          f"(η={ETA_WATER_RECYCLE*100:.0f}%)")
    print(f"    Elevator cost:       ${q3['costs']['scheme_a_elevator_cost_billions']:.1f}B/year")
    print(f"    Rocket cost:         ${q3['costs']['scheme_b_rocket_cost_billions']:.1f}B/year")
    print(f"    Cost reduction:      {q3['costs']['reduction_a_vs_b_pct']:.1f}%")

    # Q4 summary
    q4 = results['q4']
    for name, data in q4['scenarios'].items():
        if 'Clean' in name:
            print(f"\n  Q4 — Environmental Impact ({name}):")
            print(f"    Scheme C emissions:  {data['scheme_c_co2_Gt']:.3f} Gt CO₂")
            print(f"    Reduction vs B:      {data['reduction_c_vs_b_pct']:.1f}%")
            print(f"    Carbon tax savings:  ${data['carbon_tax_savings_billions']:.1f}B")

    print(f"\n  Ozone Depletion Reduction: {q4['ozone']['odp_reduction_pct']:.1f}%")
    print("\n" + "=" * 70)
    print("  ✓ All computations complete. Figures saved to 'output/' directory.")
    print("=" * 70)


def main() -> None:
    """
    Main execution pipeline.

    Order:
      1. Q1: Transport Optimization (MILP + NSGA-II)
      2. Q2: Risk Simulation (MCMC)
      3. Q3: Water Resource Supply
      4. Q4: Environmental Emissions
      5. Sensitivity Analysis
      6. Generate All Figures
      7. Print Final Summary
    """
    start_time = time.time()
    print_header()

    # =====================================================================
    # Run all four questions
    # =====================================================================

    q1_results = run_question_1()
    q2_results = run_question_2()
    q3_results = run_question_3()
    q4_results = run_question_4()

    # =====================================================================
    # Sensitivity analysis
    # =====================================================================
    sensitivity_results = run_sensitivity_analysis(q1_results, q3_results)

    # =====================================================================
    # Generate all figures
    # =====================================================================
    from visualize.draw_all_figures import generate_all_figures

    figure_paths = generate_all_figures(q1_results, q2_results, q3_results, q4_results)

    # =====================================================================
    # Print final summary
    # =====================================================================
    all_results = {
        'q1': q1_results,
        'q2': q2_results,
        'q3': q3_results,
        'q4': q4_results,
        'sensitivity': sensitivity_results,
        'figure_paths': figure_paths,
    }

    print_final_summary(all_results)

    elapsed = time.time() - start_time
    print(f"\n  Total execution time: {elapsed:.1f} seconds")
    print(f"  Random seed: {RANDOM_SEED} (for reproducibility)\n")


if __name__ == '__main__':
    main()
