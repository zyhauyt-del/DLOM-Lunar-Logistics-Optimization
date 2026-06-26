"""
Question 4: Carbon Emissions & Environmental Impact Assessment
================================================================
Quantifies the greenhouse gas (GHG) emissions and stratospheric ozone
depletion potential of three transportation schemes, integrating
environmental costs into the DLOM multi-objective optimization framework.

Key Features:
  - Rocket RP-1 direct CO₂ emission model (stoichiometric combustion)
  - Space elevator indirect electricity-based emission model
  - Two grid scenarios: Traditional (0.5 kgCO₂/kWh) vs Clean (0.05 kgCO₂/kWh)
  - Stratospheric ozone depletion via catalytic NOₓ cycles & black carbon
  - Carbon tax monetization and environmental cost savings

Paper Reference: Section 5.4, pages 18-21
Key Results:
  - Scheme C life-cycle emissions: 0.088 Gt CO₂
  - Emission reduction vs Scheme B: 91.3%
  - Carbon tax savings: $46.1 billion
  - Grid emission factor threshold for Pareto optimality: EF ≤ 0.4
"""

import numpy as np
from config.params import (
    M_TOTAL,
    ROCKET_PAYLOAD_MEAN,
    CO2_PER_LAUNCH_KG,
    CO2_PER_LAUNCH_TONS,
    ELEVATOR_SPECIFIC_ENERGY_KWH_PER_KG,
    GRID_EMISSION_FACTOR_TRADITIONAL,
    GRID_EMISSION_FACTOR_CLEAN,
    GRID_EMISSION_THRESHOLD,
    CARBON_TAX_RATE,
    ODP_PER_LAUNCH,
    ALPHA_OPTIMAL,
    ROCKET_LAUNCHES_SCHEME_B,
    ROCKET_LAUNCHES_OPTIMAL,
    ROCKET_MASS_OPTIMAL,
    ELEVATOR_MASS_OPTIMAL,
    ENERGY_CONVERSION_EFFICIENCY,
    GRAV_POTENTIAL_ENERGY_MJ_PER_KG,
)


# =========================================================================
# Rocket Direct Emission Model (Section 5.4.2, Eq. 11)
# =========================================================================

def rocket_direct_co2(
    n_launches: float,
) -> dict:
    """
    Compute direct CO₂ emissions from RP-1/LOX rocket launches.

    Based on the stoichiometric combustion of RP-1 kerosene:
      2C₁₂H₂₆ + 37O₂ → 24CO₂ + 26H₂O  (simplified)

    Emission factor per launch: 1.26 × 10⁶ kg CO₂ (Paper Eq. 11)

    Args:
        n_launches: Total number of rocket launches.

    Returns:
        dict with emission metrics.

    Paper Reference: Section 5.4.2, Eq. (11), page 18
    """
    total_co2_kg = n_launches * CO2_PER_LAUNCH_KG
    total_co2_tons = n_launches * CO2_PER_LAUNCH_TONS
    total_co2_Gt = total_co2_tons / 1e9  # Gigatons

    # Ozone depletion potential (proportional to launches)
    # Paper Eq. (12): ODP ∝ N
    odp_cumulative = n_launches * ODP_PER_LAUNCH

    return {
        'n_launches': n_launches,
        'co2_total_kg': total_co2_kg,
        'co2_total_tons': total_co2_tons,
        'co2_total_Gt': total_co2_Gt,
        'co2_per_launch_kg': CO2_PER_LAUNCH_KG,
        'odp_cumulative': odp_cumulative,
    }


# =========================================================================
# Space Elevator Indirect Emission Model (Section 5.4.2)
# =========================================================================

def elevator_indirect_co2(
    mass_transported_tons: float,
    grid_emission_factor: float = GRID_EMISSION_FACTOR_TRADITIONAL,
) -> dict:
    """
    Compute indirect CO₂ emissions from space elevator electricity consumption.

    The elevator's carbon footprint comes from the electricity required to
    lift cargo to GEO. Key parameters:
      - Gravitational potential energy ΔU ≈ 53.1 MJ/kg
      - System conversion efficiency η = 60%
      - Specific energy consumption ω_se = 53.1 / 3.6 / 0.6 ≈ 24.6 kWh/kg

    CO₂_elevator = mass × ω_se × EF_grid

    Args:
        mass_transported_tons: Total mass transported by elevator [tons].
        grid_emission_factor: kg CO₂ per kWh (0.5 traditional, 0.05 clean).

    Returns:
        dict with emission metrics.

    Paper Reference: Section 5.4.2, pages 18-19
    """
    mass_kg = mass_transported_tons * 1000  # Convert to kg

    # Total energy consumption [kWh]
    energy_kWh = mass_kg * ELEVATOR_SPECIFIC_ENERGY_KWH_PER_KG

    # CO₂ emissions [kg]
    co2_kg = energy_kWh * grid_emission_factor
    co2_tons = co2_kg / 1000
    co2_Gt = co2_tons / 1e9

    return {
        'mass_tons': mass_transported_tons,
        'energy_TWh': energy_kWh / 1e9,  # Terawatt-hours
        'grid_emission_factor': grid_emission_factor,
        'co2_total_kg': co2_kg,
        'co2_total_tons': co2_tons,
        'co2_total_Gt': co2_Gt,
    }


# =========================================================================
# Hybrid Scheme Weighted Emissions (Section 5.4.2, Eq. 13-14)
# =========================================================================

def compute_hybrid_emissions(
    alpha: float = ALPHA_OPTIMAL,
    grid_ef: float = GRID_EMISSION_FACTOR_TRADITIONAL,
) -> dict:
    """
    Compute the total weighted emissions for the hybrid Scheme C.

    TEC = Direct_rocket + Indirect_elevator

    TEC(α) = α × M_total / m_payload × CO₂_per_launch
              + (1-α) × M_total × ω_se × EF_grid   … Eq. (13-14)

    Args:
        alpha: Rocket cargo allocation ratio.
        grid_ef: Grid emission factor [kgCO₂/kWh].

    Returns:
        dict with comprehensive emission breakdown.

    Paper Reference: Section 5.4.2, Eq. (13)-(14), pages 19-20
    """
    # Direct rocket emissions
    rocket_launches = M_TOTAL * alpha / ROCKET_PAYLOAD_MEAN
    rocket_emissions = rocket_direct_co2(rocket_launches)

    # Indirect elevator emissions
    elevator_mass = M_TOTAL * (1 - alpha)
    elevator_emissions = elevator_indirect_co2(elevator_mass, grid_ef)

    # Total combined
    total_co2_tons = rocket_emissions['co2_total_tons'] + elevator_emissions['co2_total_tons']
    total_co2_Gt = total_co2_tons / 1e9

    return {
        'alpha': alpha,
        'grid_ef': grid_ef,
        'rocket_launches': rocket_launches,
        'elevator_mass_tons': elevator_mass,
        'rocket_co2_Gt': rocket_emissions['co2_total_Gt'],
        'elevator_co2_Gt': elevator_emissions['co2_total_Gt'],
        'total_co2_Gt': total_co2_Gt,
        'rocket_emissions': rocket_emissions,
        'elevator_emissions': elevator_emissions,
    }


# =========================================================================
# Scenario Comparison (Section 5.4.2)
# =========================================================================

def compare_emission_scenarios() -> dict:
    """
    Compare emissions across all three schemes under two grid scenarios.

    Scenario 1: Traditional power grid (EF = 0.5 kgCO₂/kWh)
    Scenario 2: Clean energy (EF = 0.05 kgCO₂/kWh)

    Returns:
        dict with scenario comparison.

    Paper Reference: Section 5.4.2, pages 19-20
    """
    results = {}

    # Scheme B: Pure Rocket (baseline)
    scheme_b = rocket_direct_co2(ROCKET_LAUNCHES_SCHEME_B)

    for scenario_name, grid_ef in [
        ('Traditional Grid (0.5 kgCO₂/kWh)', GRID_EMISSION_FACTOR_TRADITIONAL),
        ('Clean Energy (0.05 kgCO₂/kWh)', GRID_EMISSION_FACTOR_CLEAN),
    ]:
        # Scheme A: Pure Elevator
        scheme_a = elevator_indirect_co2(M_TOTAL, grid_ef)

        # Scheme C: Hybrid at α = 8.71%
        scheme_c = compute_hybrid_emissions(ALPHA_OPTIMAL, grid_ef)

        # Emission reductions vs Scheme B
        reduction_a = (1 - scheme_a['co2_total_Gt'] / scheme_b['co2_total_Gt']) * 100
        reduction_c = (1 - scheme_c['total_co2_Gt'] / scheme_b['co2_total_Gt']) * 100

        # Carbon tax calculation
        carbon_tax_b = scheme_b['co2_total_tons'] * CARBON_TAX_RATE
        carbon_tax_c = scheme_c['total_co2_Gt'] * 1e9 * CARBON_TAX_RATE
        carbon_tax_savings = carbon_tax_b - carbon_tax_c

        results[scenario_name] = {
            'scheme_a_co2_Gt': scheme_a['co2_total_Gt'],
            'scheme_b_co2_Gt': scheme_b['co2_total_Gt'],
            'scheme_c_co2_Gt': scheme_c['total_co2_Gt'],
            'reduction_a_vs_b_pct': reduction_a,
            'reduction_c_vs_b_pct': reduction_c,
            'carbon_tax_b_billions': carbon_tax_b / 1e9,
            'carbon_tax_c_billions': carbon_tax_c / 1e9,
            'carbon_tax_savings_billions': carbon_tax_savings / 1e9,
            'grid_ef': grid_ef,
            '_scheme_a': scheme_a,
            '_scheme_b': scheme_b,
            '_scheme_c': scheme_c,
        }

    return results


# =========================================================================
# Grid Emission Factor Sensitivity (Section 5.4.2)
# =========================================================================

def grid_emission_sensitivity(
    ef_range: tuple = (0.0, 0.6),
    n_points: int = 50,
) -> dict:
    """
    Analyze sensitivity of hybrid scheme emissions to grid emission factor EF.

    Key insight (Paper): For Scheme C to be Pareto optimal in the environmental
    dimension, EF must satisfy EF ≤ 0.4 kgCO₂/kWh.

    Args:
        ef_range: (min, max) emission factor range.
        n_points: Number of sample points.

    Returns:
        dict with sensitivity curves.

    Paper Reference: Section 5.4.2, page 19-20
    """
    efs = np.linspace(ef_range[0], ef_range[1], n_points)
    total_emissions = np.zeros(n_points)
    elevator_emissions = np.zeros(n_points)
    rocket_emissions = np.zeros(n_points)

    for i, ef in enumerate(efs):
        result = compute_hybrid_emissions(ALPHA_OPTIMAL, ef)
        total_emissions[i] = result['total_co2_Gt']
        elevator_emissions[i] = result['elevator_co2_Gt']
        rocket_emissions[i] = result['rocket_co2_Gt']

    # Find where elevator emissions exceed rocket emissions (crossover point)
    crossover_idx = None
    for i in range(n_points):
        if elevator_emissions[i] > rocket_emissions[i]:
            crossover_idx = i
            break

    return {
        'ef_values': efs,
        'total_Gt': total_emissions,
        'elevator_Gt': elevator_emissions,
        'rocket_Gt': rocket_emissions,
        'threshold_ef': GRID_EMISSION_THRESHOLD,
        'crossover_ef': efs[crossover_idx] if crossover_idx else None,
    }


# =========================================================================
# Ozone Depletion Analysis (Section 5.4.2, Eq. 12)
# =========================================================================

def ozone_depletion_analysis() -> dict:
    """
    Analyze stratospheric ozone depletion from rocket launches.

    Two mechanisms (Paper Section 5.4.2, page 19):
      1. NOₓ Catalytic Cycle: 2O₃ + 2NO → 3O₂ + 2NO (net reaction)
      2. Black Carbon Thermal Effect: BC particles absorb solar radiation,
         heating the stratosphere and altering local reaction rates

    ODP_cumulative ∝ N_launches (Eq. 12)

    Returns:
        dict with ODP comparison across schemes.
    """
    # ODP proportional to launch count
    scheme_b_odp = ROCKET_LAUNCHES_SCHEME_B * ODP_PER_LAUNCH
    scheme_c_odp = ROCKET_LAUNCHES_OPTIMAL * ODP_PER_LAUNCH

    # Reduction
    odp_reduction = (1 - scheme_c_odp / scheme_b_odp) * 100

    return {
        'scheme_b_launches': ROCKET_LAUNCHES_SCHEME_B,
        'scheme_c_launches': ROCKET_LAUNCHES_OPTIMAL,
        'scheme_b_odp': scheme_b_odp,
        'scheme_c_odp': scheme_c_odp,
        'odp_reduction_pct': odp_reduction,
        'odp_per_launch': ODP_PER_LAUNCH,
    }


# =========================================================================
# Main Q4 Analysis
# =========================================================================

def run_environmental_analysis() -> dict:
    """
    Execute the full Q4 environmental impact assessment.

    Returns:
        dict with all Q4 results.

    Paper Reference: Section 5.4
    """
    print("\n" + "="*60)
    print("  Q4: Carbon Emissions & Environmental Impact Assessment")
    print("="*60)

    # Rocket direct emissions
    scheme_b_emissions = rocket_direct_co2(ROCKET_LAUNCHES_SCHEME_B)
    print(f"\n  Rocket Direct Emissions (Scheme B -- Pure Rocket):")
    print(f"    Total launches:    {ROCKET_LAUNCHES_SCHEME_B:,.0f}")
    print(f"    CO2 per launch:    {CO2_PER_LAUNCH_TONS:,.0f} tons")
    print(f"    Total CO2:         {scheme_b_emissions['co2_total_Gt']:.3f} Gt")

    # Scenario comparison
    scenarios = compare_emission_scenarios()

    print(f"\n  Emission Scenario Comparison:")
    for name, data in scenarios.items():
        is_pareto = data['grid_ef'] <= GRID_EMISSION_THRESHOLD
        print(f"\n  {name}:")
        print(f"    Scheme A (Elevator):  {data['scheme_a_co2_Gt']:.3f} Gt CO₂")
        print(f"    Scheme B (Rocket):    {data['scheme_b_co2_Gt']:.3f} Gt CO₂")
        print(f"    Scheme C (Hybrid):    {data['scheme_c_co2_Gt']:.3f} Gt CO₂")
        print(f"    Reduction (C vs B):   {data['reduction_c_vs_b_pct']:.1f}%")
        print(f"    Carbon tax savings:   ${data['carbon_tax_savings_billions']:.1f}B")
        print(f"    Pareto optimal env?:  {'Yes' if is_pareto else 'No — EF > 0.4'}")

    # Ozone depletion
    ozone = ozone_depletion_analysis()
    print(f"\n  Stratospheric Ozone Depletion:")
    print(f"    Scheme B ODP:  {ozone['scheme_b_odp']:,.0f} units")
    print(f"    Scheme C ODP:  {ozone['scheme_c_odp']:,.0f} units")
    print(f"    ODP reduction: {ozone['odp_reduction_pct']:.1f}%")

    # Grid sensitivity
    grid_sens = grid_emission_sensitivity()
    print(f"\n  Grid Emission Factor Sensitivity:")
    print(f"    Pareto threshold: EF ≤ {GRID_EMISSION_THRESHOLD} kgCO₂/kWh")
    if grid_sens['crossover_ef']:
        print(f"    Elevator/Rocket crossover: EF = {grid_sens['crossover_ef']:.3f} kgCO₂/kWh")

    return {
        'scheme_b_emissions': scheme_b_emissions,
        'scenarios': scenarios,
        'ozone': ozone,
        'grid_sensitivity': grid_sens,
    }
