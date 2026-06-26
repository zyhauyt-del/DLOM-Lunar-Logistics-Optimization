"""
DLOM Global Parameters Configuration
=====================================
All fixed parameters from the 2026 MCM/ICM Problem B paper (Team #2611337).
Every value is annotated with its source section and equation reference in the paper.

Paper title: Optimization Modeling and Multi-Scheme Analysis of the
             Lunar Colony Material Transportation System
"""

# ===========================================================================
# Section 5.1.1 — Scheme A: Space Elevator Logistics Model
# ===========================================================================

# Total construction materials required for lunar colony [tons]
# (Paper Section III, Assumption 4)
M_TOTAL = 100_000_000  # 1e8 tons

# Number of Galactic Ports (equidistantly spaced along Earth's equator)
# (Paper Section 5.1.1)
NUM_GALACTIC_PORTS = 3

# Annual transport capacity per Galactic Port [tons/year]
# Each port has 2 vertex anchors, each anchor connected via 2 cables
# (Paper Section 5.1.1, Eq. 2)
CAPACITY_PER_PORT = 179_000  # tons/year

# Total theoretical annual capacity of Space Elevator system [tons/year]
# C_E = 3 × 179,000 = 537,000 tons/year
# (Paper Section 5.1.1, Eq. 2: linear superposition of 3 ports)
C_E_ANNUAL = NUM_GALACTIC_PORTS * CAPACITY_PER_PORT  # 537,000 tons/year

# Unit operating cost for lifting materials from Earth surface to GEO [USD/kg]
# Includes electricity, equipment depreciation, and high-altitude maintenance
# (Paper Section 5.1.1, page 9)
ELEVATOR_UNIT_COST_PER_KG = 500  # USD/kg

# Unit operating cost per ton [USD/ton]
# Full-loaded cost includes capital amortization, electricity, maintenance
ELEVATOR_UNIT_COST_PER_TON = ELEVATOR_UNIT_COST_PER_KG * 1000  # 500,000 USD/ton

# Marginal unit cost for water transport (operational phase only)
# During colony operations, the elevator is already built; only incremental
# electricity and maintenance costs apply.
# Paper: $3.04B / 188,000 tons ≈ $16,170/ton ≈ $16.17/kg
# (Paper Section 5.3.3)
ELEVATOR_WATER_UNIT_COST_PER_TON = 16_170  # USD/ton (marginal operating cost)

# Annual base operating cost of Scheme A [USD/year]
# = C_E_ANNUAL × ELEVATOR_UNIT_COST_PER_TON
# (Paper Section 5.1.1, page 9: "2.685 × 10^11 USD/year")
ELEVATOR_ANNUAL_COST = C_E_ANNUAL * ELEVATOR_UNIT_COST_PER_TON  # 2.685e11 USD/year

# ===========================================================================
# Section 5.1.2 — Scheme B: Rocket Transportation Cost Model
# ===========================================================================

# Rocket payload capacity range [tons]
# Falcon Heavy-class rocket, model as uniform distribution midpoint
# (Paper Section 5.1.2, Assumption 2)
ROCKET_PAYLOAD_MIN = 100   # tons
ROCKET_PAYLOAD_MAX = 150   # tons
ROCKET_PAYLOAD_MEAN = 125  # tons (midpoint, used for analysis)

# Number of candidate launch sites worldwide
# (Paper Assumption 7)
NUM_LAUNCH_SITES = 10

# Annual launches per site under maximum utilization
# Derived from G/G/k queuing model with launch window constraints
# (Paper Section 5.1.2)
LAUNCHES_PER_SITE_PER_YEAR = 52

# Total annual rocket launches at full capacity
# = 10 sites × 52 launches = 520 launches/year
# (Paper Section 5.1.2)
MAX_ANNUAL_LAUNCHES = NUM_LAUNCH_SITES * LAUNCHES_PER_SITE_PER_YEAR  # 520

# Total annual rocket transport capacity [tons/year]
# = 520 launches × 125 tons = 65,000 tons/year
# (Paper Section 5.1.2)
C_R_ANNUAL = MAX_ANNUAL_LAUNCHES * ROCKET_PAYLOAD_MEAN  # 65,000 tons/year

# Rocket launch cost structure [million USD per launch]
# Estimated for advanced Falcon Heavy rocket in 2050
# (Paper Section 5.1.2, Eq. 4)
ROCKET_FIXED_COST_PER_LAUNCH = 50     # million USD (fixed cost)
ROCKET_FUEL_COST_PER_LAUNCH = 1       # million USD (fuel cost)
ROCKET_OPER_COST_PER_LAUNCH = 4       # million USD (operational cost)

# Total cost per launch [million USD]
# = 50 + 1 + 4 = 55 million USD/launch
# (Paper Section 5.1.2)
ROCKET_COST_PER_LAUNCH_M = (
    ROCKET_FIXED_COST_PER_LAUNCH
    + ROCKET_FUEL_COST_PER_LAUNCH
    + ROCKET_OPER_COST_PER_LAUNCH
)  # 55 million USD

# Rocket unit transportation cost [USD/ton]
# = 55,000,000 / 125 = 440,000 USD/ton
# (Paper Section 5.1.2, page 9)
ROCKET_UNIT_COST_PER_TON = ROCKET_COST_PER_LAUNCH_M * 1e6 / ROCKET_PAYLOAD_MEAN  # 440,000

# Rocket unit transportation cost [USD/kg]
ROCKET_UNIT_COST_PER_KG = ROCKET_UNIT_COST_PER_TON / 1000  # 440 USD/kg

# ===========================================================================
# Section 5.1.4 — Hybrid Optimization Parameters (DLOM)
# ===========================================================================

# Financial discount rate for NPV calculation
# (Paper Section 5.1.4, page 10-11)
DISCOUNT_RATE_R = 0.03  # 3%

# Technology learning rate for rocket costs
# Unit rocket cost decreases exponentially as experience accumulates
# C_rocket(t) = C_rocket_0 × (1 - λ)^t
# (Paper Section 5.1.4, Eq. 5)
LEARNING_RATE_LAMBDA = 0.01  # 1%

# Optimal rocket capacity allocation ratio (Pareto elbow point)
# α = 8.71% rocket, 91.29% elevator
# (Paper Section 5.1.4, page 11)
ALPHA_OPTIMAL = 0.0871  # 8.71%

# Year when rockets are first introduced in the hybrid scheme
# Early phase (t=1~36): elevator dominates
# Later phase (t>36): rockets introduced as capacity supplements
# (Paper Section 5.1.4, page 11)
ROCKET_INTRODUCTION_YEAR = 36

# ===========================================================================
# Section 5.2 — System Reliability & Risk Simulation (Markov Chain)
# ===========================================================================

# Markov Chain states
# S0: Normal Operation (capacity utilization = 100%)
# S1: Degraded/Oscillation (capacity reduced by oscillation factor)
# S2: Critical Failure/Repair (full shutdown, maintenance in progress)
# (Paper Section 5.2.2, pages 12-13)

# Oscillation occurrence probability per year
# High-altitude wind shear or Coriolis force induced
# P(S0 → S1) or P(S1 → S1 continuation)
# (Paper Section 5.2.2, page 13)
PROB_OSCILLATION = 0.15  # 15% per year

# Critical failure probability per year
# Includes anchor detachment, micrometeoroid impact
# P(S0 → S2) or P(S1 → S2)
# (Paper Section 5.2.2, page 13)
PROB_FAILURE = 0.005  # 0.5% per year

# Average maintenance/repair duration [years]
# For critical failures requiring full system shutdown
# (Paper Section 5.2.2, page 13)
REPAIR_DURATION_YEARS = 5  # 5 years

# Maintenance persistence probability
# P(S2 → S2) = (RepairDuration - 1) / RepairDuration = 4/5 = 0.8
# (Paper Section 5.2.2, page 13)
PROB_MAINTENANCE_PERSIST = (REPAIR_DURATION_YEARS - 1) / REPAIR_DURATION_YEARS  # 0.8

# Maintenance completion probability
# P(S2 → S0) = 1 / RepairDuration = 0.2
PROB_REPAIR_COMPLETE = 1.0 / REPAIR_DURATION_YEARS  # 0.2

# Capacity reduction factor during oscillation (S1 state)
# Effective capacity = (1 - OSCILLATION_LOSS_FACTOR) × nominal capacity
# Oscillation reduces effective capacity by 20%
# (Paper Section 5.2.2, Eq. 6, page 12)
OSCILLATION_LOSS_FACTOR = 0.20  # 20% capacity loss

# Effective capacity utilization during oscillation
# φ = 1 - OSCILLATION_LOSS_FACTOR = 0.85 (85%)
# (Paper Section 5.2.2, Eq. 6)
OSCILLATION_EFFICIENCY = 1.0 - OSCILLATION_LOSS_FACTOR  # 0.85

# Number of MCMC particles for Sequential Importance Resampling (SIR)
# (Paper Section 5.2.2, page 13)
NUM_MCMC_PARTICLES = 10_000  # N = 10,000

# Confidence level for Value at Risk (VaR) calculation
# (Paper Section 5.2.2, Eq. 10, page 14)
VAR_CONFIDENCE = 0.95  # 95%

# Project time buffer recommendation
# (Paper Section 5.2.2 conclusion, page 14)
TIME_BUFFER_RATIO = 0.12  # 12%

# ===========================================================================
# Section 5.3 — Lunar Colony Water Resource Model
# ===========================================================================

# Colony population (fully occupied)
# (Paper Section 5.3.2, page 15)
COLONY_POPULATION = 100_000  # 100,000 people

# Daily per capita domestic water quota [L/person/day]
# Based on NASA-STD-3001 standards
# (Paper Section 5.3.2, page 15)
PER_CAPITA_WATER_L_PER_DAY = 35  # L/person/day

# Water recovery rate for domestic and agricultural use via MBR+RO system
# (Paper Section 5.3.2, page 15)
WATER_RECOVERY_RATE_DOMESTIC_AGRI = 0.95  # 95%

# Water recovery rate for industrial use
# (Paper Section 5.3.2, page 15)
WATER_RECOVERY_RATE_INDUSTRIAL = 0.85  # 85%

# Baseline water recycling efficiency of MBR+RO integrated system
# (Paper Section 5.3.2, page 15)
ETA_WATER_RECYCLE = 0.95  # η = 95%

# Total annual water demand for the colony [tons/year]
# Based on NASA standards, includes domestic, agricultural, industrial, emergency
# (Paper Summary, page 1: ~3.76 × 10^6 tons)
ANNUAL_WATER_DEMAND_TOTAL = 3_760_000  # tons/year

# External water replenishment requirement after 95% recycling [tons/year]
# = 3,760,000 × (1 - 0.95) = 188,000 tons/year
# (Paper Section 5.3.5, page 17)
ANNUAL_WATER_REPLENISHMENT = 188_000  # tons/year

# Daily water replenishment requirement [tons/day]
# = 188,000 / 365 ≈ 515 tons/day
DAILY_WATER_REPLENISHMENT = ANNUAL_WATER_REPLENISHMENT / 365  # ~515 tons/day

# Emergency water reserve [days]
# (Paper Section 5.3.2, page 15)
EMERGENCY_WATER_RESERVE_DAYS = 30  # 30 days

# Hybrid replenishment strategy ratios
# Baseload (70%): space elevator for regular bulk replenishment
# Emergency redundancy (30%): rocket system for immediate response
# (Paper Section 5.3.5, page 18)
WATER_BASELOAD_RATIO = 0.70  # 70% elevator
WATER_EMERGENCY_RATIO = 0.30  # 30% rocket

# Annual water transport cost comparison [billion USD]
# (Paper Section 5.3.3, page 15-16)
WATER_COST_ELEVATOR_ANNUAL = 3.04  # billion USD/year (Scheme A)
WATER_COST_ROCKET_ANNUAL = 82.7     # billion USD/year (Scheme B)

# ===========================================================================
# Section 5.4 — Environmental Impact & Carbon Emission Model
# ===========================================================================

# RP-1 kerosene combustion CO₂ emission per launch [kg CO₂]
# Based on stoichiometric combustion equation for Falcon Heavy-class rocket
# (Paper Section 5.4.2, Eq. 11, page 18)
CO2_PER_LAUNCH_KG = 1.26e6  # 1.26 × 10^6 kg CO₂ per launch

# CO2 per launch in metric tons
CO2_PER_LAUNCH_TONS = CO2_PER_LAUNCH_KG / 1000  # 1,260 tons

# Space elevator specific energy consumption [kWh/kg]
# Based on gravitational potential energy ΔU from Earth surface to GEO
# ΔU ≈ 53.1 MJ/kg, with 60% system conversion efficiency η_conversion
# ω_se = 53.1 / 3.6 / η_conversion = 53.1 / 3.6 / 0.6 ≈ 24.6 kWh/kg
# (Paper Section 5.4.2, page 18-19)
ELEVATOR_SPECIFIC_ENERGY_KWH_PER_KG = 24.6  # kWh/kg

# System conversion efficiency of laser/microwave power transmission
# Conservative assumption
# (Paper Section 5.4.2, page 19)
ENERGY_CONVERSION_EFFICIENCY = 0.60  # η = 60%

# Gravitational potential energy from Earth surface to GEO [MJ/kg]
GRAV_POTENTIAL_ENERGY_MJ_PER_KG = 53.1  # MJ/kg

# Grid emission factors [kg CO₂ per kWh]
# Traditional power grid (fossil-fuel dominant)
# (Paper Section 5.4.2, page 19)
GRID_EMISSION_FACTOR_TRADITIONAL = 0.5  # kgCO₂/kWh (coal/gas mix)

# Clean energy grid (renewable/nuclear dominant)
# (Paper Section 5.4.2, page 19)
GRID_EMISSION_FACTOR_CLEAN = 0.05  # kgCO₂/kWh (solar/wind/nuclear)

# Threshold grid emission factor for environmental Pareto optimality
# EF ≤ 0.4 required for Scheme C to be Pareto optimal in environmental dimension
# (Paper Section 5.4.2, page 20)
GRID_EMISSION_THRESHOLD = 0.4  # kgCO₂/kWh

# Carbon tax rate [USD per ton CO₂]
# Used for monetizing environmental costs
# (Paper Section 5.4.2, page 20)
CARBON_TAX_RATE = 50  # USD/ton CO₂

# Ozone depletion potential per rocket launch [relative units]
# Proportional to number of launches N
# (Paper Section 5.4.2, Eq. 12, page 19)
ODP_PER_LAUNCH = 1.0  # Baseline ODP unit per launch

# ===========================================================================
# Section 5.3.4 — Sensitivity Analysis Ranges
# ===========================================================================

# Water recycling efficiency sensitivity range
# (Paper Section 6.4, page 21-22)
ETA_WATER_RANGE = (0.90, 0.97)  # [90%, 97%]

# Discount rate sensitivity range
# (Paper Section 6.2, page 21)
DISCOUNT_RATE_RANGE = (0.01, 0.05)  # [1%, 5%]

# Technology learning rate sensitivity range
# (Paper Section 6.2, page 21)
LEARNING_RATE_RANGE = (0.005, 0.02)  # [0.5%, 2%]

# Capacity reduction factor α sensitivity range
# (Paper Section 6.3, page 21)
OSCILLATION_FACTOR_RANGE = (0.0, 0.20)  # [0, 20%]

# Population sensitivity range for water demand
POPULATION_RANGE = (50_000, 150_000)  # 50k to 150k people

# Elevator unit cost perturbation range (±20%)
ELEVATOR_COST_PERTURBATION = 0.20

# ===========================================================================
# Derived & Convenience Constants
# ===========================================================================

# Scheme A: theoretical construction time [years] under ideal conditions
# T_A = M_TOTAL / C_E_ANNUAL = 100,000,000 / 537,000
# (Paper Section 5.1.1, Eq. 3)
SCHEME_A_IDEAL_TIME = M_TOTAL / C_E_ANNUAL  # ~186.22 years

# Scheme B: theoretical construction time [years] under ideal conditions
# T_B = M_TOTAL / C_R_ANNUAL = 100,000,000 / 65,000
# (Paper Section 5.1.2)
SCHEME_B_IDEAL_TIME = M_TOTAL / C_R_ANNUAL  # ~1,538.46 years

# Rocket cargo mass at optimal allocation α = 8.71%
# = 100,000,000 × 0.0871 = 8,710,000 tons
ROCKET_MASS_OPTIMAL = M_TOTAL * ALPHA_OPTIMAL  # 8,710,000 tons

# Elevator cargo mass at optimal allocation
# = 100,000,000 × (1 - 0.0871) = 91,290,000 tons
ELEVATOR_MASS_OPTIMAL = M_TOTAL * (1 - ALPHA_OPTIMAL)  # 91,290,000 tons

# Total rocket launches required at α=8.71%
# = 8,710,000 / 125 = 69,680 launches
ROCKET_LAUNCHES_OPTIMAL = ROCKET_MASS_OPTIMAL / ROCKET_PAYLOAD_MEAN  # 69,680 launches

# Total rocket launches for pure Scheme B
# = 100,000,000 / 125 = 800,000 launches
ROCKET_LAUNCHES_SCHEME_B = M_TOTAL / ROCKET_PAYLOAD_MEAN  # 800,000 launches

# ===========================================================================
# Computational Settings
# ===========================================================================

# Random seed for reproducibility
RANDOM_SEED = 2611337  # Team number

# Output directory for figures and results
OUTPUT_DIR = "output"

# Figure DPI for publication quality
FIGURE_DPI = 150

# Default figure size (width, height) in inches
FIGURE_SIZE = (10, 6)
